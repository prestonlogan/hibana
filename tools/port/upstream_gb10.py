"""Paired GB10 comparisons against the pinned, unpatched upstream main."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import tarfile
import threading
import time
import urllib.error

from port import Kit, PROSE, fixed_prompts, long_prompt

MAIN = "739ee71003863c0bb927e60b49ac0497a46136a9"
ARMS = (
    ("stale-lock", "fix/stale-extension-lock", "flashnext", {}, {}, 30000),
    ("qsa-split", "perf/qsa-splitk-decode-rebased", "flashnext", {}, {}, 30000),
    ("w3-decode", "perf/w3-gated-decode-geometry-rebased", "flashnext", {}, {}, 30000),
    ("hyper-mix", "perf/hyper-mix-cuda-rebased", "flashnext", {}, {"HIBANA_HYPER_MIX_CUDA": "16"}, 30000),
    ("mtp-qsa", "perf/mtp-qsa-guided-draft-rebased", "flashnext", {}, {"HIBANA_MTP_QSA_GUIDE": "1"}, 100000),
    ("smooth-streaming", "upstream/smooth-streaming", "flashnext", {}, {"HIBANA_SMOOTH_STREAMING": "1"}, 30000),
    ("cute-int8", "upstream/cute-int8-prefill", "27b", {"HIBANA_SSM_STATE": "int8"},
     {"HIBANA_GDN_CUTE_INT8_PREFILL": "1"}, 30000),
)


def revision(kit, ref):
    if kit.dry:
        return ref
    if ref == MAIN:
        return kit.run("git", "rev-parse", "--verify", ref + "^{commit}", cwd=kit.args.hibana)
    for name in (f"refs/remotes/origin/{ref}", f"refs/heads/{ref}"):
        got = subprocess.run(["git", "rev-parse", "--verify", name + "^{commit}"], cwd=kit.args.hibana,
                             text=True, capture_output=True)
        if got.returncode == 0:
            return got.stdout.strip()
    raise ValueError(f"fetch the fork branch {ref} first")


def prepare(kit, directory, source):
    kit.note(f"$ git archive {source} into {directory}")
    if not kit.dry:
        directory.mkdir(parents=True)
        archive = subprocess.Popen(["git", "archive", "--format=tar", source], cwd=kit.args.hibana, stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=archive.stdout, mode="r|") as tar:
                tar.extractall(directory, filter="data")
        finally:
            archive.stdout.close()
            if archive.wait():
                raise RuntimeError(f"git archive failed for {source}")
    kit.run("uv", "sync", "--frozen", cwd=directory, timeout=7200,
            output=kit.out / directory.parent.name / "environment.log")


@contextmanager
def serve(kit, directory, target, overrides):
    args = kit.args
    arm = directory.parent
    settings = {
        "HIBANA_HF_CACHE": str(args.hf_cache), "HIBANA_FLASHNEXT_CACHE": str(args.hf_cache),
        "HIBANA_RESULTS": str(args.data_dir), "HIBANA_SSD_DIR": str(arm / "ssd"),
        "HIBANA_CONFIG_FILE": str(arm / "empty.env"), "HIBANA_HOST_FLOOR_GIB": "12",
        "HIBANA_ACCEPT_DEFAULT": "off", "HIBANA_ACCEPT_SOFT": "0", "HF_HUB_OFFLINE": "1",
        **overrides,
    }
    command = ("uv", "run", "--no-sync", "hibana", "serve", target, "--fast", "--no-fetch",
               "--host", "127.0.0.1", "--port", str(args.port), "--context-length", str(args.context))
    kit.note(f"$ serve owned {target} process in {directory} with {json.dumps(settings, sort_keys=True)}")
    kit.note("$ " + " ".join(command))
    if kit.dry:
        kit.note("$ wait for owned server /health and record /get_server_info")
        yield
        kit.note("$ stop owned server process group")
        return
    (arm / "empty.env").touch()
    env = {name: value for name, value in os.environ.items() if not name.startswith("HIBANA_")}
    env.update(settings)
    with socket.socket() as check:
        check.bind(("127.0.0.1", args.port))
    with (arm / "server.log").open("wb") as log:
        process = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + args.start_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError("server exited during startup")
                try:
                    with kit.http("/health", timeout=3):
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("server startup timed out")
                    time.sleep(5)
            kit.saved(f"{arm.name}/server-info.json", kit.http_json("/get_server_info"))
            yield
        finally:
            for sig, timeout in ((signal.SIGTERM, 75), (signal.SIGKILL, 15)):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue


def stream(kit, prompt, length, first=None):
    request = {"model": "local-ai", "prompt": prompt, "temperature": 0, "max_tokens": length, "stream": True,
               "ignore_eos": True, "return_token_ids": True}
    started = time.perf_counter()
    response = kit.http("/v1/completions", request)
    if kit.dry:
        return {}
    events = []
    with response:
        for line in response:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            for choice in json.loads(line[6:])["choices"]:
                if emitted := choice.get("token_ids"):
                    if not events and first is not None:
                        first.set()
                    events.append((time.perf_counter(), emitted))
    ids = [token for _, update in events for token in update]
    if len(ids) != length or len(events) < 2:
        raise ValueError(f"expected {length} streamed tokens, got {len(ids)}")
    times = [t for t, _ in events]
    return {"ids": ids, "decode_tok_s": (length - len(events[0][1])) / (times[-1] - times[0]),
            "ttft_s": times[0] - started, "max_emit_gap_s": max(b - a for a, b in zip(times, times[1:]))}


def mixed(kit, prompt, repeat):
    if kit.dry:
        kit.note("Start a second long prefill during active decode and record the inter-emission gaps.")
        stream(kit, PROSE, 512)
        stream(kit, prompt, 64)
        return []
    seed = kit.http_json("/v1/tokenize", {"text": (
        f"Independent prefill sample {repeat} for the mixed-traffic check.\n"
    )})["tokens"]
    distinct = [*seed, *prompt[:len(prompt) - len(seed)]]
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = threading.Event()
        active = executor.submit(stream, kit, PROSE, 512, first)
        if not first.wait(timeout=120):
            raise TimeoutError("active stream produced no output")
        prefill = executor.submit(stream, kit, distinct, 64)
        return [active.result(), prefill.result()]


def measure(kit, name, ref, target, env, context, test_mixed):
    directory = kit.out / name / "source"
    commit = revision(kit, ref)
    prepare(kit, directory, commit)
    with serve(kit, directory, target, env):
        prompt = long_prompt(kit, context)
        # Measure one uncached context prefill before repeated steady-state streams.
        cold = stream(kit, prompt, 128)
        fixtures = fixed_prompts(kit)
        short = [stream(kit, PROSE, 512) for _ in range(3)]
        long = [stream(kit, prompt, 128) for _ in range(3)]
        overlaps = [mixed(kit, prompt, i) for i in range(3)] if test_mixed else []
    if kit.dry:
        return {}
    result = {"commit": commit, "fixed": fixtures, "cold": cold, "short": short, "long": long, "mixed": overlaps}
    kit.saved(f"{name}/measurements.json", result)
    return result


def compare(base, candidate):
    keys = ("short", "long")
    parity = base["fixed"] == candidate["fixed"] and base["cold"]["ids"] == candidate["cold"]["ids"]
    parity = parity and all(all(a["ids"] == b["ids"] for a, b in zip(base[k], candidate[k])) for k in keys)
    rates = {key: statistics.median(x["decode_tok_s"] for x in candidate[key]) /
                  statistics.median(x["decode_tok_s"] for x in base[key]) for key in keys}
    result = {"greedy_parity": parity, "relative_decode": rates,
              "relative_cold_ttft": candidate["cold"]["ttft_s"] / base["cold"]["ttft_s"]}
    if candidate["mixed"]:
        result["mixed_active_greedy_parity"] = all(a[0]["ids"] == b[0]["ids"] and a[1]["ids"] == b[1]["ids"]
                                                   for a, b in zip(base["mixed"], candidate["mixed"]))
        result["relative_mixed_max_gap"] = (
            statistics.median(x[0]["max_emit_gap_s"] for x in candidate["mixed"]) /
            statistics.median(x[0]["max_emit_gap_s"] for x in base["mixed"])
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hibana", "out", "hf-cache", "data-dir"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--start-timeout", type=int, default=1800)
    p.add_argument("--max-decode-drop", type=float, default=0.05)
    p.add_argument("--arm", action="append", choices=[arm[0] for arm in ARMS])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if (not 1 <= args.port <= 65535 or args.context < 100128 or args.start_timeout < 1
            or not 0 <= args.max_decode_drop < 1):
        p.error("check port, context (at least 100128), startup timeout and decode tolerance")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("--out must be new or empty")
    args.hf_cache, args.data_dir = args.hf_cache.expanduser().resolve(), args.data_dir.expanduser().resolve()
    args.action = "upstream-gb10"
    kit = Kit(args)
    results = {}

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    for name, branch, target, common, override, context in ARMS:
        if args.arm and name not in args.arm:
            continue
        try:
            base = measure(kit, name + "-main", MAIN, target, common, context, name == "smooth-streaming")
            candidate = measure(kit, name + "-candidate", branch, target, {**common, **override}, context,
                                name == "smooth-streaming")
            diff = {} if kit.dry else compare(base, candidate)
            ok = kit.dry or (diff["greedy_parity"] and diff.get("mixed_active_greedy_parity", True)
                             and min(diff["relative_decode"].values()) >= 1 - args.max_decode_drop)
            results[name] = {"result": "PASS" if ok else "FAIL", **diff}
        except (Exception, KeyboardInterrupt) as error:
            results[name] = {"result": "FAIL", "error": str(error)}
            if isinstance(error, KeyboardInterrupt):
                break
        kit.note(f"{results[name]['result']} {name}")
        kit.saved("comparisons.json", results)
    passed = bool(results) and all(row["result"] == "PASS" for row in results.values())
    verdict = "PASS" if passed else "FAIL"
    lines = ["# GB10 upstream branch comparisons", "", f"Overall **{verdict}**", "",
             "| Candidate | Result | Short decode ratio | Long decode ratio |",
             "|---|---|---:|---:|"]
    for name, trial in results.items():
        rates = trial.get("relative_decode", {})
        lines.append(f"| {name} | {trial['result']} | {rates.get('short', 0):.3f} | {rates.get('long', 0):.3f} |")
    if args.dry_run:
        lines += ["", "Dry run. Commands only."]
    kit.saved("comparisons.json", results)
    (kit.out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    kit.note(f"{verdict} paired GB10 comparisons")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
