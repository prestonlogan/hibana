#!/usr/bin/env python3
"""Unattended CPU export and later GPU validation. The shell entrypoints select a command."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

KIT = Path(__file__).resolve().parent
PATCH = "0029-sm120-discrete-gpu.patch"
PIN = "d474b74d5a892b2cd1cc8fc50cb17946e2a539bb"
RECIPE_REV = "f87b8dc938de2b756e37cffe4085dc281fb060b7"
BASE = "base/recipe-v1.5-rc"
PORT = "port/sm120-discrete"
PLAN_FIELDS = ("context_length", "kv_pages", "state_slots")
GATES = (
    "mlp_fusion", "mamba2", "flashnext_fused", "qsa/compression", "qsa/query_prep",
    "qsa/topk_pages", "qsa/score_exact", "qsa/selection", "flashnext/indexer",
)
PROSE = "Write a long, concrete field report about repairing a bicycle during a rainstorm. Start the report immediately."
CODE = "Write a small Python function that merges inclusive integer intervals. Include edge cases in the example."
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather", "description": "Return the weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


class Kit:
    def __init__(self, args):
        self.args = args
        self.out = args.out.resolve()
        self.dry = args.dry_run
        self.out.mkdir(parents=True, exist_ok=True)
        self.transcript = self.out / ("dry-run.log" if self.dry else f"{args.action}.log")

    def note(self, text):
        print(text, flush=True)
        with self.transcript.open("a") as log:
            print(text, file=log)

    def run(self, *args, cwd=None, output=None, timeout=None, check=True):
        command = tuple(map(str, args))
        where = f"cd {shlex.quote(str(cwd))} && " if cwd else ""
        redirect = f" > {shlex.quote(str(output))}" if output else ""
        self.note(f"$ {where}{shlex.join(command)}{redirect}")
        if self.dry:
            return ""
        if output:
            with Path(output).open("wb") as log:
                subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=check, timeout=timeout)
            return ""
        result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, timeout=timeout)
        if result.stderr:
            self.note(result.stderr.rstrip())
        if check:
            result.check_returncode()
        return result.stdout.strip()

    def saved(self, name, value):
        (self.out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    def http(self, path, body=None, timeout=900):
        url = f"http://127.0.0.1:{self.args.port}{path}"
        if self.dry:
            self.note(f"$ HTTP {'GET' if body is None else 'POST'} {url} (JSON fixture)")
            return None
        request = urllib.request.Request(
            url, None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def http_json(self, path, body=None, timeout=900):
        response = self.http(path, body, timeout)
        if response is None:
            return {}
        with response:
            return json.load(response)


def recipe_commands(recipe):
    text = (recipe / "Dockerfile").read_text()
    if f"ARG HIBANA_COMMIT={PIN}" not in text:
        raise ValueError("recipe Dockerfile has a different Hibana pin")
    commands = []
    for line in text.replace("\\\n", " ").splitlines():
        if not line.startswith("RUN git apply /opt/patches/"):
            continue
        for cmd in line[4:].split(" && "):
            argv = shlex.split(cmd)
            if argv[:2] == ["git", "apply"] and len(argv) == 3:
                name = Path(argv[2]).name
                if not re.fullmatch(r"\d{4}-[a-z0-9.-]+\.patch", name):
                    raise ValueError(f"unexpected recipe patch name {name}")
                commands.append(("git", "apply", recipe / "patches" / name))
            elif argv[0] == "grep" or argv[:2] == ["!", "grep"]:
                commands.append(tuple(argv))
            elif argv[0] != ".venv/bin/python":
                raise ValueError(f"unexpected recipe Dockerfile instruction {cmd!r}")
    order = [int(Path(cmd[2]).name[:4]) for cmd in commands if cmd[:2] == ("git", "apply")]
    if order != list(range(1, 29)):
        raise ValueError(f"unexpected patch order {order}")
    return commands


def find_ref(kit, repo, branch):
    if kit.dry:
        return branch
    for ref in (f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"):
        got = kit.run("git", "rev-parse", "--verify", f"{ref}^{{commit}}", cwd=repo, check=False)
        if got:
            return got
    raise ValueError(f"fetch {branch} from the Hibana fork first")


def export_patch(kit):
    repo, recipe = kit.args.hibana.resolve(), kit.args.recipe.resolve()
    commands = recipe_commands(recipe)
    recipe_head = kit.run("git", "rev-parse", "HEAD", cwd=recipe)
    if not kit.dry and recipe_head != RECIPE_REV:
        raise ValueError(f"expected recipe {RECIPE_REV}, found {recipe_head}")
    base, port = find_ref(kit, repo, BASE), find_ref(kit, repo, PORT)
    kit.run("git", "merge-base", "--is-ancestor", base, port, cwd=repo)
    with tempfile.TemporaryDirectory(prefix="hibana-export-") as temp:
        root = Path(temp)
        checks = root / "recipe"
        checks.mkdir()
        patch = root / PATCH
        kit.run("git", "diff", "--binary", base, port, cwd=repo, output=patch)
        kit.run("git", "archive", f"--output={root / 'source.tar'}", PIN, cwd=repo)
        kit.run("tar", "-xf", root / "source.tar", "-C", checks)
        for cmd in commands:
            if cmd[0] == "!":
                kit.note("$ ! " + shlex.join(map(str, cmd[1:])))
                if not kit.dry:
                    result = subprocess.run(cmd[1:], cwd=checks)
                    if result.returncode != 1:
                        raise ValueError(f"negative recipe check failed: {cmd[1:]}")
            else:
                kit.run(*cmd, cwd=checks)
        kit.run("git", "archive", f"--output={root / 'base.tar'}", base, cwd=repo)
        reference = root / "base"
        reference.mkdir()
        kit.run("tar", "-xf", root / "base.tar", "-C", reference)
        kit.run("diff", "-qr", reference, checks)
        kit.run("git", "apply", "--check", patch, cwd=checks)
        if not kit.dry and patch.stat().st_size == 0:
            raise ValueError("port diff is empty")
        kit.run("cp", patch, kit.out / PATCH)


def mount(path, dest, readonly=False):
    return ("--mount", f"type=bind,source={path},target={dest}" + (",readonly" if readonly else ""))


def volume_args(kit):
    args = kit.args
    args.hf_cache = args.hf_cache.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    cache = args.data_dir / "port-kit-jit"
    if not kit.dry:
        for path in (args.hf_cache, args.data_dir, cache):
            path.mkdir(parents=True, exist_ok=True)
    return [
        *mount(args.hf_cache, "/hf"), *mount(args.data_dir, "/data"), *mount(cache, "/root/.cache"),
        "-e", "HIBANA_HF_CACHE=/hf", "-e", "HIBANA_RESULTS=/data", "-e", "HF_TOKEN",
        "-e", f"TUNING={args.tuning}", "-e", f"PROFILE={args.profile}",
        "-e", "PROPOSER=mtp", "-e", "PYTHONUNBUFFERED=1",
    ]


def wait_ready(kit, container):
    if kit.dry:
        kit.note(f"$ poll owned container and GET http://127.0.0.1:{kit.args.port}/health")
        return
    deadline = time.monotonic() + kit.args.start_timeout
    while time.monotonic() < deadline:
        if kit.run("docker", "inspect", "--format", "{{.State.Running}}", container, check=False) != "true":
            raise RuntimeError("the test container exited during startup")
        try:
            with kit.http("/health", timeout=3):
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5)
    raise TimeoutError("server failed to become healthy")


@contextmanager
def server(kit, image, label, volumes, *, gate="", backend="", arch="", extra_env=None):
    args = kit.args
    capture = kit.out / label
    if not kit.dry:
        capture.mkdir()
        with socket.socket() as check:
            check.bind(("127.0.0.1", args.port))
    environment = [
        "-e", f"PORT={args.port}", "-e", "HOST=127.0.0.1", "-e", f"CONTEXT={args.context}",
        "-e", "HF_HUB_OFFLINE=1", "-e", f"HIBANA_FORCE_FALLBACK={gate}",
        "-e", "HIBANA_VISION=1", "-e", "HIBANA_SSD_DIR=/capture/ssd",
    ]
    if backend:
        environment += ["-e", f"HIBANA_QSA_PREFILL_BACKEND={backend}"]
    if arch:
        environment += ["-e", f"HIBANA_CUDA_ARCH={arch}"]
    for name, value in (extra_env or {}).items():
        environment += ["-e", f"{name}={value}"]
    command = [
        "docker", "run", "-d", "--init", "--gpus", "all", "--network", "host", "--ipc", "host",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864", *volumes, *environment,
        *mount(capture, "/capture"), *mount(args.recipe.resolve() / "tools/serve.sh", "/serve.sh", True),
        "--entrypoint", "/bin/bash", image, "/serve.sh",
    ]
    container = kit.run(*command) or "<owned-container-id>"
    try:
        wait_ready(kit, container)
        info = kit.http_json("/get_server_info")
        if not kit.dry:
            expected = {name: info[name] for name in PLAN_FIELDS}
            if not all(isinstance(v, int) and v > 0 for v in expected.values()):
                raise ValueError(f"invalid memory plan: {expected}")
            kit.saved(f"{label}/server-info.json", info)
        yield {name: info.get(name) for name in PLAN_FIELDS}
    finally:
        try:
            kit.run("docker", "stop", "--time", "60", container, timeout=75, check=False)
            kit.run("docker", "logs", container, output=capture / "startup.log", timeout=30, check=False)
            if not kit.dry:
                lines = (capture / "startup.log").read_text(errors="replace").splitlines()
                (capture / "memory-plan.txt").write_text("\n".join(
                    line for line in lines if any(word in line for word in
                    ("pools:", "counted after the pools:", "context length", "GiB allocated", "GPU:", "memory:"))
                ) + "\n")
        finally:
            kit.run("docker", "rm", "-f", container, timeout=30, check=False)


def stream_prose(kit, temperature, seed):
    data = {
        "model": "flashnext", "prompt": PROSE, "temperature": temperature, "seed": seed, "max_tokens": 512,
        "ignore_eos": True, "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True},
    }
    response = kit.http("/v1/completions", data)
    if response is None:
        return {}
    events, text = [], []
    usage = None
    with response:
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            part = raw[6:].strip()
            if part == b"[DONE]":
                break
            item = json.loads(part)
            if "error" in item:
                raise RuntimeError(item["error"])
            usage = item.get("usage", usage)
            for choice in item.get("choices", []):
                ids = choice.get("token_ids", [])
                if ids:
                    events.append((time.perf_counter(), ids))
                text.append(choice["text"])
    if not usage or usage["completion_tokens"] != 512 or sum(len(ids) for _, ids in events) != 512 or len(events) < 2:
        raise RuntimeError(f"expected 512 streamed tokens, got {usage}")
    times = [stamp for stamp, _ in events]
    return {
        "temperature": temperature, "seed": seed, "text": "".join(text),
        "tokens": [token for _, ids in events for token in ids], "usage": usage,
        "tokens_per_second": (512 - len(events[0][1])) / (times[-1] - times[0]),
        "median_emit_interval_ms": 1000 * statistics.median(b - a for a, b in zip(times, times[1:])),
    }


def timing(kit, label, count, temperature):
    rows = [stream_prose(kit, temperature, seed) for seed in range(count)]
    if kit.dry:
        return 0.0
    kit.saved(f"{label}/decode-{temperature}.json", rows)
    return statistics.median(row["tokens_per_second"] for row in rows)


def completion(kit, prompt, limit=64, **overrides):
    value = kit.http_json("/v1/completions", {
        "model": "flashnext", "prompt": prompt, "max_tokens": limit, "temperature": 0.0, "return_token_ids": True,
        **overrides,
    })
    if kit.dry:
        return {}
    if not value["choices"][0].get("token_ids"):
        raise RuntimeError("empty completion")
    return {key: value["choices"][0].get(key) for key in ("text", "finish_reason", "token_ids", "prompt_token_ids")}


def long_prompt(kit, tokens):
    seed = kit.http_json("/v1/tokenize", {"text": "A mechanic checks the chain and tightens the bolt. "})
    end = kit.http_json("/v1/tokenize", {"text": "\nSummarize the maintenance in one short sentence.\n"})
    if kit.dry:
        return []
    repeats = seed["tokens"]
    suffix = end["tokens"]
    n = tokens - len(suffix)
    if not repeats or n <= 0:
        raise RuntimeError("could not construct the fixed token prompt")
    return (repeats * ((n + len(repeats) - 1) // len(repeats)))[:n] + suffix


def fixed_prompts(kit):
    text = {"prose": completion(kit, PROSE), "code": completion(kit, CODE),
            "long": completion(kit, long_prompt(kit, 30000))}
    answer = kit.http_json("/v1/chat/completions", {
        "model": "flashnext", "messages": [{"role": "user", "content": "Use the weather tool to get today's weather in Paris."}],
        "tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 128,
    })
    if not kit.dry:
        choice = answer["choices"][0]
        calls = [{"type": call["type"], "function": call["function"]} for call in choice["message"].get("tool_calls", [])]
        if [c["function"]["name"] for c in calls] != ["get_weather"]:
            raise RuntimeError("the fixed tool fixture did not call get_weather")
        text["tool"] = {"calls": calls, "content": choice["message"].get("content"),
                        "finish_reason": choice.get("finish_reason")}
    return text


def gb10(kit):
    kit.run("nvidia-smi", output=kit.out / "nvidia-smi.txt", timeout=30)
    volumes = volume_args(kit)
    args = kit.args
    arms = {}
    for label, image in (("rc", args.rc_image), ("port", args.port_image)):
        with server(kit, image, label, volumes) as plan:
            prompts = fixed_prompts(kit)
            rate = timing(kit, label, 5, 0.0)
            arms[label] = (plan, prompts, rate)
            if not kit.dry:
                kit.saved(f"{label}/greedy.json", prompts)
    if kit.dry:
        kit.note("Would compare four fixture outputs, context and pool sizes, and median decode within 2%.")
        return
    rc, port = arms["rc"], arms["port"]
    delta = port[2] / rc[2] - 1
    checks = {"greedy_outputs": rc[1] == port[1], "pool_sizes": rc[0] == port[0], "within_2_percent": abs(delta) <= 0.02}
    kit.saved("ab.json", {"checks": checks, "rc": rc[0], "port": port[0],
                          "rc_tok_s": rc[2], "port_tok_s": port[2], "relative_change": delta})
    for label, ok in checks.items():
        kit.note(f"{'PASS' if ok else 'FAIL'} {label}")
    if not all(checks.values()):
        raise RuntimeError("GB10 A/B acceptance criteria failed")


def rtx_check(kit):
    kit.run("nvidia-smi", output=kit.out / "nvidia-smi.txt", timeout=30)
    row = kit.run("nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits", timeout=30)
    if kit.dry:
        return
    device = row.splitlines()
    if len(device) != 1:
        raise ValueError("exactly one visible GPU is required")
    name, cap, memory = (value.strip() for value in device[0].split(","))
    if not name.startswith("NVIDIA RTX PRO 6000 Blackwell") or cap != "12.0" or int(memory) < 90 * 1024:
        raise ValueError(f"expected an RTX PRO 6000 SM 12.0 with at least 90 GiB, got {row}")
    if os.uname().machine != "x86_64":
        raise ValueError("this kit builds and runs the RTX image on Linux x86_64")


def results_table(kit, rows):
    if not kit.dry:
        (kit.out / "RESULTS.md").write_text(
            "# RTX PRO 6000 results\n\n| Check | Result | Evidence |\n|---|---|---|\n"
            + "".join(f"| {name} | {status} | {detail} |\n" for name, status, detail in rows)
        )


def greedy_gate(kit):
    # A short answer after a long enough prefix to exercise sparse prefill.
    prompt = long_prompt(kit, 4096)
    response = kit.http("/v1/completions", {
        "model": "flashnext", "prompt": prompt, "temperature": 0, "max_tokens": 48,
        "ignore_eos": True, "stream": True, "return_token_ids": True,
    })
    if response is None:
        return {}
    events, output, text = [], [], []
    started = time.perf_counter()
    with response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw[6:].strip() == b"[DONE]":
                continue
            chunk = json.loads(raw[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids", [])
                if ids:
                    events.append(time.perf_counter())
                    output.extend(ids)
                text.append(choice["text"])
    if len(output) != 48 or len(events) < 2:
        raise RuntimeError("incomplete gate prompt stream")
    return {"tokens": output, "text": "".join(text), "first_token_ms": 1000 * (events[0] - started),
            "median_emit_interval_ms": 1000 * statistics.median(b - a for a, b in zip(events, events[1:]))}


def rtx(kit):
    args = kit.args
    recipe = args.recipe.resolve()
    rows = []
    step = "GPU capability"
    try:
        rtx_check(kit)
        rows.append((step, "PASS", "nvidia-smi.txt"))
        step = "Image"
        image = args.pull_image or args.image
        if args.pull_image:
            kit.run("docker", "pull", "--platform", "linux/amd64", image, output=kit.out / "image.log", timeout=3600)
        else:
            context = kit.out / "build-context"
            if not kit.dry:
                context.mkdir()
            kit.run("cp", "-R", recipe / "patches", context)
            kit.run("cp", args.patch.resolve(), context / PATCH)
            kit.run("docker", "build", "--platform", "linux/amd64", "-f", KIT / "Dockerfile.x86",
                    "-t", image, context, output=kit.out / "image.log", timeout=3600)
        rows.append((step, "PASS", "image.log"))
        volumes = volume_args(kit)
        step = "Model download"
        kit.run("docker", "run", "--rm", *volumes, *mount(recipe / "tools/download.sh", "/download.sh", True),
                "--entrypoint", "/bin/bash", image, "/download.sh", output=kit.out / "download.log", timeout=10800)
        rows.append((step, "PASS", "download.log"))

        step = "Default boot and recipe smoke"
        with server(kit, image, "normal", volumes, backend="auto", arch="12.0a") as plan:
            kit.run(sys.executable, recipe / "tools/check.py", "--url", f"http://127.0.0.1:{args.port}",
                    output=kit.out / "recipe-check.log", timeout=3600)
            rows.append((step, "PASS", "recipe-check.log"))
            rows.append(("Memory plan", "PASS", ", ".join(f"{k}={v}" for k, v in plan.items())))
            step = "Default gate prompt"
            normal = greedy_gate(kit)
            if not kit.dry:
                kit.saved("normal/gate-prompt.json", normal)

        step = "Matched in-process kernel probes"
        kit.run("docker", "run", "--rm", "--gpus", "all", "--ipc", "host", *volumes,
                "-e", "HIBANA_CUDA_ARCH=12.0a", "-e", "PYTHONPATH=/opt/hibana", *mount(KIT, "/port", True), *mount(kit.out, "/capture"),
                "--entrypoint", "/opt/hibana/.venv/bin/python", image, "/port/gate_probes.py",
                "--out", "/capture", output=kit.out / "gate-probes.log", timeout=3600)
        probes = {} if kit.dry else json.loads((kit.out / "gate-probes.json").read_text())
        rows.append((step, "PASS", "gate-probes.json"))

        original = None
        for gate in GATES:
            step = gate
            label = "fallback-" + gate.replace("/", "-")
            backend = "original" if gate == "qsa/score_exact" else "auto"
            if backend == "original" and original is None:
                with server(kit, image, "original", volumes, backend=backend, arch="12.0a"):
                    original = greedy_gate(kit)
                    if not kit.dry:
                        kit.saved("original/gate-prompt.json", original)
            reference = original if backend == "original" else normal
            with server(kit, image, label, volumes, gate=gate, backend=backend, arch="12.0a"):
                other = greedy_gate(kit)
            if kit.dry:
                continue
            kit.saved(f"{label}/gate-prompt.json", other)
            equal = other["tokens"] == reference["tokens"] and other["text"] == reference["text"]
            probe = probes[gate]
            result = "PASS" if equal and probe["pass"] else "FAIL"
            rows.append((gate, result, f"token match={equal}, emit ms {reference['median_emit_interval_ms']:.3f} / "
                         f"{other['median_emit_interval_ms']:.3f}, kernel ms {probe['native_ms']:.3f} / {probe['fallback_ms']:.3f}"))
            results_table(kit, rows)
            if result == "FAIL":
                raise RuntimeError(f"gate parity failed at {gate}")

        step = "Prose decode"
        with server(kit, image, "prose", volumes, arch="12.0a"):
            for temperature in (0.0, 1.0):
                rate = timing(kit, "prose", 10, temperature)
                rows.append((f"Prose temperature {temperature:.1f}", "PASS", f"{rate:.2f} decode tok/s (median of 10)"))
        results_table(kit, rows)
    except (Exception, KeyboardInterrupt) as exc:
        rows.append((step, "FAIL", str(exc).replace("|", "/").replace("\n", " ")))
        results_table(kit, rows)
        raise


def idle(kit):
    cmd = ("nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits")
    stop = shlex.split(kit.args.stop_command)
    if not stop:
        raise ValueError("empty stop command")
    if kit.dry:
        kit.run(*cmd)
        kit.note(f"Would require {kit.args.minutes:g} continuous minutes of 0% GPU use, polling every {kit.args.interval:g}s.")
        kit.run(*stop)
        return
    since = None
    while True:
        try:
            values = [int(line) for line in kit.run(*cmd, timeout=15).splitlines()]
            if not values or not all(0 <= value <= 100 for value in values):
                raise ValueError(f"invalid utilisation readings {values}")
            kit.note(f"GPU usage: {values}")
            since = (time.monotonic() if since is None else since) if all(value == 0 for value in values) else None
        except (ValueError, subprocess.SubprocessError, OSError) as exc:
            since = None
            kit.note(f"Invalid GPU sample, restarting idle timer: {exc}")
        if since is not None and time.monotonic() - since >= kit.args.minutes * 60:
            kit.note("Idle threshold reached. Calling stop command.")
            kit.run(*stop, timeout=120)
            return
        time.sleep(kit.args.interval)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, handler in (("export", export_patch), ("gb10", gb10), ("rtx", rtx), ("idle", idle)):
        part = sub.add_parser(name)
        part.set_defaults(handler=handler)
        part.add_argument("--out", type=Path, required=True)
        part.add_argument("--dry-run", action="store_true")
        if name in ("export", "gb10", "rtx"):
            part.add_argument("--recipe", type=Path, required=True)
        if name in ("gb10", "rtx"):
            part.add_argument("--port", type=int, required=True)
            part.add_argument("--hf-cache", type=Path, required=True)
            part.add_argument("--data-dir", type=Path, required=True)
            part.add_argument("--context", type=int, default=262144)
            part.add_argument("--start-timeout", type=int, default=1800)
            part.add_argument("--profile", choices=("fast", "exact"), default="fast")
            part.add_argument("--tuning", choices=("v1.1", "v1.1-exact", "stock"), default="v1.1")
        if name == "export":
            part.add_argument("--hibana", type=Path, default=KIT.parent.parent)
        elif name == "gb10":
            part.add_argument("--rc-image", required=True)
            part.add_argument("--port-image", required=True)
        elif name == "rtx":
            part.add_argument("--patch", type=Path)
            part.add_argument("--image", default="hibana-rtx-pro-6000:port")
            part.add_argument("--pull-image")
        else:
            part.add_argument("--minutes", type=float, default=20)
            part.add_argument("--interval", type=float, default=30)
            part.add_argument("--stop-command", default="sudo -n shutdown -h now")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.action in ("gb10", "rtx") and not (1 <= args.port <= 65535 and args.start_timeout > 0):
        p.error("port and start timeout must be in range")
    if args.action == "gb10" and args.context < 30128:
        p.error("GB10 validation requires room for the 30K token fixture")
    if args.action == "rtx" and (args.context < 4224 or not (args.patch or args.pull_image)):
        p.error("RTX validation needs --patch or --pull-image and context >= 4224")
    if args.action == "idle" and not (0 < args.minutes < float("inf") and 0 < args.interval < float("inf")):
        p.error("minutes and interval must be positive finite numbers")
    kit = Kit(args)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        args.handler(kit)
    except (Exception, KeyboardInterrupt) as exc:
        kit.note(f"FAIL {args.action}: {exc}")
        return 1
    suffix = " dry run (commands printed, no GPU actions)" if args.dry_run else ""
    kit.note(f"PASS {args.action}{suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
