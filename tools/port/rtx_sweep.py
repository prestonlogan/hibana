"""Sweep launch geometry and Flash-Next decode settings on a reserved RTX PRO 6000."""

import argparse
import json
import math
from pathlib import Path
import signal
import statistics
import sys
import time


DEFAULT_ENV = {"HIBANA_SPEC_STEP_COST": "0.045", "SPEC": "8", "HIBANA_MOE_BUDGET": "18:64"}
NEUTRAL = {"w3_scale": 1.0, "verify_attention": [2, 12], "verify_norm_blocks": 96, "qsa_splits": 8}
HERE = Path(__file__).resolve().parent


def long_decode(kit, tokens):
    body = {"model": "flashnext", "prompt": tokens, "temperature": 0, "max_tokens": 128,
            "ignore_eos": True, "stream": True, "return_token_ids": True}
    response = kit.http("/v1/completions", body)
    if kit.dry:
        return {}
    packets = []
    with response:
        for line in response:
            if line.startswith(b"data: ") and line[6:].strip() != b"[DONE]":
                for choice in json.loads(line[6:])["choices"]:
                    if ids := choice.get("token_ids"):
                        packets.append((time.perf_counter(), ids))
    ids = [token for _, emitted in packets for token in emitted]
    if len(ids) != 128 or len(packets) < 2:
        raise ValueError("long decode did not return all 128 tokens")
    rate = (len(ids) - len(packets[0][1])) / (packets[-1][0] - packets[0][0])
    return {"tokens": ids, "tokens_per_second": rate}


def measurements(kit, imports, label, image, geometry, env, *, baseline=False):
    mount, volume_args, server, fixed_prompts, stream_prose, long_prompt = imports
    volumes = volume_args(kit)
    out = kit.out / label
    config = out / "kernel-tuning.json"
    config.parent.mkdir()
    if geometry is not None:
        config.write_text(json.dumps(geometry, indent=2) + "\n")
    tuning = ["-e", "HIBANA_RTX_TUNING_FILE=/kernel-tuning.json", *mount(config, "/kernel-tuning.json", True)] if geometry is not None else []
    verify_log = out / "verify-attention.log"
    kit.run("docker", "run", "--rm", "--gpus", "all", *volumes, *tuning,
            *mount(HERE / "rtx_verify_probe.py", "/probe.py", True), "-e", "HIBANA_CUDA_ARCH=12.0a",
            "--entrypoint", "python", image, "/probe.py", "baseline" if baseline else "candidate",
            output=verify_log, timeout=1200)
    # The shared server helper owns the container and creates its capture directory.
    with server(kit, image, label + "-serve", [*volumes, *tuning], arch="12.0a", extra_env=env):
        greedy = fixed_prompts(kit)
        prompt = long_prompt(kit, 30000)
        short = [stream_prose(kit, 0.0, 0) for _ in range(3)]
        long = [long_decode(kit, prompt) for _ in range(3)]
    if kit.dry:
        return {}
    verify = json.loads(verify_log.read_text().splitlines()[-1])
    result = {"geometry": geometry, "environment": env, "greedy": greedy,
              "short": short, "long": long, "verify": verify}
    kit.saved(f"{label}/measurement.json", result)
    return result


def ratios(reference, test):
    results = []
    for i in range(3):
        short = test["short"][i]["tokens_per_second"] / reference["short"][i]["tokens_per_second"]
        long = test["long"][i]["tokens_per_second"] / reference["long"][i]["tokens_per_second"]
        verify = reference["verify"]["verify_ms"][i] / test["verify"]["verify_ms"][i]
        results.append(math.prod((short, long, verify)) ** (1 / 3))
    return results


def matches(untuned, candidate):
    return (candidate["greedy"] == untuned["greedy"] and
            all(all(a["tokens"] == b["tokens"] for a, b in zip(candidate[k], untuned[k]))
                for k in ("short", "long")))


def axes(sms):
    scaled_verify = min(32, math.ceil(12 * sms / 48))
    return (
        ("geometry", "w3_scale", [1.0, 2.0, round(sms / 48, 4)]),
        ("geometry", "w3_splits", [{"13312,2560,16": n} for n in (2, 4)]),
        ("geometry", "verify_attention", [[2, n] for n in (12, 24, scaled_verify)]),
        ("geometry", "verify_norm_blocks", [96, sms, 2 * sms]),
        ("geometry", "qsa_splits", [8, 16, min(32, math.ceil(8 * sms / 48))]),
        ("environment", "HIBANA_SPEC_STEP_COST", ["0.025", "0.045", "0.065"]),
        ("environment", "SPEC", ["7", "8", "9"]),
        ("environment", "HIBANA_MOE_BUDGET", ["16:64", "18:64", "20:72"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "kit-dir", "recipe", "hf-cache", "data-dir"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--untuned-image", required=True)
    p.add_argument("--candidate-image", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--start-timeout", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or args.context < 30128 or args.start_timeout <= 0:
        p.error("check the port, context (at least 30128) and startup timeout")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("--out must be new or empty")
    if not (args.kit_dir / "port.py").is_file() or not (args.recipe / "tools/serve.sh").is_file():
        p.error("check the kit and recipe directories")
    sys.path.insert(0, str(args.kit_dir.resolve()))
    from port import Kit, fixed_prompts, long_prompt, mount, server, stream_prose, volume_args

    args.action, args.profile, args.tuning = "rtx-sweep", "fast", "v1.1"
    kit = Kit(args)
    imports = mount, volume_args, server, fixed_prompts, stream_prose, long_prompt
    results = ["# RTX PRO 6000 sweep", "", "| Candidate | Result | Paired speed ratios |", "|---|---|---|"]
    kit.saved("sweep-settings.json", {"repeats": 3, "plateau_gain": 0.03, "consecutive_sweeps": 3})

    def record(name, status, speeds=()):
        summary = ", ".join(f"{value:.3f}" for value in speeds)
        results.append(f"| {name} | {status} | {summary} |")
        (kit.out / "RESULTS.md").write_text("\n".join(results) + "\n")
        kit.note(f"{status} {name} {summary}".rstrip())

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        untuned = measurements(kit, imports, "untuned", args.untuned_image, None, DEFAULT_ENV, baseline=True)
        scaled = measurements(kit, imports, "scaled", args.candidate_image, {}, DEFAULT_ENV)
        if kit.dry:
            kit.saved("planned-axes.json", axes(188))
            record("dry run", "PASS")
            return 0
        if matches(untuned, scaled) and min(ratios(untuned, scaled)) > 1:
            best = scaled
            record("scaled", "KEEP", ratios(untuned, scaled))
        else:
            best = measurements(kit, imports, "neutral", args.candidate_image, NEUTRAL, DEFAULT_ENV)
            if not matches(untuned, best):
                raise RuntimeError("neither candidate configuration preserved untuned greedy outputs")
            record("scaled", "REJECT", ratios(untuned, scaled))
            record("neutral", "PASS", ratios(untuned, best))

        visited = set()
        plateau = sweep = 0
        while plateau < 3:
            sweep += 1
            start = best
            for group, field, choices in axes(untuned["verify"]["sms"]):
                for i, value in enumerate(dict.fromkeys(map(json.dumps, choices))):
                    geometry, env = dict(best["geometry"]), dict(best["environment"])
                    (geometry if group == "geometry" else env)[field] = json.loads(value)
                    signature = json.dumps([geometry, env], sort_keys=True)
                    if (geometry == best["geometry"] and env == best["environment"]) or signature in visited:
                        continue
                    visited.add(signature)
                    label = f"sweep-{sweep:02d}-{field.lower()}-{i + 1}"
                    try:
                        candidate = measurements(kit, imports, label, args.candidate_image, geometry, env)
                    except Exception as error:
                        kit.note(str(error))
                        record(label, "FAIL")
                        continue
                    paired = ratios(best, candidate)
                    against_untuned = ratios(untuned, candidate)
                    if matches(untuned, candidate) and min(paired) > 1 and min(against_untuned) > 1:
                        best = candidate
                        record(label, "KEEP", paired)
                    else:
                        record(label, "REJECT", paired)
            gain = statistics.median(ratios(start, best)) - 1
            plateau = plateau + 1 if gain < 0.03 else 0
            record(f"sweep {sweep}, {plateau}/3 below 3%", "PASS", [gain + 1])
            kit.saved("winning-kernel-tuning.json", best["geometry"])
            kit.saved("winning.json", {"environment": best["environment"], "kernel_tuning": best["geometry"],
                                       "relative_to_untuned": ratios(untuned, best)})
        record("three sweeps below 3%", "PASS")
        return 0
    except (Exception, KeyboardInterrupt) as error:
        kit.note(str(error))
        record("sweep", "FAIL")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
