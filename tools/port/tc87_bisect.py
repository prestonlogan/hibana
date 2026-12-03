"""Build the recipe's historical runtime steps and localize the Spark TC-87 regression."""

import argparse
import io
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tarfile

from port import Kit, server, volume_args

FILES = ("Dockerfile", "patches", "tools/serve.sh", "tools/download.sh", "tools/health.sh", "compose.yaml")
HISTORICAL = ("v1.0.0", "v1.1.1")
BUNDLE = "0004-v1.1-exact-speed-stack.patch"
FORK = "https://github.com/prestonlogan/hibana.git"
GROUPS = (
    ("guard-bias-host-transfer", ("hibana/engine/accept_graphs.py", "hibana/engine/spec.py", "hibana/engine/think_guard.py")),
    ("warmup", ("hibana/engine/executor.py",)),
    ("hyper-mix", ("hibana/kernels/csrc/hyper_mix_cuda.cu", "hibana/kernels/csrc/hyper_mix_tc.cu",
                   "hibana/kernels/hyper_mix_cuda.py", "hibana/model/flashnext/hyper.py")),
    ("expert-routing", ("hibana/kernels/flashnext_fused.py",)),
    ("w3-projection-exceptions", ("hibana/model/flashnext/model.py",)),
    ("distilled-draft", ("hibana/model/flashnext/mtp.py",)),
    ("sparse-attention", ("hibana/kernels/qsa/attention.py",)),
    ("w3-decode-geometry", ("hibana/kernels/csrc/w3_gemm.cu",)),
    ("w3-trunk-split", ("hibana/kernels/w3.py",)),
)


def git(recipe, *args):
    return subprocess.check_output(["git", "-C", recipe, *args])


def history(recipe):
    start, end = [git(recipe, "rev-parse", name + "^{commit}").decode().strip() for name in HISTORICAL]
    refs = git(recipe, "rev-list", "--reverse", "--topo-order", "--ancestry-path", f"{start}..{end}").decode().split()
    seen, builds = set(), []
    for rev in [start, *refs]:
        signature = tuple(git(recipe, "ls-tree", rev, "--", *FILES).splitlines())
        if signature not in seen:
            seen.add(signature)
            builds.append((rev, git(recipe, "show", "-s", "--format=%s", rev).decode().strip()))
    if not builds or end not in refs:
        raise ValueError("expected the v1.0.0 to v1.1.1 ancestry")
    return builds, end


def make_context(recipe, rev, context):
    archive = git(recipe, "archive", "--format=tar", rev, "Dockerfile", "patches", "tools/serve.sh")
    context.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(context, filter="data")


def patch_sections(patch):
    sections = re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)[1:]
    return {part.splitlines()[0].split()[2].removeprefix("a/"): part for part in sections}


def variants(patch):
    sections = patch_sections(patch)
    names = [path for _, group in GROUPS for path in group]
    if set(names) != sections.keys() or len(names) != len(sections):
        raise ValueError("patch 0004 file inventory differs from the bisect groups")
    yield "bundle-none", ""
    applied = []
    for label, group in GROUPS:
        applied.extend(group)
        yield label, "".join(sections[path] for path in applied)
    yield "full-without-trunk-split", "".join(part for path, part in sections.items() if path != "hibana/kernels/w3.py")


def score(report):
    if report["status"] != "completed" or report["tool_eval_bench_version"] != "3.1.1.dev5+g3dde22497":
        raise ValueError("expected the reporter's completed dev5 run")
    trials = report["trial_statistics"]["trials"]
    points = report["trial_statistics"]["per_scenario"]["TC-87"]["points"]
    if trials != 3 or len(points) != 3 or any(type(x) is not int or not 0 <= x <= 2 for x in points):
        raise ValueError("TC-87 must have three scored trials")
    entries = [entry for entry in report["scores"]["scenario_results"] if entry["scenario_id"] == "TC-87"]
    if len(entries) != 1:
        raise ValueError("expected one TC-87 scenario record")
    return points, entries[0]


def run_case(kit, context, name, image):
    args = kit.args
    historical = args.recipe
    args.recipe = context
    try:
        volumes = volume_args(kit)
        with server(kit, image, name, volumes, extra_env={
            "PARALLEL": "8", "DRAFT_VOCAB": "0", "HIBANA_DRAFT_VOCAB": "0",
        }):
            out = kit.out / name
            result = out / "tool-eval.json"
            scenarios = ("TC-84", "TC-87", "TC-90", "TC-92", "TC-101") if args.warm_matrix else ("TC-87",)
            kit.run(args.tool_eval, "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--api-key", "local-only", "--model", "local-ai", "--backend", "vllm",
                    "--hardmode-only", "--scenarios", *scenarios, "--no-think", "--temperature", "0",
                    "--timeout", "120", "--seed", "42", "--parallel", "1", "--trials", "3", "--no-live",
                    "--output-dir", out / "tool-runs", "--json-file", result,
                    output=out / "tool-eval.log", timeout=3600)
    finally:
        args.recipe = historical
    if kit.dry:
        return None
    points, entry = score(json.loads(result.read_text()))
    kit.saved(f"{name}/tc87.json", {"points": points, "scenario": entry})
    return points


def build_snapshot(kit, rev):
    tag = f"hibana-tc87:{rev[:12]}"
    context = kit.out / "contexts" / rev[:12]
    if kit.dry:
        kit.note(f"$ git archive {rev} Dockerfile patches tools/serve.sh into {context}")
    else:
        make_context(kit.args.recipe, rev, context)
    kit.run("docker", "build", "--platform", "linux/arm64", "--build-arg", f"HIBANA_REPO={FORK}",
            "-t", tag, context, output=kit.out / f"build-{rev[:12]}.log", timeout=7200)
    return tag, context


def build_variant(kit, parent_image, source_context, label, patch):
    tag = f"{parent_image}-{label}"
    context = kit.out / "contexts" / label
    if not kit.dry:
        context.mkdir()
        (context / "tools").mkdir()
        shutil.copy2(source_context / "tools/serve.sh", context / "tools/serve.sh")
        (context / "partial.patch").write_text(patch)
        (context / "Dockerfile").write_text(
            f"FROM {parent_image}\nCOPY partial.patch /tmp/partial.patch\n"
            f"RUN git apply -R /opt/patches/{BUNDLE} "
            "&& if [ -s /tmp/partial.patch ]; then git apply /tmp/partial.patch; fi "
            "&& .venv/bin/python -m compileall -q hibana\n"
        )
    kit.run("docker", "build", "--platform", "linux/arm64", "-t", tag, context,
            output=kit.out / f"build-{label}.log", timeout=7200)
    return tag, context


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "out", "hf-cache", "data-dir"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--tool-eval", default="tool-eval-bench")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--context", type=int, default=262144)
    p.add_argument("--start-timeout", type=int, default=1800)
    p.add_argument("--warm-matrix", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or args.start_timeout <= 0 or args.context < 4096:
        p.error("check the port, startup timeout and context")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("--out must be new or empty")
    args.recipe = args.recipe.resolve()
    args.action, args.tuning, args.profile = "tc87-bisect", "v1.1", "throughput"
    kit = Kit(args)
    records = []

    def record(stage, label, points, detail=""):
        verdict = "DRY" if kit.dry else "ERROR" if points is None else "GOOD" if points == [2, 2, 2] else "BAD"
        records.append({"stage": stage, "step": label, "verdict": verdict, "points": points, "detail": detail})
        kit.saved("steps.json", records)
        kit.note(f"{verdict} {stage} {label} {points or ''} {detail}".rstrip())
        return verdict

    def summary(passed, message, historical=None, culprit=None):
        status = "PASS" if passed else "FAIL"
        lines = ["# TC-87 Spark bisect", "", f"**{status}** {message}", "",
                 "| Stage | Step | Result | Points |", "|---|---|---|---|"]
        for item in records:
            stage, step, verdict, points = (item[k] for k in ("stage", "step", "verdict", "points"))
            lines.append(f"| {stage} | {step} | {verdict} | {points or ''} |")
        (kit.out / "RESULTS.md").write_text("\n".join(lines) + "\n")
        kit.saved("summary.json", {"passed": passed, "first_bad_build": historical, "first_bad_group": culprit,
                                   "message": message, "warm_matrix": args.warm_matrix})
        kit.note(f"{status} {message}")
        return 0 if passed else 1

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        version = kit.run(args.tool_eval, "--version")
        if not kit.dry and "3.1.1.dev5+g3dde22497" not in version:
            raise ValueError(f"expected the reporter's tool-eval-bench 3.1.1.dev5+g3dde22497, got {version}")
        builds, end = history(args.recipe)
        if not kit.dry:
            (kit.out / "contexts").mkdir()
        kit.saved("history.json", dict(builds))
        first = None
        for rev, title in builds:
            name = rev[:12]
            try:
                image, context = build_snapshot(kit, rev)
                points = run_case(kit, context, name, image)
                if record("build", name, points, title) == "BAD" and first is None:
                    first = rev, image, context
            except Exception as error:
                record("build", name, None, str(error))
        if not kit.dry:
            if records[0]["verdict"] != "GOOD" or first is None or any(item["verdict"] == "ERROR" for item in records):
                return summary(False, "The historical steps did not provide a complete good-to-bad bracket.")
            rev, image, context = first
            if not (context / "patches" / BUNDLE).is_file():
                return summary(False, "The first bad build has no patch 0004 to split.", rev)
        else:
            rev = end
            image = f"hibana-tc87:{end[:12]}"
            context = kit.out / "contexts" / end[:12]
        patch = git(args.recipe, "show", f"{rev}:patches/{BUNDLE}").decode()
        stage_start = len(records)
        for label, partial in variants(patch):
            try:
                derived, overlay = build_variant(kit, image, context, label, partial)
                record("patch", label, run_case(kit, overlay, label, derived))
            except Exception as error:
                record("patch", label, None, str(error))
        if kit.dry:
            return summary(True, "Dry-run build and benchmark commands recorded. No GPU actions ran.")
        stage = records[stage_start:]
        if stage[0]["verdict"] != "GOOD" or stage[-2]["verdict"] != "BAD" or any(item["verdict"] == "ERROR" for item in stage):
            return summary(False, "Patch-prefix controls did not establish a complete bracket.", rev)
        culprit = next(item["step"] for item in stage[1:-1] if item["verdict"] == "BAD")
        no_split = stage[-1]["verdict"]
        return summary(True, f"First bad patch group is {culprit}. Removing only the trunk split from the full patch was {no_split}.",
                       rev, culprit)
    except (Exception, KeyboardInterrupt) as error:
        return summary(False, str(error))


if __name__ == "__main__":
    raise SystemExit(main())
