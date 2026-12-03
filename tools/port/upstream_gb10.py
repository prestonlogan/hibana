"""Run Hibana's GB10 pull request checks against a pinned upstream main."""

import argparse
from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys

MAIN = "0c4417e09d23b04eeeb49e51d7bd64c12dae308f"


@dataclass(frozen=True)
class Arm:
    branch: str
    targets: tuple[str, ...] = ("flashnext",)
    common: tuple[str, ...] = ()
    candidate: tuple[str, ...] = ()
    lossy: bool = False


ARMS = {
    "stale-lock": Arm("fix/stale-extension-lock", targets=()),
    "qsa-split": Arm("perf/qsa-splitk-decode-rebased"),
    "w3-decode": Arm("perf/w3-gated-decode-geometry-rebased"),
    "hyper-mix": Arm("perf/hyper-mix-cuda-rebased", candidate=("HIBANA_HYPER_MIX_CUDA=16",), lossy=True),
    "mtp-qsa": Arm("perf/mtp-qsa-guided-draft-rebased", candidate=("HIBANA_MTP_QSA_GUIDE=1",)),
    "smooth-streaming": Arm("upstream/smooth-streaming-r2", candidate=("HIBANA_SMOOTH_STREAMING=1",)),
    "cute-int8": Arm("upstream/cute-int8-prefill-r2", targets=("flashnext", "qwen38"), common=("HIBANA_SSM_STATE=int8",),
                     candidate=("HIBANA_GDN_CUTE_INT8_PREFILL=1",), lossy=True),
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def pairs(values, flag="--env"):
    return [item for value in values for item in (flag, value)]


def measurement_summary(directory):
    summary = (directory / "SUMMARY.md").read_text().partition("\n")[2].strip()
    return re.sub(r"^(#{1,4}) ", r"##\1 ", summary, flags=re.M)


class CheckRun:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.repo = args.hibana
        self.dry = args.dry_run
        self.venv = args.venv or self.out / "venv"
        self.python = str(self.venv / "bin/python")
        self.main_tree = self.out / "trees" / "main"
        self.config = self.out / "spark.env"
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("HIBANA_", "SHARAR_")) and key != "PYTHONPATH"}
        self.env.update(HIBANA_CONFIG_FILE=str(self.config), UV_PROJECT_ENVIRONMENT=str(self.venv), HF_HUB_OFFLINE="1")

    def note(self, line):
        print(line, flush=True)
        with (self.out / "commands.log").open("a") as log:
            log.write(line + "\n")

    def command(self, directory, logfile, *cmd, env=()):
        overrides = dict(value.split("=", 1) for value in env)
        command = shlex.join([*env, *map(str, cmd)])
        self.note(f"(cd {shlex.quote(str(directory))} && {command}) > {shlex.quote(str(logfile))}")
        if not self.dry:
            with logfile.open("w") as stream:
                subprocess.run(cmd, cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                               env={**self.env, **overrides}, check=True)
        return command

    def checkout(self, ref, tree, logfile):
        self.command(self.repo, logfile, "git", "worktree", "add", "--detach", tree, ref)

    def setup(self):
        self.note(f"Baseline {MAIN}")
        if not self.dry:
            values = {
                "HIBANA_HF_CACHE": self.args.hf_cache, "HIBANA_FLASHNEXT_CACHE": self.args.hf_cache,
                "HIBANA_RESULTS": self.out,
            }
            self.config.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
            weights = self.out / "w3-checkpoints"
            weights.mkdir()
            for link in (self.args.data_dir / "w3-checkpoints").glob("*-current"):
                (weights / link.name).symlink_to(link.resolve(), target_is_directory=True)
            (self.out / ".gpu.lock").symlink_to(self.args.data_dir / ".gpu.lock")
        self.checkout(MAIN, self.main_tree, self.out / "main-checkout.log")
        self.command(self.main_tree, self.out / "environment.log", "uv", "sync", "--frozen", "--group", "eval", "--inexact",
                     env=(f"UV_PROJECT_ENVIRONMENT={self.venv}",))

    def record(self, kind, name):
        pattern = f"????-??-??-{kind}-{name}"
        if self.dry:
            return self.out / "reviews" / f"{date.today():%Y-%m-%d}-{kind}-{name}"
        found = list((self.out / "reviews").glob(pattern))
        if len(found) != 1:
            raise RuntimeError(f"expected one {kind} result for {name}, found {len(found)}")
        return found[0]

    def pinned_weights(self, target):
        path = self.out / "w3-checkpoints" / f"{target}-current"
        if self.dry or (path / "manifest.json").is_file():
            return (f"HIBANA_W3_CHECKPOINT={path.resolve()}",)
        if target == "flashnext":
            raise RuntimeError(f"cached Flash-Next W3 checkpoint missing: {path}")
        return ()

    def run_eval_pair(self, name, target, tree, options, common, candidate, logdir, checks, measurements, *, long_speed=False):
        args = ("--target", target, "--profile", "fast", "--port", str(self.args.port), *options)
        evaluate = (str(Path(__file__).resolve()), "--long-evaluate") if long_speed else ("tools/evaluate.py",)
        base_name = f"{name}-main"
        base = self.command(self.main_tree, logdir / f"{base_name}.log", self.python, *evaluate, *args,
                            "--name", base_name, *pairs(common))
        baseline = self.record("evaluate", base_name)
        if not self.dry:
            self.check_identity(baseline, MAIN)
            if "--speed" in options:
                self.check_speed_baseline(baseline, expected_tokens=100000 if long_speed else None)
        checks.append(f"- `{base}`" + ("." if self.dry else " completed."))

        test_name = f"{name}-candidate"
        cand = self.command(tree, logdir / f"{test_name}.log", self.python, *evaluate, *args,
                            "--name", test_name, "--baseline", baseline, *pairs(common + candidate))
        comparison = self.record("evaluate", test_name)
        if not self.dry:
            self.check_identity(comparison, git(tree, "rev-parse", "HEAD"))
            manifest = json.loads((comparison / "manifest.json").read_text())
            if Path(manifest["baseline"]) != baseline:
                raise RuntimeError(f"wrong baseline in {comparison}")
            data = json.loads((comparison / "compare.json").read_text())
            if not data["tasks"]:
                raise RuntimeError(f"no paired quality tasks in {comparison}")
            if "--speed" in options:
                speed = json.loads((comparison / "speed" / "summary.json").read_text())
                if not speed["completed"] or set(speed["comparison"]) != set(speed["cases"]):
                    raise RuntimeError(f"incomplete paired speed results in {comparison}")
            measurements.extend((f"### {name}", "", measurement_summary(comparison), ""))
        checks.append(f"- `{cand}`" + ("." if self.dry else " completed with paired results."))

    @staticmethod
    def check_identity(directory, commit):
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["engine"] != commit:
            raise RuntimeError(f"{directory} did not run on {commit}")

    @staticmethod
    def check_speed_baseline(directory, expected_tokens=None):
        speed = directory / "speed"
        summary = json.loads((speed / "summary.json").read_text())
        if not summary["completed"] or not summary["cases"] or not (speed / "frozen-inputs.json").is_file():
            raise RuntimeError(f"incomplete speed baseline in {directory}")
        if expected_tokens and any(row["input_tokens"] != expected_tokens for row in summary["cases"].values()):
            raise RuntimeError(f"speed baseline in {directory} missed the long context")

    def run_h2h(self, name, arm, target, common, ref, head, logdir, checks, measurements):
        command = self.command(
            self.main_tree, logdir / f"{name}-h2h.log", self.python, "tools/h2h_pr.py",
            "--target", target, "--pr", ref, "--base", MAIN, "--name", name, "--port", str(self.args.port - 100),
            env=common + arm.candidate,
        )
        if not self.dry:
            result = self.record("h2h", name)
            manifest = json.loads((result / "manifest.json").read_text())
            if manifest["refs"] != {"base": MAIN, "pr": head}:
                raise RuntimeError(f"wrong refs in {result}")
            report = (result / "report.md").read_text().strip()
            rows = [line.split("|")[1:-1] for line in report.splitlines() if line.startswith("|")][2:]
            if not rows or any(len(row) != 6 or not all(cell.strip() for cell in row) for row in rows):
                raise RuntimeError(f"incomplete head-to-head table in {result}")
            measurements.extend((f"### {name} head-to-head", "", report, ""))
        checks.append(f"- `{command}`" + ("." if self.dry else " completed."))

    def run_lossy(self, name, arm, target, tree, common, logdir, checks, measurements):
        command = self.command(
            tree, logdir / f"{name}-lossy.log", self.python, "tools/lossy_gate.py",
            "--target", target, "--profile", "fast", "--baseline-profile", "fast",
            "--name", name, "--port", str(self.args.port - 100),
            *pairs(common, "--baseline-env"), *pairs(common + arm.candidate),
        )
        if not self.dry:
            result = self.record("lossy-gate", name)
            self.check_identity(result, git(tree, "rev-parse", "HEAD"))
            card = json.loads((result / "scorecard.json").read_text())
            measurements.extend((f"### {name} lossy gate", "", measurement_summary(result), ""))
            checks.append(f"- `{command}` reported **{card['verdict']}**.")
            if card["verdict"] not in ("exact", "fast"):
                raise RuntimeError(f"lossy gate {card['verdict']}; see {result}")
        else:
            checks.append(f"- `{command}`.")

    def check_arm(self, name, arm):
        logdir = self.out / name
        logdir.mkdir()
        tree = self.out / "trees" / name
        ref = f"refs/remotes/origin/{arm.branch}"
        head = ref
        checks, measurements = [], []
        passed = False
        try:
            if not self.dry:
                head = git(self.repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
                if git(self.repo, "merge-base", MAIN, head) != MAIN:
                    raise RuntimeError(f"{arm.branch} does not contain {MAIN}")
                if git(self.repo, "show", f"{MAIN}:uv.lock") != git(self.repo, "show", f"{head}:uv.lock"):
                    raise RuntimeError(f"{arm.branch} does not share the pinned main dependency lock")
                for value in arm.candidate:
                    key = value.split("=", 1)[0]
                    found = subprocess.run(["git", "-C", self.repo, "grep", "-q", "-F", key, MAIN, "--", "hibana"])
                    if found.returncode != 1:
                        raise RuntimeError(f"cannot set {key} for head-to-head: it may affect the pinned main arm")
            self.checkout(head, tree, logdir / "checkout.log")
            gpu_log = logdir / "gpu.log"
            gpu_env = ("HIBANA_RUN_GPU=1",)
            if name == "stale-lock":
                gpu_env += (f"TORCH_EXTENSIONS_DIR={logdir / 'torch-extensions'}",)
            command = self.command(tree, gpu_log, self.python, "-m", "pytest", "tests/unit", "tests/gpu", "-ra", "-x",
                                   env=gpu_env)
            summary = "" if self.dry else gpu_log.read_text().strip().splitlines()[-1].strip("= ")
            if not self.dry and not re.search(r"\b[1-9][0-9]* passed\b", summary):
                raise RuntimeError(f"GPU test summary missing in {gpu_log}")
            checks.append(f"- `{command}`" + (f" completed with {summary}." if summary else "."))
            for target in arm.targets:
                label = name if len(arm.targets) == 1 else f"{name}-{target}"
                common = arm.common + self.pinned_weights(target)
                profiles = [("", common)]
                if name == "qsa-split":
                    profiles.append(("-fp8-kv", (*common, "HIBANA_KV_FORMAT=fp8")))
                for suffix, settings in profiles:
                    self.run_eval_pair(label + suffix, target, tree, ("--speed", "--suite", "quick"),
                                       settings, arm.candidate, logdir, checks, measurements)
                if name == "mtp-qsa":
                    options = ("--speed", "--tasks", "ruler2-128k", "--limit", "12", "--concurrency", "1")
                    self.run_eval_pair(f"{label}-long", target, tree, options, common, arm.candidate,
                                       logdir, checks, measurements, long_speed=True)
                self.run_h2h(label, arm, target, profiles[-1][1], ref, head, logdir, checks, measurements)
                if arm.lossy:
                    self.run_lossy(label, arm, target, tree, common, logdir, checks, measurements)
            passed = True
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
            self.note(f"FAIL {name}: {error}. Logs: {logdir}")
            checks.append(f"- Failed: {error}. See the logs in `{logdir.name}/`.")
        finally:
            prefix = ["Dry run. Planned commands only.", ""] if self.dry else []
            header = ["## Checks run", "", f"Upstream main `{MAIN}`. Candidate `{head}`.", ""]
            fallback = ["No measurements collected."] if self.dry or not passed else ["The full suite used a fresh extension cache. See the GPU log for first-use builds and the extension lock regression."]
            (logdir / "PR.md").write_text("\n".join([*prefix, *header, *checks, "", "## Measurements", "",
                                                     *(measurements or fallback), ""]))
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hibana", "out", "hf-cache", "data-dir", "venv"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).expanduser().resolve(), required=name != "venv")
    parser.add_argument("--port", type=int, default=30200, help="evaluate port (30200-30299); other tools use port minus 100")
    parser.add_argument("--arm", action="append", choices=ARMS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 30200 <= args.port <= 30299:
        parser.error("--port must be in 30200-30299")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "trees").mkdir()
    run = CheckRun(args)
    run.setup()
    results = {name: run.check_arm(name, arm) for name, arm in ARMS.items() if not args.arm or name in args.arm}
    heading = "Dry run" if args.dry_run else "GB10 checks"
    report = [f"# {heading}", "", f"Base `{MAIN}`", ""]
    for name, passed in results.items():
        state = "planned" if args.dry_run and passed else "passed" if passed else "failed"
        report.append(f"- [{name}]({name}/PR.md) {state}")
    (args.out / "RESULTS.md").write_text("\n".join(report) + "\n")
    return 0 if all(results.values()) else 1


def long_evaluate(args):
    """Use evaluate.py's own pairing and ask its speed driver for a guide-eligible input."""
    evaluate = runpy.run_path("tools/evaluate.py")["main"]
    evals_cmd = evaluate.__globals__["evals_cmd"]

    def cmd(python, module, *options):
        if module == "evals.speed":
            options += ("--input-tokens", "100000")
        return evals_cmd(python, module, *options)

    evaluate.__globals__["evals_cmd"] = cmd
    return evaluate(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--long-evaluate"]:
        raise SystemExit(long_evaluate(sys.argv[2:]))
    raise SystemExit(main())
