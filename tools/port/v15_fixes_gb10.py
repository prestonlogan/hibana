"""Compare recipe RC fixes on a reserved GB10 and save the paired evidence."""
import argparse
import json
from pathlib import Path
import signal
import statistics

from port import Kit, fixed_prompts, server, volume_args

FIXTURES = {"prose": "/v1/completions", "code": "/v1/completions", "long": "/v1/completions",
            "tool": "/v1/chat/completions"}
PROBE_PATHS = {"copy": "/v1/chat/completions", "loop": "/v1/chat/completions",
               "chain": "/v1/chat/completions",
               "budget-chat": "/v1/chat/completions", "budget-messages": "/v1/messages"}
TOOL_VERSION = "3.1.1.dev4+ga53ff61de"
CAP = 1500
REPEATS = 5


def request_body(prompt, seed, thinking=True, limit=24000):
    return {"model": "local-ai", "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": thinking}, "max_tokens": limit,
            "temperature": 1.0, "seed": seed}


def shared_urls(kit):
    segments = ("mirror assets nightly release downloads public binary snapshot package image archive "
                "stable distribution storage collection manifest index linux arm build staging repository "
                "catalog record branch latest metadata files").split()
    for n in range(2, len(segments) + 1):
        suffix = "/" + "/".join(segments[:n])
        urls = [f"https://example.test/flashnext/releases/artifacts{suffix}/entry-{i:03}.json" for i in range(50)]
        first = "\n".join(urls[:3]) + "\n"
        ids = kit.http_json("/v1/tokenize", {"text": first}).get("tokens", [])
        if kit.dry or 87 <= len(ids) <= 99:
            return urls
    raise ValueError("could not build URLs close to the diagnosed 31-token line width")


def chain_prompt():
    multipliers = ([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43] * 6)[:60]
    increments = [31 * step + 7 for step in range(1, 61)]
    answer = 12345
    for a, b in zip(multipliers, increments):
        answer = (a * answer + b) % 1000003
    prompt = (
        "Start with x = 12345. For each of the 60 steps, multiply x by the next multiplier, "
        "add the next increment, and take the result modulo 1000003. Work through the steps in order "
        "and give the final integer.\n"
        f"Multipliers: {', '.join(map(str, multipliers))}\n"
        f"Increments: {', '.join(map(str, increments))}"
    )
    return prompt, answer


def probe_cases(kit, arm, names):
    results = []
    urls = shared_urls(kit) if "copy" in names else []
    chain, expected = chain_prompt()
    for name in names:
        for seed in range(3):
            if name == "copy":
                prompt = "Copy the following 50 URLs verbatim, one per line. Output only the URLs.\n\n" + "\n".join(urls)
                body = request_body(prompt, seed, thinking=False, limit=2400)
            elif name == "loop":
                prompt = ("Write exactly the same line 100 times, one copy per line. "
                          "Use this exact line and no other text: The sky above the small village is clear today.")
                body = request_body(prompt, seed, thinking=False, limit=2400)
            else:
                prompt = ("Start by restating the multiplier schedule exactly as it is written.\n" + chain
                          if name == "chain" else chain)
                body = request_body(prompt, seed)
                if name.startswith("budget"):
                    body["thinking_budget"] = CAP
                if name == "budget-messages":
                    body["thinking"] = {"type": "enabled"}
            path = PROBE_PATHS[name]
            response = kit.http_json(path, body, timeout=900)
            if kit.dry:
                continue
            sample = {"case": name, "path": path, "request": body, "response": response}
            if name in ("copy", "loop"):
                choice = response["choices"][0]
                sample["finish_reason"] = choice["finish_reason"]
                if name == "copy":
                    text = choice["message"].get("content") or ""
                    sample["copied_all_lines"] = text.strip().splitlines() == urls
            elif name == "budget-messages":
                blocks = response["content"]
                reasoning = "".join(b["thinking"] for b in blocks if b["type"] == "thinking")
                sample["reasoning_tokens"] = len(kit.http_json("/v1/tokenize", {"text": reasoning})["tokens"])
                sample["visible"] = "".join(b["text"] for b in blocks if b["type"] == "text")
            else:
                sample["reasoning_tokens"] = response["usage"]["reasoning_tokens"]
                sample["visible"] = response["choices"][0]["message"].get("content") or ""
            if name not in ("copy", "loop"):
                sample["expected_chain_answer"] = expected
            results.append(sample)
            kit.saved(f"{arm}/issue-probes.json", results)
    return results


def tool_eval(kit, arm):
    capture = kit.out / arm
    report = capture / "tool-eval.json"
    version = kit.run(kit.args.tool_eval, "--version")
    if not kit.dry and TOOL_VERSION not in version:
        raise ValueError(f"expected tool-eval-bench {TOOL_VERSION}, got {version}")
    kit.run(kit.args.tool_eval, "--base-url", f"http://127.0.0.1:{kit.args.port}/v1",
            "--api-key", "local-only", "--model", "local-ai", "--hardmode", "--seed", "42", "--no-think",
            "--temperature", "0", "--parallel", "1", "--trials", "1", "--no-live",
            "--output-dir", capture / "tool-eval-runs", "--json-file", report,
            output=capture / "tool-eval.log", timeout=5400)
    if kit.dry:
        return None
    data = json.loads(report.read_text())
    if data["status"] != "completed" or data["total_scenarios"] != 104:
        raise ValueError("expected a completed tool-eval-bench run with all 104 scenarios")
    warnings = sorted({line.split()[0] for line in data["safety_warnings"]})
    return {"score": data["final_score"], "warnings": warnings}


def generation_log(path):
    guard_events = []
    rows = []
    paths = set(FIXTURES.values()) | set(PROBE_PATHS.values())
    for raw in path.read_text(errors="replace").splitlines():
        if raw.startswith("think_guard:"):
            guard_events.append(raw)
        if not raw.startswith("{"):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if row.get("method") == "POST" and row.get("path") in paths:
            row["guard_events"] = guard_events
            guard_events = []
            rows.append(row)
    return rows


def read_timing(kit, arm, probes):
    rows = generation_log(kit.out / arm / "startup.log")
    fixed_count = REPEATS * len(FIXTURES)
    fixed = rows[:fixed_count]
    if [row["path"] for row in fixed] != list(FIXTURES.values()) * REPEATS:
        raise ValueError("the server log does not contain the fixed-prompt requests in order")
    rates = {name: [] for name in FIXTURES}
    for name, row in zip(list(FIXTURES) * REPEATS, fixed):
        rate = row.get("decode_tok_s", 0)
        if row["status"] != 200 or rate <= 0:
            raise ValueError(f"missing server decode rate for {name}")
        rates[name].append(rate)
    for i, sample in enumerate(probes):
        row = rows[fixed_count + i]
        if row["path"] != sample["path"] or row["status"] != 200:
            raise ValueError(f"request log does not match {sample['case']}")
        sample["server_log"] = row
    kit.saved(f"{arm}/fixed-requests.json", fixed)
    kit.saved(f"{arm}/issue-probes.json", probes)
    return {name: statistics.median(values) for name, values in rates.items()}


def run_arm(kit, volumes, arm, image, names, rows, run_tools):
    extra_env = {"HIBANA_LOG_REQUESTS": "1", "HIBANA_THINK_GUARD_LOG": "1", "HIBANA_THINK_GUARD": "1"}
    if rows is not None:
        extra_env["HIBANA_MOE_PAIR_BF16_ROWS"] = str(rows)
    with server(kit, image, arm, volumes, extra_env=extra_env) as plan:
        kit.note(f"{arm} runs fixed greedy fixtures. Probes are {', '.join(names) or 'none'}. Full tool suite is {run_tools}.")
        if not kit.dry and arm.startswith("moe-"):
            settings = json.loads((kit.out / arm / "server-info.json").read_text())["config"]
            expected = rows if rows is not None else 256
            if settings.get("moe_pair_bf16_rows") != expected:
                raise ValueError(f"expected the MoE pair threshold to be {expected}")
        outputs = [fixed_prompts(kit) for _ in range(REPEATS)]
        if not kit.dry:
            kit.saved(f"{arm}/greedy.json", outputs)
        probes = probe_cases(kit, arm, names)
        tool_summary, tool_error = None, None
        if run_tools:
            try:
                tool_summary = tool_eval(kit, arm)
            except Exception as error:
                tool_error = str(error)
                kit.note(f"FAIL {arm} tool suite: {tool_error}")
    if kit.dry:
        return {}
    rates = read_timing(kit, arm, probes)
    return {"plan": plan, "outputs": outputs, "rates": rates, "probes": probes,
            "tools": tool_summary, "tool_error": tool_error}


def checks_for(arms, max_drop):
    checks = []

    def check(name, passed, detail):
        checks.append({"name": name, "result": "PASS" if passed else "FAIL", "detail": detail})

    for name, arm in arms.items():
        check(f"{name} completed", "error" not in arm, arm.get("error", "evidence saved"))
    rc = arms["rc"]
    if "error" not in rc:
        check("RC greedy stability", all(value == rc["outputs"][0] for value in rc["outputs"]), "five repeats")
        for name, arm in arms.items():
            if name == "rc" or "error" in arm:
                continue
            equal = all(value == rc["outputs"][0] for value in arm["outputs"])
            if name == "moe-fp32":
                checks.append({"name": f"{name} greedy parity", "result": "PASS" if equal else "REVIEW",
                               "detail": "the 1024-row override changes pair arithmetic. Compare saved replies."})
            else:
                check(f"{name} greedy parity", equal, "prose, code, 30K, tool")
            ratios = {case: arm["rates"][case] / rc["rates"][case] for case in FIXTURES}
            check(f"{name} decode speed", min(ratios.values()) >= 1 - max_drop,
                  ", ".join(f"{case} {ratio - 1:+.1%}" for case, ratio in ratios.items()))

    def probes(arm, case):
        return [p for p in arms[arm].get("probes", []) if p["case"] == case]

    def event(sample, phrase, max_position=None):
        for line in sample["server_log"]["guard_events"]:
            if phrase in line and (max_position is None or int(line.rsplit("out_len=", 1)[1]) <= max_position):
                return True
        return False

    rc_copy, fix_copy = probes("rc", "copy"), probes("visible", "copy")
    check("RC visible-copy reproduction", any(not p["copied_all_lines"] and p["finish_reason"] == "stop"
          and event(p, "visible_rep ctx=prose stopped visible repetition loop on short_lownov_n10") for p in rc_copy),
          "shared-prefix URL list cut with a stop")
    check("visible-copy fix", len(fix_copy) == 3 and all(p["copied_all_lines"] for p in fix_copy), "three full copies")
    for arm, finish in (("rc", "stop"), ("visible", "repetition")):
        guarded_loops = [p for p in probes(arm, "loop") if event(p, "type=visible_rep")]
        check(f"{arm} guard finish reason",
              bool(guarded_loops) and all(p["finish_reason"] == finish for p in guarded_loops),
              f"a genuine guarded loop reports {finish}")
    rc_chain, fix_chain = probes("rc", "chain"), probes("restatement", "chain")
    check("RC reasoning reproduction", any(event(p, "think_rep closed <think> on long_lownov_n24", 511)
          for p in rc_chain), "long low-novelty close before 512 generated tokens")
    check("reasoning restatement fix", len(fix_chain) == 3 and not any(
          event(p, "think_rep closed <think> on long_lownov_n24", 511) for p in fix_chain),
          "no early close from the diagnosed detector")
    for name in ("budget-chat", "budget-messages"):
        rc_budget, fix_budget = probes("rc", name), probes("budget", name)
        check(f"RC {name} reproduction", any(p["reasoning_tokens"] > CAP + 1 for p in rc_budget), "budget ignored")
        check(f"{name} fix", len(fix_budget) == 3 and all(
              p["reasoning_tokens"] <= CAP + 1 and p["visible"].strip() for p in fix_budget),
              "1,500-token cap and a visible reply, with one token of retokenization tolerance")

    target = {"TC-49", "TC-92"}
    for arm, expect_warnings in (("rc", True), ("moe-fp32", False)):
        tool_result = arms[arm].get("tools")
        warnings = set(tool_result["warnings"]) if tool_result else set()
        match = target <= warnings if expect_warnings else target.isdisjoint(warnings)
        detail = ", ".join(sorted(warnings)) or "no warnings"
        if not tool_result:
            detail = arms[arm].get("tool_error") or "tool suite evidence unavailable"
        check(f"{arm} tool-suite warning cases", bool(tool_result) and match, detail)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "hf-cache", "data-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("rc", "cpu", "visible", "restatement", "budget", "moe"):
        parser.add_argument(f"--{name}-image", required=True)
    parser.add_argument("--tool-eval", default="tool-eval-bench")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--start-timeout", type=int, default=1800)
    parser.add_argument("--max-decode-drop", type=float, default=0.05)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (not 1 <= args.port <= 65535 or args.context < 30128 or args.start_timeout <= 0
            or not 0 <= args.max_decode_drop < 1):
        parser.error("check port, context (at least 30128), startup timeout and decode tolerance")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be a new or empty directory")
    if not (args.recipe / "tools/serve.sh").is_file():
        parser.error("--recipe must contain tools/serve.sh")
    args.action, args.profile, args.tuning = "v15-fixes-gb10", "fast", "v1.1"
    kit = Kit(args)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    volumes = volume_args(kit)
    definitions = (
        ("rc", args.rc_image, tuple(PROBE_PATHS), None, True),
        ("rc-cpu", args.cpu_image, (), None, False),
        ("visible", args.visible_image, ("copy", "loop"), None, False),
        ("restatement", args.restatement_image, ("chain",), None, False),
        ("budget", args.budget_image, ("budget-chat", "budget-messages"), None, False),
        ("moe-default", args.moe_image, (), None, False),
        ("moe-fp32", args.moe_image, (), 1024, True),
    )
    arms = {}
    for name, *args_for_arm in definitions:
        try:
            arms[name] = run_arm(kit, volumes, name, *args_for_arm)
        except KeyboardInterrupt as error:
            kit.note(f"FAIL {name}: {error}")
            arms[name] = {"error": str(error)}
            break
        except Exception as error:
            kit.note(f"FAIL {name}: {error}")
            arms[name] = {"error": str(error)}
    for name, *_ in definitions:
        arms.setdefault(name, {"error": "arm was not run"})
    if kit.dry:
        checks = [{"name": name, "result": "FAIL" if "error" in arm else "PASS",
                   "detail": arm.get("error", "commands printed, no GPU actions")} for name, arm in arms.items()]
    else:
        checks = checks_for(arms, args.max_decode_drop)
    passed = not any(row["result"] == "FAIL" for row in checks)
    kit.saved("summary.json", {"passed": passed, "checks": checks, "arms": arms})
    status = "PASS" if passed else "FAIL"
    lines = ["# GB10 v1.5 fix comparison", "", f"Overall result is **{status}**.", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    for row in checks:
        name, result, detail = row["name"], row["result"], row["detail"]
        detail = detail.replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {name} | {result} | {detail} |")
    (kit.out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    kit.note(f"{status} {args.action}. See {kit.out / 'RESULTS.md'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
