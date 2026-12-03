"""EngineConfig: one value from the environment, installed once, read at construction."""
import pytest
from pathlib import Path

from hibana.engine import config
from hibana.engine.config import EngineConfig


def test_defaults_match_the_old_module_defaults():
    c = EngineConfig.from_env({})
    assert (c.w3_decode, c.w3_checkpoint, c.w3_warning, c.stable_numerics, c.device_accept) == (False, None, None, False, False)
    assert (c.flashnext_trunk, c.draft_head, c.draft_head_rescore, c.draft_vocab) == ("fp8", "fp8", 8, 0)
    assert (c.accept_default, c.qsa_sparse_graphs, c.ssd_gib, c.traces_max_mib) == ("off", True, 200.0, 32768)
    assert not c.ssd and c.max_context is None and c.spec is None and c.cuda_arch == "12.1a"


def test_accept_soft_is_a_finite_number_at_least_zero():
    assert EngineConfig.from_env({}).accept_soft == 0.0 and EngineConfig.from_env({"HIBANA_ACCEPT_SOFT": "0.5"}).accept_soft == 0.5
    for bad in ("inf", "nan", "-1", "x"):
        with pytest.raises(ValueError, match="HIBANA_ACCEPT_SOFT must be a finite number >= 0"):
            EngineConfig.from_env({"HIBANA_ACCEPT_SOFT": bad})


def test_environment_names_are_unchanged():
    c = EngineConfig.from_env({"HIBANA_W3_DECODE": "1", "HIBANA_DRAFT_HEAD": "w3", "HIBANA_SPEC": "4", "HIBANA_QSA_SPARSE_GRAPHS": "0",
                               "HIBANA_SSD": "1", "HIBANA_MAX_CONTEXT": "0", "HIBANA_TRACES_MAX_MIB": "",
                               "HIBANA_FLASHNEXT_CACHE": "/fn", "HF_HOME": "/hf"})
    assert c.w3_decode and c.draft_head == "w3" and c.spec == "4" and not c.qsa_sparse_graphs
    assert c.ssd and c.max_context is None and c.traces_max_mib == 32768
    assert c.model_cache("HIBANA_FLASHNEXT_CACHE") == "/fn" and c.hf_cache == "/hf"
    assert EngineConfig.from_env({"HIBANA_HF_CACHE": "/a", "HF_HOME": "/b"}).hf_cache == "/a"


def test_recipe_settings_keep_blank_defaults_and_visible_window_fallbacks():
    defaults = EngineConfig.from_env({})
    assert (defaults.vision_max_pixels, defaults.warmup_prefill_tokens) == (4194304, 4096)
    assert (defaults.tg_long_n, defaults.tg_long_vis_n, defaults.tg_short_win, defaults.tg_short_vis_win) == (24, 64, 512, 256)
    cfg = EngineConfig.from_env({
        "HIBANA_VISION_MAX_PIXELS": "1048576", "HIBANA_WARMUP_PREFILL_TOKENS": "",
        "HIBANA_LOG_REQUESTS": " Off ", "HIBANA_THINK_SOFT_FIRM_BIAS": "",
        "HIBANA_TG_LONG_N": "32", "HIBANA_TG_SHORT_WIN": "128", "HIBANA_TG_SHORT_VIS_WIN": "72",
    })
    assert (cfg.vision_max_pixels, cfg.warmup_prefill_tokens, cfg.log_requests) == (1048576, 0, False)
    assert (cfg.think_soft_firm_bias, cfg.tg_long_vis_n, cfg.tg_short_vis_win) == (16.0, 32, 72)


def test_install_and_using_scope_the_process_value(monkeypatch):
    monkeypatch.setenv("HIBANA_W3_DECODE", "1")
    assert config.current().w3_decode
    config.install(config.current().replace(w3_decode=False))
    monkeypatch.setenv("HIBANA_W3_DECODE", "1")
    assert not config.current().w3_decode  # installed values are not re-read from the environment
    with config.using(EngineConfig(w3_decode=True)):
        assert config.current().w3_decode
    assert not config.current().w3_decode


def test_config_is_frozen_and_describable():
    c = EngineConfig()
    with pytest.raises(Exception):
        c.w3_decode = True
    assert c.describe()["draft_head"] == "fp8" and len(c.describe()) == len(EngineConfig.__dataclass_fields__)


def test_gdn_backend_configuration():
    assert EngineConfig.from_env({}).gdn_prefill == "auto"
    assert EngineConfig.from_env({"HIBANA_GDN_PREFILL": "triton"}).gdn_prefill == "triton"


def test_qsa_prefill_is_opt_in():
    assert EngineConfig.from_env({}).qsa_prefill_backend == "original"


@pytest.mark.parametrize("backend", ["original", "auto", "optimized"])
def test_qsa_prefill_backend_configuration(backend):
    cfg = EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend})
    assert cfg.qsa_prefill_backend == backend
    assert cfg.describe()["qsa_prefill_backend"] == backend
    assert "qsa_optimized_prefill" not in cfg.describe()


@pytest.mark.parametrize("backend", ["original", "auto", "optimized"])
@pytest.mark.parametrize("resident", ["auto", "0"])
def test_qsa_backend_preserves_ple_and_moe_settings(backend, resident):
    cfg = EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend,
                                "HIBANA_PLE_RESIDENT": resident,
                                "HIBANA_MOE_KEEP": "4", "HIBANA_MOE_BUDGET": "12:64"})
    assert cfg.qsa_prefill_backend == backend
    assert cfg.ple_resident == resident
    assert cfg.describe()["qsa_prefill_backend"] == backend
    assert cfg.describe()["ple_resident"] == resident
    assert (cfg.moe_keep, cfg.moe_budget, cfg.moe_budget_per_request) == (4, 64, 12)
    assert (cfg.describe()["moe_keep"], cfg.describe()["moe_budget"], cfg.describe()["moe_budget_per_request"]) == (4, 64, 12)
    assert cfg.replace(qsa_prefill_backend="original").ple_resident == resident
    assert (cfg.replace(qsa_prefill_backend="original").moe_keep,
            cfg.replace(qsa_prefill_backend="original").moe_budget) == (4, 64)
    assert cfg.replace(ple_resident="auto").qsa_prefill_backend == backend


@pytest.mark.parametrize("backend", ["eager", "fused", "AUTO", ""])
def test_qsa_prefill_backend_rejects_invalid_values(backend):
    with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
        EngineConfig(qsa_prefill_backend=backend)
    with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
        EngineConfig().replace(qsa_prefill_backend=backend)
    if backend:
        with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
            EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend})


def test_empty_qsa_prefill_environment_uses_default():
    assert EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": ""}).qsa_prefill_backend == "original"


def test_no_module_reads_hibana_variables_at_import():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[2] / "hibana"
    offenders = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in ("engine/config.py",) or rel.startswith(("kernels/fla/", "launch/")):
            continue  # launch/: the launcher's own settings (paths, peers, profiles), resolved before the engine starts
        if re.search(r"os\.environ[^\n]*HIBANA_|getenv\(\s*['\"]HIBANA_", path.read_text()):
            offenders.append(rel)
    assert offenders == []


# Run this file directly with PYTHONPATH=. and the pinned RC to regenerate the cases.
# Keep the generated cases so a recipe checkout can test them without the RC Git object.
_RC = "e6ad1ff82fe17658de6547ce3e36e79be3e10c59"
_RC_ENV_CASES = (
    ('HIBANA_CODE_FENCE_IDS', 'code_fence_ids', (52451, 71093), '71093,99999,99999', (71093, 99999)),
    ('HIBANA_DEFAULT_TEMPERATURE', 'default_temperature', None, '0.4', 0.4),
    ('HIBANA_DEFAULT_TOP_P', 'default_top_p', None, '0.4', 0.4),
    ('HIBANA_GDN_CONV_OVERLAP', 'gdn_conv_overlap', True, '0', False),
    ('HIBANA_HYPER_MIX_CUDA', 'hyper_mix_cuda', 0, '1', 1),
    ('HIBANA_LOG_IGNORE', 'log_ignore', '', ' rc-override ', ' rc-override '),
    ('HIBANA_LOG_REQUESTS', 'log_requests', True, '0', False),
    ('HIBANA_MOE_OVERLAP', 'moe_overlap', True, '0', False),
    ('HIBANA_MTP_W3_EXPERTS', 'mtp_w3_experts', False, '1', True),
    ('HIBANA_MTP_W3_EXPERTS_PATH', 'mtp_w3_experts_path', '', ' rc-override ', 'rc-override'),
    ('HIBANA_MTP_WEIGHTS', 'mtp_weights', '', ' rc-override ', 'rc-override'),
    ('HIBANA_QSA_QKV_OVERLAP', 'qsa_qkv_overlap', True, '0', False),
    ('HIBANA_RESULTS', 'results_dir', '/data', '/tmp/hibana-rc-override', '/tmp/hibana-rc-override'),
    ('HIBANA_ROUTE_BETA', 'route_beta', 0.0, '0.05', 0.05),
    ('HIBANA_ROUTE_CANDIDATES', 'route_candidates', 20, '21', 21),
    ('HIBANA_ROUTE_PARSEVAL', 'route_parseval', False, '1', True),
    ('HIBANA_TARGET', 'target', None, 'flashnext', 'flashnext'),
    ('HIBANA_TG_CODE_LONG_K', 'tg_code_long_k', 6, '7', 7),
    ('HIBANA_TG_CODE_LONG_N', 'tg_code_long_n', 64, '65', 65),
    ('HIBANA_TG_CODE_LONG_WIN', 'tg_code_long_win', 2048, '2049', 2049),
    ('HIBANA_TG_CODE_NOVELTY_MAX', 'tg_code_novelty_max', 0.25, '0.3', 0.3),
    ('HIBANA_TG_CODE_PERIODIC_P1_REPS', 'tg_code_periodic_p1_reps', 64, '65', 65),
    ('HIBANA_TG_CODE_PERIODIC_REPS', 'tg_code_periodic_reps', 12, '13', 13),
    ('HIBANA_TG_LONG_N', 'tg_long_n', 24, '25', 25),
    ('HIBANA_TG_LONG_N', 'tg_long_vis_n', 64, '65', 65),
    ('HIBANA_TG_LONG_THINK_HARD_K', 'tg_long_think_hard_k', 6, '7', 7),
    ('HIBANA_TG_LONG_THINK_K', 'tg_long_think_k', 4, '5', 5),
    ('HIBANA_TG_LONG_THINK_NOV_MAX', 'tg_long_think_nov_max', 0.58, '0.63', 0.63),
    ('HIBANA_TG_LONG_VIS_HARD_K', 'tg_long_vis_hard_k', 12, '13', 13),
    ('HIBANA_TG_LONG_VIS_K', 'tg_long_vis_k', 8, '9', 9),
    ('HIBANA_TG_LONG_VIS_N', 'tg_long_vis_n', 64, '65', 65),
    ('HIBANA_TG_LONG_VIS_NOV_MAX', 'tg_long_vis_nov_max', 0.3, '0.35', 0.35),
    ('HIBANA_TG_LONG_WIN', 'tg_long_win', 4096, '4097', 4097),
    ('HIBANA_TG_NOVELTY_MAX', 'tg_novelty_max', 0.45, '0.5', 0.5),
    ('HIBANA_TG_SHORT_HARD_K', 'tg_short_hard_k', 12, '13', 13),
    ('HIBANA_TG_SHORT_HARD_NOV_MAX', 'tg_short_hard_nov_max', 0.65, '0.7', 0.7),
    ('HIBANA_TG_SHORT_N', 'tg_short_n', 10, '11', 11),
    ('HIBANA_TG_SHORT_THINK_K', 'tg_short_think_k', 8, '9', 9),
    ('HIBANA_TG_SHORT_VIS_K', 'tg_short_vis_k', 7, '8', 8),
    ('HIBANA_TG_SHORT_VIS_WIN', 'tg_short_vis_win', 256, '257', 257),
    ('HIBANA_TG_SHORT_WIN', 'tg_short_vis_win', 256, '257', 257),
    ('HIBANA_TG_SHORT_WIN', 'tg_short_win', 512, '513', 513),
    ('HIBANA_THINK_BUDGET_FRAC', 'think_budget_frac', 0.75, '0.8', 0.8),
    ('HIBANA_THINK_BUDGET_GRACE', 'think_budget_grace', 48, '49', 49),
    ('HIBANA_THINK_CLOSE_ID', 'think_close_id', 248069, '248070', 248070),
    ('HIBANA_THINK_EOS_ID', 'think_eos_id', 248046, '248047', 248047),
    ('HIBANA_THINK_GUARD', 'think_guard', False, '1', True),
    ('HIBANA_THINK_GUARD_LOG', 'think_guard_log', True, '0', False),
    ('HIBANA_THINK_MAX_TOKENS', 'think_max_tokens', 24576, '24577', 24577),
    ('HIBANA_THINK_OPEN_ID', 'think_open_id', 248068, '248069', 248069),
    ('HIBANA_THINK_SOFT_BIAS', 'think_soft_bias', 0.0, '0.05', 0.05),
    ('HIBANA_THINK_SOFT_END', 'think_soft_end', 8192, '8193', 8193),
    ('HIBANA_THINK_SOFT_END_FRAC', 'think_soft_end_frac', 0.5, '0.55', 0.55),
    ('HIBANA_THINK_SOFT_FIRM_BIAS', 'think_soft_firm_bias', 16.0, '16.05', 16.05),
    ('HIBANA_THINK_SOFT_FIRM_END', 'think_soft_firm_end', 12288, '12289', 12289),
    ('HIBANA_THINK_SOFT_FIRM_FRAC', 'think_soft_firm_frac', 0.68, '0.73', 0.73),
    ('HIBANA_THINK_SOFT_START', 'think_soft_start', 3584, '3585', 3585),
    ('HIBANA_THINK_SOFT_START_FRAC', 'think_soft_start_frac', 0.25, '0.3', 0.3),
    ('HIBANA_TOOL_CLOSE_ID', 'tool_close_id', 248059, '248060', 248060),
    ('HIBANA_TOOL_OPEN_ID', 'tool_open_id', 248058, '248059', 248059),
    ('HIBANA_VISION_MAX_PIXELS', 'vision_max_pixels', 4194304, '4194305', 4194305),
    ('HIBANA_W3_SKIP_REGEX', 'w3_skip_regex', '', ' rc-override ', 'rc-override'),
    ('HIBANA_WARMUP_PREFILL_TOKENS', 'warmup_prefill_tokens', 4096, '4097', 4097),
)
_RC_LAUNCH_ONLY = ('HIBANA_CLAUDE_CONFIG', 'HIBANA_CLAUDE_MODEL', 'HIBANA_LXCFS_WRAPPED', 'HIBANA_TP_PREFIX', 'HIBANA_URL')


def _scan_rc_environment():
    """Extract and evaluate the RC's read expressions without importing RC modules."""
    import ast
    import subprocess
    from types import SimpleNamespace

    from hibana.engine.sampler import SamplingParams

    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True)

    class RecordingEnv(dict):
        def __init__(self):
            super().__init__()
            self.reads = set()

        def __getitem__(self, name):
            self.reads.add(name)
            return super().__getitem__(name)

        def get(self, name, default=None):
            self.reads.add(name)
            return super().get(name, default)

    def evaluate(node, names):
        scope = {"Path": Path, "SamplingParams": SamplingParams, **names}
        if isinstance(node, ast.FunctionDef):
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
            return scope[node.name]()
        return eval(compile(ast.Expression(node), path, "eval"), scope)

    def comparable(value):
        if isinstance(value, frozenset):
            return tuple(sorted(value))
        if isinstance(value, Path):
            return str(value)
        return value

    cases, launch_only = [], set()
    for entry in git("grep", "-l", "-E", "environ|getenv", _RC, "--", ":(glob)hibana/**/*.py").splitlines():
        path = entry.split(":", 1)[1]
        tree = ast.parse(git("show", entry), filename=path)
        os_names = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names if alias.name == "os"}
        read_operations = {f"{alias}.{suffix}" for alias in os_names
                           for suffix in ("environ", "environ.get", "getenv")}
        getenv_names = {alias.asname or alias.name for node in ast.walk(tree)
                        if isinstance(node, ast.ImportFrom) and node.module == "os"
                        for alias in node.names if alias.name == "getenv"}
        read_operations.update(getenv_names)
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        constants = {node.targets[0].id: node.value for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        expressions = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args:
                operation, key = node.func, node.args[0]
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                operation, key = node.value, node.slice
            else:
                continue
            if ast.unparse(operation) not in read_operations:
                continue
            if isinstance(key, ast.Constant) and not str(key.value).startswith("HIBANA_"):
                continue
            if path.startswith("hibana/launch/"):
                if not isinstance(key, ast.Constant):
                    pytest.fail(f"Dynamic launcher read needs classification in {path}:{node.lineno}")
                if key.value != "HIBANA_TARGET":
                    launch_only.add(key.value)
                    continue
                expression = node  # the launch check also consults its config file
            else:
                expression = node
                while expression in parents:
                    parent = parents[expression]
                    if isinstance(parent, (ast.Assign, ast.Return, ast.keyword, ast.If)):
                        break
                    if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
                        break  # the remaining operands are runtime conditions like x.is_cuda
                    expression = parent
                if not isinstance(key, ast.Constant):
                    # Interpret the RC function that constructs and reads the sampling names.
                    expression = parents[node]
                    while not isinstance(expression, ast.FunctionDef):
                        expression = parents[expression]
            expressions.setdefault(expression, []).append(node)

        for expression, reads in expressions.items():
            env = RecordingEnv()
            names = {alias: SimpleNamespace(environ=env, getenv=env.get) for alias in os_names}
            names.update(dict.fromkeys(getenv_names, env.get))
            for node in ast.walk(expression):
                if isinstance(node, ast.Name) and node.id in constants:
                    names[node.id] = evaluate(constants[node.id], names)
            default = evaluate(expression, names)
            ordered_names = sorted(reads, key=lambda node: (node.lineno, node.col_offset))
            if isinstance(expression, ast.FunctionDef):
                fields = {name: name.removeprefix("HIBANA_").lower() for name in env.reads}
            else:
                first = ordered_names[0]
                primary = (first.args[0] if isinstance(first, ast.Call) else first.slice).value
                field = "results_dir" if primary == "HIBANA_RESULTS" else primary.removeprefix("HIBANA_").lower()
                fields = dict.fromkeys(env.reads, field)
            for name, field in fields.items():
                previous = default.get(field.removeprefix("default_")) if isinstance(default, dict) else default
                if name == "HIBANA_TARGET":
                    override = "flashnext"
                elif previous is None:
                    override = "0.4"
                elif isinstance(previous, bool):
                    override = "0" if previous else "1"
                elif isinstance(previous, int):
                    override = str(previous + 1)
                elif isinstance(previous, float):
                    override = str(round(previous + 0.05, 6))
                elif isinstance(previous, frozenset):
                    override = ",".join(map(str, sorted(previous)[1:] + [99999, 99999]))
                else:
                    override = "/tmp/hibana-rc-override" if isinstance(previous, Path) else " rc-override "
                env[name] = override
                updated = evaluate(expression, names)
                del env[name]
                if isinstance(updated, dict):
                    updated = updated[field.removeprefix("default_")]
                assert comparable(updated) != comparable(previous), (path, name, field)
                cases.append((name, field, comparable(previous), override, comparable(updated)))
    return tuple(sorted(cases)), tuple(sorted(launch_only))


@pytest.mark.parametrize("name,field,default,override,expected", _RC_ENV_CASES,
                         ids=[f"{name}->{field}" for name, field, *_ in _RC_ENV_CASES])
def test_direct_rc_environment_reads_match_engine_config(name, field, default, override, expected):
    unset = EngineConfig.from_env({})
    assert field in unset.__dataclass_fields__, f"{name} is missing from EngineConfig"
    actual_default = getattr(unset, field)
    actual_override = getattr(EngineConfig.from_env({name: override}), field)
    # The RC used these IDs as a set. EngineConfig stores a tuple for serialization.
    if field == "code_fence_ids":
        actual_default = tuple(sorted(actual_default))
        actual_override = tuple(sorted(actual_override))
    assert actual_default == default
    assert actual_override == expected


if __name__ == "__main__":
    cases, launch_only = _scan_rc_environment()
    print("_RC_ENV_CASES = (")
    for case in cases:
        print(f"    {case!r},")
    print(")")
    print(f"_RC_LAUNCH_ONLY = {launch_only!r}")


def test_ssd_settings_parse_and_a_bad_block_size_fails_at_startup():
    cfg = EngineConfig.from_env({"HIBANA_SSD": "1", "HIBANA_SSD_BLOCK_TOKENS": "1024", "HIBANA_SSD_TRACE": "1"})
    assert cfg.ssd and cfg.ssd_block_tokens == 1024 and cfg.ssd_trace
    assert EngineConfig.from_env({"HIBANA_SSD_BLOCK_TOKENS": ""}).ssd_block_tokens == 256
    with pytest.raises(ValueError):
        EngineConfig.from_env({"HIBANA_SSD_BLOCK_TOKENS": "300"})
    cfg = EngineConfig.from_env({"HIBANA_SSD_WRITERS": "1", "HIBANA_SSD_STAGING_MIB": "2048", "HIBANA_SSD_CHUNK_MIB": "64"})
    assert cfg.ssd_writers == 1 and cfg.ssd_buffers == {"staging_bytes": 2048 << 20, "chunk_bytes": 64 << 20}
    with pytest.raises(ValueError):
        EngineConfig.from_env({"HIBANA_SSD_WRITERS": "0"})


def test_the_ssd_tier_stores_in_the_users_data_directory_unless_moved():
    default = str(Path.home() / ".local" / "share" / "hibana" / "ssd")  # the launcher passes $HIBANA_RESULTS/ssd/<target>
    assert EngineConfig.from_env({}).ssd_dir == EngineConfig().ssd_dir == default
    cfg = EngineConfig.from_env({"HIBANA_SSD_DIR": "/nvme/ssd", "HIBANA_SSD_GIB": "50"})
    assert cfg.ssd_dir == "/nvme/ssd" and cfg.ssd_gib == 50.0
