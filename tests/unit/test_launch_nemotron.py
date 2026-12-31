"""`hibana serve nemotron`'s settings (hibana/launch/settings.py): the target's port and drafter, its profiles, the
pinned snapshot the preflight checks."""
import pytest

from hibana.launch import preflight
from hibana.launch import settings as launch
from hibana.model.nemotron import config as nemotron


@pytest.fixture
def env(tmp_path):
    return {"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}


def resolve(env, profile=None, **kw):
    return launch.resolve("nemotron", profile, env=env, **kw)


@pytest.mark.parametrize("name", ["nemotron", "nemotron-super", "Nemotron"])
def test_names_port_service_and_drafter(env, name):
    s = launch.resolve(name, env=env)
    assert (s.target, s.port, s.service, s.proposer, s.get("HIBANA_VERIFY_STATE")) == (
        "nemotron", 30005, "hibana-nemotron", "mtp", "reconstruct")
    assert s.model_cache == s.hf_cache and s.ssd == s.results / "ssd" / "nemotron"
    assert s.get("HIBANA_DRAFT_PRECISION") == "bf16" and not s.parallel_draft


def test_exact_is_the_target_alone(env):
    s = resolve(env, "exact")
    assert (s.spec, s.get("HIBANA_ACCEPT_DEFAULT"), s.get("HIBANA_ACCEPT_SOFT"), s.get("HIBANA_DEVICE_ACCEPT"),
            s.get("HIBANA_MOE_KEEP"), s.get("HIBANA_SPEC_DEPTHS"), s.get("HIBANA_MAX_BATCH")) == (3, "off", "0", "0", "", "", "4")
    args = s.engine_args()
    assert args[args.index("--spec") + 1] == "3" and args[args.index("--accept-default") + 1] == "off"


def test_exact_serves_the_checkpoint_alone(env):
    s = resolve(env, "exact")
    assert s.get("HIBANA_W3_DECODE") == "0" and preflight.ensure_w3(s, fetch=False) is None and not s.warnings


@pytest.mark.parametrize("profile", ["fast", "throughput"])
def test_the_3bit_profiles_need_the_calibrated_copies(env, tmp_path, profile):
    s = resolve(env, profile)
    assert s.get("HIBANA_W3_DECODE") == "1"
    with pytest.raises(preflight.PreflightError, match="calibrated 3-bit copies"):
        preflight.ensure_w3(s, fetch=False)  # no checkpoint: no fallback
    current = s.w3_root / "nemotron-current"
    current.mkdir(parents=True)
    (current / "manifest.json").write_text("{}")
    s = resolve(env, profile)
    assert preflight.ensure_w3(s, fetch=False) == current.resolve() and not s.warnings
    assert s.engine_env(current)["HIBANA_W3_DECODE"] == "1"


def test_fast_and_throughput_share_experts_and_halve_the_state(env):
    fast = resolve(env, "fast")
    assert (fast.get("HIBANA_MOE_KEEP"), fast.get("HIBANA_MOE_BUDGET"), fast.get("HIBANA_SSM_STATE")) == ("12", "48:128", "fp16_sr")
    tput, exact = resolve(env, "throughput"), resolve(env, "exact")
    assert (tput.get("HIBANA_MOE_KEEP"), tput.get("HIBANA_MOE_BUDGET"), tput.get("HIBANA_SSM_STATE")) == ("12", "48:128", "fp16_sr")
    assert exact.get("HIBANA_MOE_KEEP", "0") == "0" and not exact.get("HIBANA_MOE_BUDGET")
    assert exact.get("HIBANA_SSM_STATE", "fp32") == "fp32"


def test_fast_and_throughput(env):
    fast, tput = resolve(env, "fast"), resolve(env, "throughput")
    for s in (fast, tput):
        assert s.get("HIBANA_ACCEPT_DEFAULT") == "3:2.0" and s.get("HIBANA_ACCEPT_SOFT") == "0.5"  # sampled: s = 0.5
        assert s.get("HIBANA_MTP_SAMPLE") == "1"  # from sampled MTP drafts
        args = s.engine_args()
        assert args[args.index("--accept-soft") + 1] == "0.5"
        assert s.spec == 8 and s.get("HIBANA_SPEC_STEP_COST") == "0.065"  # adaptive depth for one request
    assert fast.get("HIBANA_MAX_BATCH") == "4" and tput.get("HIBANA_MAX_BATCH") == "16"
    assert fast.get("HIBANA_SPEC_DEPTHS") == "2:6,4:5" and tput.get("HIBANA_SPEC_DEPTHS") == "2:6,4:5,8:5,16:3"


def test_an_explicit_setting_wins(env):
    s = resolve({**env, "HIBANA_SPEC": "4", "HIBANA_ACCEPT_DEFAULT": "2:1.0"}, "fast")
    assert s.spec == 4 and s.get("HIBANA_ACCEPT_DEFAULT") == "2:1.0"


def test_the_mamba_state_takes_every_format(env):
    """FP16 (Mamba-2's) and the 8- and 4-bit windows; the GDN targets refuse FP16."""
    for state in ("fp32", "fp16_sr", "int8", "int4"):
        assert resolve(env, "exact", overrides={"HIBANA_SSM_STATE": state}).get("HIBANA_SSM_STATE") == state
    with pytest.raises(ValueError, match="HIBANA_SSM_STATE must be"):
        launch.resolve("27b", "exact", env=env, overrides={"HIBANA_SSM_STATE": "fp16_sr"})


def test_tensor_parallel_serves_the_3bit_experts_only(env):
    for profile in ("fast", "throughput"):  # the experts split by expert range, which only the 3-bit copies do
        assert resolve(env, profile, tp=4).get("HIBANA_W3_DECODE") == "1"
    with pytest.raises(ValueError, match="one Spark"):
        resolve(env, "exact", tp=2)


def test_preflight_checks_the_pinned_snapshot(env, tmp_path):
    s = resolve(env)
    assert preflight.pinned_snapshots(s) == [(s.hf_cache, nemotron.MODEL_ID, nemotron.MODEL_REVISION)]
    assert preflight.ensure_snapshots(s, fetch=False) == [f"{nemotron.MODEL_ID}@{nemotron.MODEL_REVISION[:7]}"]
    assert launch.model_config("nemotron") is nemotron


@pytest.mark.parametrize("kv", ["nvfp4", "sim-fp4", "sim-k8v4", "sim-bf16"])
def test_fp8_kv_only(env, kv):
    """The attention's fused K/V writer serves the FP8 pool: the NVFP4 cache and the accuracy screens are refused."""
    with pytest.raises(ValueError, match="FP8 KV cache only"):
        resolve({**env, "HIBANA_KV_FORMAT": kv}, "fast")
    assert resolve(env, "fast").get("HIBANA_KV_FORMAT", "fp8") == "fp8"
