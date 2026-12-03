"""EngineConfig: every engine setting in one frozen value.

The launcher and the CLI pass settings as `HIBANA_*` environment variables;
`EngineConfig.from_env()` reads them once. The field defaults are the library's
baseline (no lossy option, no SSD tier) that tests and benchmarks build on; a
served engine's defaults are the target's and the profile's
(`hibana/launch/settings.py`), which `hibana engine` resolves beneath the
environment as `hibana serve` does. `hibana serve` and the benchmark loader install the result
before building the model; modules read `current()` where they construct
things (a model, a linear, a proposer, a graph set), never at import, and the
few per-call checks read one attribute of the installed value. Tests and
benchmarks build their own with `EngineConfig(...)` or `current().replace(...)`
and `install()` it (or use `using()`).
"""

from __future__ import annotations

import dataclasses
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from hibana.hardware.gb10 import HOST_FLOOR_KIB
from hibana.launch.guard import floor_kib


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    value = env.get(name)
    return default if value is None else value == "1"


def _int(env: Mapping[str, str], name: str, default: int | None) -> int | None:
    value = env.get(name)
    return default if value in (None, "") else int(value)


def _budget(env: Mapping[str, str]) -> tuple[int, int]:
    """HIBANA_MOE_BUDGET as (per request, cap): "64" -> (0, 64), "12:64" -> (12, 64), unset -> (0, 0)."""
    value = env.get("HIBANA_MOE_BUDGET") or "0"
    per, sep, cap = value.partition(":")
    if not sep:
        per, cap = "0", per
    if not per.strip().isdigit() or not cap.strip().isdigit():
        raise ValueError(f"HIBANA_MOE_BUDGET must be B or P:B (experts), got {value!r}")
    return int(per), int(cap)


SSD_DIR = str(Path.home() / ".local" / "share" / "hibana" / "ssd")  # the engine's default; the launcher passes $HIBANA_RESULTS/ssd/<target>


def _ssd_block(tokens: int) -> int:
    if tokens < 1 or 2048 % tokens:
        raise ValueError(f"HIBANA_SSD_BLOCK_TOKENS must divide 2048, got {tokens}")
    return tokens


def _positive(env: Mapping[str, str], name: str, default: int) -> int:
    n = _int(env, name, default)
    if n < 1:
        raise ValueError(f"{name} must be at least 1, got {n}")
    return n


def _accept_soft(env: Mapping[str, str]) -> float:
    value = env.get("HIBANA_ACCEPT_SOFT") or "0"
    try:
        s = float(value)
    except ValueError:
        s = math.nan
    if not math.isfinite(s) or s < 0:
        raise ValueError(f"HIBANA_ACCEPT_SOFT must be a finite number >= 0 (0: exact), got {value!r}")
    return s


def _str(env: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    value = env.get(name)
    return default if value in (None, "") else value


def _sampling_default(env: Mapping[str, str], field: str) -> float | None:
    name = f"HIBANA_DEFAULT_{field.upper()}"
    raw = env.get(name)
    if raw in (None, ""):
        return None
    from hibana.engine.sampler import SamplingParams

    try:
        value = float(raw)
        SamplingParams(**{field: value}).validate()
    except ValueError:
        raise ValueError(f"Invalid {name}") from None
    return value


FALLBACK_GATES = (
    "mlp_fusion", "mamba2", "flashnext_fused", "qsa/compression", "qsa/query_prep",
    "qsa/topk_pages", "qsa/score_exact", "qsa/selection", "flashnext/indexer",
)


def _fallback_gates(value: str) -> tuple[str, ...]:
    if not value.strip():
        return ()
    names = tuple(name.strip() for name in value.split(","))
    if names == ("all",):
        return FALLBACK_GATES
    unknown = set(names).difference(FALLBACK_GATES)
    if unknown:
        raise ValueError(f"HIBANA_FORCE_FALLBACK: unknown gates {sorted(unknown)!r}; use a comma-separated list or all")
    return tuple(gate for gate in FALLBACK_GATES if gate in names)


@dataclass(frozen=True)
class EngineConfig:
    # --- target and files
    profile: str = "fast"                     # HIBANA_PROFILE: exact / fast / throughput (resolved by the launcher, reported here)
    target: str | None = None                 # HIBANA_TARGET: qwen38 (default) or flashnext
    hf_cache: str | None = None               # HIBANA_HF_CACHE, else HF_HOME: the 27B's model cache
    flashnext_cache: str | None = None        # HIBANA_FLASHNEXT_CACHE: Flash-Next's model cache
    max_context: int | None = None            # HIBANA_MAX_CONTEXT (0/unset: the target's)
    max_batch: int = 4                        # HIBANA_MAX_BATCH: most requests decoded together, 1-128 (the throughput profile: 16)
    cuda_arch: str = "12.1a"                  # HIBANA_CUDA_ARCH for the JIT-built CUDA kernels
    tp_allreduce: str = "rdma"                # HIBANA_TP_ALLREDUCE: rdma (the one-shot for decode-sized all-reduces between two ranks) or nccl (every one on NCCL, as vLLM)
    rtx_tuning_file: str | None = None         # HIBANA_RTX_TUNING_FILE: RTX-only launch geometry JSON
    # --- weights and numerics
    w3_decode: bool = False                   # HIBANA_W3_DECODE: 3-bit decode copies for calls of <= 128 rows (the 27B's layers and FP8 draft; Flash-Next's trunk <= 64)
    w3_checkpoint: str | None = None          # HIBANA_W3_CHECKPOINT: the target's calibrated copies (required on Flash-Next; the 27B rounds to nearest without)
    w3_warning: str | None = None             # HIBANA_W3_WARNING: why the launcher serves without the profile's calibrated copies
    stable_numerics: bool = False             # HIBANA_STABLE_NUMERICS: M-invariant prefill kernels
    gdn_prefill: str = "auto"                 # HIBANA_GDN_PREFILL: auto (CuTe on SM12x), cute, triton
    ssm_state: str = "fp32"                   # HIBANA_SSM_STATE: fp32 | int8, int4 (per-window, lossy) | fp16_sr (Mamba-2); cache/ssm_format.py
    ssm_window: int = 16                      # HIBANA_SSM_WINDOW: committed tokens per requantization (8, 16, 32)
    ssm_compensators: int | None = None       # HIBANA_SSM_COMPENSATORS: FP16 rank-one outlier terms kept beside the quantized state (0-16; unset: 4, or 8 for int4)
    flashnext_trunk: str = "fp8"              # HIBANA_FLASHNEXT_TRUNK: bf16 | fp8
    trunk_keep_bf16: str | None = None        # HIBANA_TRUNK_KEEP_BF16: regex of Flash-Next projections kept BF16
    flashnext_experts: str = "w3"             # HIBANA_FLASHNEXT_EXPERTS: w3 (the W3 checkpoint's 3-bit routed experts when it carries them) | nvfp4
    bolt_experts: str = "b12x"                # HIBANA_BOLT_EXPERTS: b12x fused MoE (BF16 activations) | fp8 grouped native IQ2 | bf16 Triton weight-only
    vision: bool = False                      # HIBANA_VISION: load the checkpoint's vision encoder for image input (Nemotron Super and Bolt; about 1.7 GiB)
    vision_spec: bool = True                  # HIBANA_VISION_SPEC: image conversations may speculate (MTP + verify; 0: non-speculative decode)
    vision_graphs: bool = True                # HIBANA_VISION_GRAPHS: image rows run the captured graphs with M-RoPE rotary inputs (0: eager image rows)
    # --- speculation
    spec: str | None = None                   # HIBANA_SPEC as given ("auto"/unset: the proposer's default depth)
    spec_depths: str | None = None            # HIBANA_SPEC_DEPTHS: verify depth per batch bucket, "8:1,16:0" (0: plain decode; unset: HIBANA_SPEC everywhere)
    spec_step_cost: float = 0.0               # HIBANA_SPEC_STEP_COST: a drafted token's cost against a depth-1 round, for adaptive depth (engine/depth.py; 0: fixed)
    spec_policy: str = "fixed"                # HIBANA_SPEC_POLICY: fixed | budget (engine/depth.RowBudget: verified drafts from scores and measured costs)
    draft_dir: str | None = None              # HIBANA_DRAFT
    host_floor_gib: float = HOST_FLOOR_KIB / 2**20  # HIBANA_HOST_FLOOR_GIB: host MemAvailable left for the OS and other programs; also the pool floor on GB10
    draft_vocab: int = 0                      # HIBANA_DRAFT_VOCAB: reduced MTP draft vocabulary rows (0: full)
    draft_head: str = "fp8"                   # HIBANA_DRAFT_HEAD: fp8 (the target's head), w3 or w2
    draft_head_rescore: int = 8               # HIBANA_DRAFT_HEAD_RESCORE (default 8, 16 for w2)
    device_accept: bool = False               # HIBANA_DEVICE_ACCEPT
    mtp_sample: bool = False                  # HIBANA_MTP_SAMPLE: sampled requests draft from the MTP head's law on its rescored candidates instead of its argmax, verified against that law
    accept_default: str = "off"               # HIBANA_ACCEPT_DEFAULT: K:M for greedy requests that set neither field (off: exact)
    accept_soft: float = 0.0                  # HIBANA_ACCEPT_SOFT: accept_soft s for sampled requests that do not set it (0: exact)
    accept_soft_gate: str = "off"             # HIBANA_ACCEPT_SOFT_GATE: K:M gate on accept_soft for sampled requests that set neither field (off: every draft)
    qsa_sparse_graphs: bool = True            # HIBANA_QSA_SPARSE_GRAPHS=0: rows past the indexer budget run eagerly
    mtp_qsa_guide: bool = False               # HIBANA_MTP_QSA_GUIDE: guide long-context MTP draft attention with verify-time QSA page selection
    qsa_guide_layer: int = 43                 # HIBANA_QSA_GUIDE_LAYER: the full-attention layer whose verify selection guides the draft
    mtp_qsa_guide_local: int = 14336          # HIBANA_MTP_QSA_GUIDE_LOCAL: recent draft KV pages always kept with the guide
    mtp_qsa_guide_width: int = 2048           # HIBANA_MTP_QSA_GUIDE_WIDTH: selected distant pages copied per request
    mtp_qsa_guide_min_context: int = 65536    # HIBANA_MTP_QSA_GUIDE_MIN_CONTEXT: minimum context before guided drafting activates
    qsa_prefill_backend: str = "original"    # HIBANA_QSA_PREFILL_BACKEND: original, auto, optimized (SM120 TP1 or SM121 TP1/TP2, <=32K)
    ple_resident: str = "auto"                 # HIBANA_PLE_RESIDENT: Flash-Next's PLE table in device memory, each tensor-parallel rank its share of the heads; auto: on two Sparks, 0: off
    smooth_streaming: bool = False             # HIBANA_SMOOTH_STREAMING: yield sooner to an active decode
    # --- the SSD tier (cache/ssd.py) under the GPU prefix cache
    ssd: bool = False                         # HIBANA_SSD
    ssd_gib: float = 200.0                    # HIBANA_SSD_GIB: its capacity
    ssd_dir: str = SSD_DIR                    # HIBANA_SSD_DIR: where it stores
    # the SSD tier's tuning
    ssd_block_tokens: int = 256               # HIBANA_SSD_BLOCK_TOKENS: tokens per SSD KV block (divides the 2048-token prefill chunk)
    ssd_trace: bool = False                   # HIBANA_SSD_TRACE: one line per restore in <ssd dir>/v2/restores.jsonl
    ssd_writers: int = 4                      # HIBANA_SSD_WRITERS: the store's writer threads (at least 1)
    ssd_staging_mib: int = 512                # HIBANA_SSD_STAGING_MIB: backup copies in flight to the writers
    ssd_chunk_mib: int = 256                  # HIBANA_SSD_CHUNK_MIB: each half of the restore staging buffer
    verify_attention: str = "auto"            # HIBANA_VERIFY_ATTENTION: auto (kernels/csrc/verify_attn.cu where the 27B's NVFP4 cache qualifies) | fa2 (FlashInfer)
    kv_format: str = "fp8"                    # HIBANA_KV_FORMAT: fp8 | nvfp4 (4.5 bits a value) | sim-fp4, sim-k8v4, sim-bf16 (accuracy screens; kernels/kv_fp4.py)
    kv_pool_tokens: int | None = None         # HIBANA_KV_POOL_TOKENS: a fixed KV pool size, e.g. to compare the SSD tier on and off; unset: planned
    # --- traces
    traces: str | None = None                 # HIBANA_TRACES
    traces_max_mib: int = 32768               # HIBANA_TRACES_MAX_MIB
    trace_confidence: bool = False            # HIBANA_TRACE_CONFIDENCE: the MTP draft's confidence per drafted position in trace rounds (read when the proposer is built)
    # --- diagnostics and benchmark loader
    force_fallback: tuple[str, ...] = ()     # HIBANA_FORCE_FALLBACK: kernel gates to hold on their generic paths
    debug_sync: bool = False                  # HIBANA_DEBUG_SYNC
    bench_verify_state: str = "snapshots"     # HIBANA_BENCH_VERIFY_STATE
    moe_keep: int = 0                         # HIBANA_MOE_KEEP=k: top experts a token is guaranteed in decode and verify (0, or k >= the top-k: all)
    moe_budget: int = 0                       # HIBANA_MOE_BUDGET=[P:]B: distinct experts a decode or verify forward reads, min(B, P x requests); 0: off (moe.py route_budget)
    moe_budget_per_request: int = 0           # the P of HIBANA_MOE_BUDGET=P:B

    # --- Recipe model, warmup and logging settings
    vision_max_pixels: int = 2048 * 2048  # HIBANA_VISION_MAX_PIXELS
    warmup_prefill_tokens: int = 4096  # HIBANA_WARMUP_PREFILL_TOKENS
    log_requests: bool = True  # HIBANA_LOG_REQUESTS
    log_ignore: str = ""  # HIBANA_LOG_IGNORE
    default_temperature: float | None = None  # HIBANA_DEFAULT_TEMPERATURE: override HTTP sampling default
    default_top_p: float | None = None  # HIBANA_DEFAULT_TOP_P: override HTTP nucleus sampling default
    qsa_qkv_overlap: bool = True  # HIBANA_QSA_QKV_OVERLAP
    gdn_conv_overlap: bool = True  # HIBANA_GDN_CONV_OVERLAP
    moe_overlap: bool = True  # HIBANA_MOE_OVERLAP
    moe_pair_bf16_rows: int = 256  # HIBANA_MOE_PAIR_BF16_ROWS: Flash-Next pair rounding and shared-overlap cutoff
    hyper_mix_cuda: int = 0  # HIBANA_HYPER_MIX_CUDA
    w3_skip_regex: str = ""  # HIBANA_W3_SKIP_REGEX
    mtp_weights: str = ""  # HIBANA_MTP_WEIGHTS
    mtp_w3_experts: bool = False  # HIBANA_MTP_W3_EXPERTS
    mtp_w3_experts_path: str = ""  # HIBANA_MTP_W3_EXPERTS_PATH
    results_dir: str = "/data"  # HIBANA_RESULTS
    route_candidates: int = 20  # HIBANA_ROUTE_CANDIDATES
    route_parseval: bool = False  # HIBANA_ROUTE_PARSEVAL
    route_beta: float = 0.0  # HIBANA_ROUTE_BETA
    # --- Reasoning budget, token IDs and repetition thresholds
    think_guard: bool = False  # HIBANA_THINK_GUARD
    report_repetition_stop: bool = False  # HIBANA_REPORT_REPETITION_STOP: distinguish visible guard stops
    think_open_id: int = 248068  # HIBANA_THINK_OPEN_ID
    think_close_id: int = 248069  # HIBANA_THINK_CLOSE_ID
    think_eos_id: int = 248046  # HIBANA_THINK_EOS_ID
    tool_open_id: int = 248058  # HIBANA_TOOL_OPEN_ID
    tool_close_id: int = 248059  # HIBANA_TOOL_CLOSE_ID
    code_fence_ids: tuple[int, ...] = (71093, 52451)  # HIBANA_CODE_FENCE_IDS
    think_budget_frac: float = 0.75  # HIBANA_THINK_BUDGET_FRAC
    think_max_tokens: int = 24576  # HIBANA_THINK_MAX_TOKENS
    think_budget_grace: int = 48  # HIBANA_THINK_BUDGET_GRACE
    think_guard_log: bool = True  # HIBANA_THINK_GUARD_LOG
    think_soft_bias: float = 0.0  # HIBANA_THINK_SOFT_BIAS
    think_soft_firm_bias: float = 16.0  # HIBANA_THINK_SOFT_FIRM_BIAS
    think_soft_start: int = 3584  # HIBANA_THINK_SOFT_START
    think_soft_end: int = 8192  # HIBANA_THINK_SOFT_END
    think_soft_firm_end: int = 12288  # HIBANA_THINK_SOFT_FIRM_END
    think_soft_start_frac: float = 0.25  # HIBANA_THINK_SOFT_START_FRAC
    think_soft_end_frac: float = 0.50  # HIBANA_THINK_SOFT_END_FRAC
    think_soft_firm_frac: float = 0.68  # HIBANA_THINK_SOFT_FIRM_FRAC
    tg_long_n: int = 24  # HIBANA_TG_LONG_N
    tg_long_win: int = 4096  # HIBANA_TG_LONG_WIN
    tg_long_think_min_tokens: int = 512  # HIBANA_TG_LONG_THINK_MIN_TOKENS: floor for the long low-novelty check
    tg_long_think_k: int = 4  # HIBANA_TG_LONG_THINK_K
    tg_long_think_hard_k: int = 6  # HIBANA_TG_LONG_THINK_HARD_K
    tg_long_think_nov_max: float = 0.58  # HIBANA_TG_LONG_THINK_NOV_MAX
    tg_long_vis_n: int = 64  # HIBANA_TG_LONG_VIS_N
    tg_long_vis_k: int = 8  # HIBANA_TG_LONG_VIS_K
    tg_long_vis_hard_k: int = 12  # HIBANA_TG_LONG_VIS_HARD_K
    tg_long_vis_nov_max: float = 0.30  # HIBANA_TG_LONG_VIS_NOV_MAX
    tg_short_n: int = 10  # HIBANA_TG_SHORT_N
    tg_short_win: int = 512  # HIBANA_TG_SHORT_WIN
    tg_short_vis_win: int = 256  # HIBANA_TG_SHORT_VIS_WIN
    tg_short_think_k: int = 8  # HIBANA_TG_SHORT_THINK_K
    tg_short_vis_k: int = 7  # HIBANA_TG_SHORT_VIS_K
    tg_novelty_max: float = 0.45  # HIBANA_TG_NOVELTY_MAX
    tg_short_hard_k: int = 12  # HIBANA_TG_SHORT_HARD_K
    tg_short_hard_nov_max: float = 0.65  # HIBANA_TG_SHORT_HARD_NOV_MAX
    tg_code_long_n: int = 64  # HIBANA_TG_CODE_LONG_N
    tg_code_long_win: int = 2048  # HIBANA_TG_CODE_LONG_WIN
    tg_code_long_k: int = 6  # HIBANA_TG_CODE_LONG_K
    tg_code_novelty_max: float = 0.25  # HIBANA_TG_CODE_NOVELTY_MAX
    tg_code_periodic_reps: int = 12  # HIBANA_TG_CODE_PERIODIC_REPS
    tg_code_periodic_p1_reps: int = 64  # HIBANA_TG_CODE_PERIODIC_P1_REPS

    def __post_init__(self) -> None:
        if self.moe_pair_bf16_rows < 1:
            raise ValueError("HIBANA_MOE_PAIR_BF16_ROWS must be at least 1")
        if self.bolt_experts not in ("bf16", "fp8", "b12x"):
            raise ValueError(f"HIBANA_BOLT_EXPERTS must be bf16, fp8 or b12x; got {self.bolt_experts!r}")
        if self.qsa_prefill_backend not in ("original", "auto", "optimized"):
            raise ValueError("HIBANA_QSA_PREFILL_BACKEND must be original, auto, or optimized; "
                             f"got {self.qsa_prefill_backend!r}")
        if self.verify_attention not in ("auto", "fa2"):
            raise ValueError(f"HIBANA_VERIFY_ATTENTION must be auto or fa2; got {self.verify_attention!r}")
        if self.mtp_qsa_guide_width > 2048:
            raise ValueError("HIBANA_MTP_QSA_GUIDE_WIDTH must be at most 2048, "
                             f"the target sparse-attention selection width; got {self.mtp_qsa_guide_width}")
        for name, v in (("HIBANA_MOE_KEEP", self.moe_keep), ("HIBANA_MOE_BUDGET", self.moe_budget)):
            if v < 0:
                raise ValueError(f"{name}={v}: a count of experts, or 0 (off)")

    @property
    def ssd_buffers(self) -> dict[str, int]:
        """The SSD tier's pinned host staging sizes in bytes."""
        return {"staging_bytes": self.ssd_staging_mib << 20, "chunk_bytes": self.ssd_chunk_mib << 20}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EngineConfig:
        e = os.environ if env is None else env
        budget = _budget(e)  # (per request, cap)
        return cls(
            profile=_str(e, "HIBANA_PROFILE", "fast"),
            target=_str(e, "HIBANA_TARGET"),
            hf_cache=_str(e, "HIBANA_HF_CACHE") or _str(e, "HF_HOME"),
            flashnext_cache=_str(e, "HIBANA_FLASHNEXT_CACHE"),
            max_context=_int(e, "HIBANA_MAX_CONTEXT", 0) or None,
            max_batch=_int(e, "HIBANA_MAX_BATCH", 4),
            cuda_arch=_str(e, "HIBANA_CUDA_ARCH", "12.1a"),
            force_fallback=_fallback_gates(e.get("HIBANA_FORCE_FALLBACK", "")),
            tp_allreduce=_str(e, "HIBANA_TP_ALLREDUCE", "rdma"),
            rtx_tuning_file=_str(e, "HIBANA_RTX_TUNING_FILE"),
            w3_decode=_flag(e, "HIBANA_W3_DECODE"),
            w3_checkpoint=_str(e, "HIBANA_W3_CHECKPOINT"),
            w3_warning=_str(e, "HIBANA_W3_WARNING"),
            stable_numerics=_flag(e, "HIBANA_STABLE_NUMERICS"),
            gdn_prefill=_str(e, "HIBANA_GDN_PREFILL", "auto"),
            ssm_state=_str(e, "HIBANA_SSM_STATE", "fp32"),
            ssm_window=_int(e, "HIBANA_SSM_WINDOW", 16),
            ssm_compensators=_int(e, "HIBANA_SSM_COMPENSATORS", None),
            flashnext_trunk=_str(e, "HIBANA_FLASHNEXT_TRUNK", "fp8"),
            trunk_keep_bf16=_str(e, "HIBANA_TRUNK_KEEP_BF16"),
            flashnext_experts=_str(e, "HIBANA_FLASHNEXT_EXPERTS", "w3"),
            bolt_experts=_str(e, "HIBANA_BOLT_EXPERTS", "b12x"),
            vision=_flag(e, "HIBANA_VISION"),
            vision_spec=_flag(e, "HIBANA_VISION_SPEC", True),
            vision_graphs=_flag(e, "HIBANA_VISION_GRAPHS", True),
            spec=_str(e, "HIBANA_SPEC"),
            spec_depths=_str(e, "HIBANA_SPEC_DEPTHS"),
            spec_step_cost=float(_str(e, "HIBANA_SPEC_STEP_COST") or 0.0),
            spec_policy=_str(e, "HIBANA_SPEC_POLICY", "fixed"),
            draft_dir=_str(e, "HIBANA_DRAFT"),
            host_floor_gib=floor_kib(e) / 2**20,
            draft_vocab=_int(e, "HIBANA_DRAFT_VOCAB", 0),
            draft_head=_str(e, "HIBANA_DRAFT_HEAD", "fp8"),
            draft_head_rescore=_int(e, "HIBANA_DRAFT_HEAD_RESCORE", 16 if e.get("HIBANA_DRAFT_HEAD") == "w2" else 8),
            device_accept=_flag(e, "HIBANA_DEVICE_ACCEPT"),
            mtp_sample=_flag(e, "HIBANA_MTP_SAMPLE"),
            accept_default=e.get("HIBANA_ACCEPT_DEFAULT", "off"),
            accept_soft=_accept_soft(e),
            accept_soft_gate=e.get("HIBANA_ACCEPT_SOFT_GATE", "off"),
            qsa_sparse_graphs=e.get("HIBANA_QSA_SPARSE_GRAPHS", "1") != "0",
            mtp_qsa_guide=_flag(e, "HIBANA_MTP_QSA_GUIDE"),
            qsa_guide_layer=_int(e, "HIBANA_QSA_GUIDE_LAYER", 43),
            mtp_qsa_guide_local=_positive(e, "HIBANA_MTP_QSA_GUIDE_LOCAL", 14336),
            mtp_qsa_guide_width=_positive(e, "HIBANA_MTP_QSA_GUIDE_WIDTH", 2048),
            mtp_qsa_guide_min_context=_positive(e, "HIBANA_MTP_QSA_GUIDE_MIN_CONTEXT", 65536),
            qsa_prefill_backend=_str(e, "HIBANA_QSA_PREFILL_BACKEND", "original"),
            ple_resident=e.get("HIBANA_PLE_RESIDENT", "auto"),
            smooth_streaming=_flag(e, "HIBANA_SMOOTH_STREAMING"),
            ssd=_flag(e, "HIBANA_SSD"),
            ssd_gib=float(e.get("HIBANA_SSD_GIB") or "200"),
            ssd_dir=_str(e, "HIBANA_SSD_DIR", SSD_DIR),
            ssd_block_tokens=_ssd_block(_int(e, "HIBANA_SSD_BLOCK_TOKENS", 256)),
            ssd_trace=_flag(e, "HIBANA_SSD_TRACE"),
            ssd_writers=_positive(e, "HIBANA_SSD_WRITERS", 4),
            ssd_staging_mib=_positive(e, "HIBANA_SSD_STAGING_MIB", 512),
            ssd_chunk_mib=_positive(e, "HIBANA_SSD_CHUNK_MIB", 256),
            kv_format=_str(e, "HIBANA_KV_FORMAT", "fp8"),
            verify_attention=_str(e, "HIBANA_VERIFY_ATTENTION", "auto"),
            kv_pool_tokens=_int(e, "HIBANA_KV_POOL_TOKENS", 0) or None,
            traces=_str(e, "HIBANA_TRACES"),
            traces_max_mib=_int(e, "HIBANA_TRACES_MAX_MIB", 32768),
            trace_confidence=_flag(e, "HIBANA_TRACE_CONFIDENCE"),
            debug_sync=_flag(e, "HIBANA_DEBUG_SYNC"),
            bench_verify_state=e.get("HIBANA_BENCH_VERIFY_STATE", "snapshots"),
            moe_keep=_int(e, "HIBANA_MOE_KEEP", 0),
            moe_budget=budget[1],
            moe_budget_per_request=budget[0],
            vision_max_pixels=int(e.get("HIBANA_VISION_MAX_PIXELS", 2048 * 2048)),
            warmup_prefill_tokens=int(e.get("HIBANA_WARMUP_PREFILL_TOKENS", "4096") or "0"),
            log_requests=e.get("HIBANA_LOG_REQUESTS", "1").strip().lower() not in {"0", "false", "no", "off", ""},
            log_ignore=e.get("HIBANA_LOG_IGNORE", ""),
            default_temperature=_sampling_default(e, "temperature"),
            default_top_p=_sampling_default(e, "top_p"),
            qsa_qkv_overlap=e.get("HIBANA_QSA_QKV_OVERLAP", "1") != "0",
            gdn_conv_overlap=e.get("HIBANA_GDN_CONV_OVERLAP", "1") != "0",
            moe_overlap=e.get("HIBANA_MOE_OVERLAP", "1") != "0",
            moe_pair_bf16_rows=_positive(e, "HIBANA_MOE_PAIR_BF16_ROWS", 256),
            hyper_mix_cuda=int(e.get("HIBANA_HYPER_MIX_CUDA", "0")),
            w3_skip_regex=e.get("HIBANA_W3_SKIP_REGEX", "").strip(),
            mtp_weights=e.get("HIBANA_MTP_WEIGHTS", "").strip(),
            mtp_w3_experts=e.get("HIBANA_MTP_W3_EXPERTS", "0") == "1",
            mtp_w3_experts_path=e.get("HIBANA_MTP_W3_EXPERTS_PATH", "").strip(),
            results_dir=e.get("HIBANA_RESULTS", "/data"),
            route_candidates=int(e.get("HIBANA_ROUTE_CANDIDATES") or "20"),
            route_parseval=e.get("HIBANA_ROUTE_PARSEVAL", "0") == "1",
            route_beta=float(e.get("HIBANA_ROUTE_BETA") or "0.0"),
            think_guard=e.get("HIBANA_THINK_GUARD", "0") == "1",
            report_repetition_stop=_flag(e, "HIBANA_REPORT_REPETITION_STOP"),
            think_open_id=int(e.get("HIBANA_THINK_OPEN_ID", "248068")),
            think_close_id=int(e.get("HIBANA_THINK_CLOSE_ID", "248069")),
            think_eos_id=int(e.get("HIBANA_THINK_EOS_ID", "248046")),
            tool_open_id=int(e.get("HIBANA_TOOL_OPEN_ID", "248058")),
            tool_close_id=int(e.get("HIBANA_TOOL_CLOSE_ID", "248059")),
            code_fence_ids=tuple(int(x) for x in e.get("HIBANA_CODE_FENCE_IDS", "71093,52451").split(",") if x.strip()),
            think_budget_frac=float(e.get("HIBANA_THINK_BUDGET_FRAC", "0.75")),
            think_max_tokens=int(e.get("HIBANA_THINK_MAX_TOKENS", "24576")),
            think_budget_grace=int(e.get("HIBANA_THINK_BUDGET_GRACE", "48")),
            think_guard_log=e.get("HIBANA_THINK_GUARD_LOG", "1") != "0",
            think_soft_bias=float(e.get("HIBANA_THINK_SOFT_BIAS", "0.0") or "0.0"),
            think_soft_firm_bias=float(e.get("HIBANA_THINK_SOFT_FIRM_BIAS", "16.0") or "16.0"),
            think_soft_start=int(e.get("HIBANA_THINK_SOFT_START", "3584") or "3584"),
            think_soft_end=int(e.get("HIBANA_THINK_SOFT_END", "8192") or "8192"),
            think_soft_firm_end=int(e.get("HIBANA_THINK_SOFT_FIRM_END", "12288") or "12288"),
            think_soft_start_frac=float(e.get("HIBANA_THINK_SOFT_START_FRAC", "0.25") or "0.25"),
            think_soft_end_frac=float(e.get("HIBANA_THINK_SOFT_END_FRAC", "0.50") or "0.50"),
            think_soft_firm_frac=float(e.get("HIBANA_THINK_SOFT_FIRM_FRAC", "0.68") or "0.68"),
            tg_long_n=int(e.get("HIBANA_TG_LONG_N", "24")),
            tg_long_win=int(e.get("HIBANA_TG_LONG_WIN", "4096")),
            tg_long_think_min_tokens=int(e.get("HIBANA_TG_LONG_THINK_MIN_TOKENS", "512")),
            tg_long_think_k=int(e.get("HIBANA_TG_LONG_THINK_K", "4")),
            tg_long_think_hard_k=int(e.get("HIBANA_TG_LONG_THINK_HARD_K", "6")),
            tg_long_think_nov_max=float(e.get("HIBANA_TG_LONG_THINK_NOV_MAX", "0.58")),
            tg_long_vis_n=int(e.get("HIBANA_TG_LONG_VIS_N", e.get("HIBANA_TG_LONG_N", "64"))),
            tg_long_vis_k=int(e.get("HIBANA_TG_LONG_VIS_K", "8")),
            tg_long_vis_hard_k=int(e.get("HIBANA_TG_LONG_VIS_HARD_K", "12")),
            tg_long_vis_nov_max=float(e.get("HIBANA_TG_LONG_VIS_NOV_MAX", "0.30")),
            tg_short_n=int(e.get("HIBANA_TG_SHORT_N", "10")),
            tg_short_win=int(e.get("HIBANA_TG_SHORT_WIN", "512")),
            tg_short_vis_win=int(e.get("HIBANA_TG_SHORT_VIS_WIN", e.get("HIBANA_TG_SHORT_WIN", "256"))),
            tg_short_think_k=int(e.get("HIBANA_TG_SHORT_THINK_K", "8")),
            tg_short_vis_k=int(e.get("HIBANA_TG_SHORT_VIS_K", "7")),
            tg_novelty_max=float(e.get("HIBANA_TG_NOVELTY_MAX", "0.45")),
            tg_short_hard_k=int(e.get("HIBANA_TG_SHORT_HARD_K", "12")),
            tg_short_hard_nov_max=float(e.get("HIBANA_TG_SHORT_HARD_NOV_MAX", "0.65")),
            tg_code_long_n=int(e.get("HIBANA_TG_CODE_LONG_N", "64")),
            tg_code_long_win=int(e.get("HIBANA_TG_CODE_LONG_WIN", "2048")),
            tg_code_long_k=int(e.get("HIBANA_TG_CODE_LONG_K", "6")),
            tg_code_novelty_max=float(e.get("HIBANA_TG_CODE_NOVELTY_MAX", "0.25")),
            tg_code_periodic_reps=int(e.get("HIBANA_TG_CODE_PERIODIC_REPS", "12")),
            tg_code_periodic_p1_reps=int(e.get("HIBANA_TG_CODE_PERIODIC_P1_REPS", "64")),
        )

    def replace(self, **changes) -> EngineConfig:
        return dataclasses.replace(self, **changes)

    def describe(self) -> dict:
        """Every field, for `/get_server_info` and run records."""
        return dataclasses.asdict(self)

    def model_cache(self, env_name: str | None) -> str | None:
        """The cache a target names by its variable (`Target.cache_env`)."""
        if env_name == "HIBANA_FLASHNEXT_CACHE":
            return self.flashnext_cache
        return None


_installed: EngineConfig | None = None


def current() -> EngineConfig:
    """The installed configuration; the first call without one installs `from_env()`."""
    global _installed
    if _installed is None:
        _installed = EngineConfig.from_env()
    return _installed


def install(config: EngineConfig) -> EngineConfig:
    global _installed
    _installed = config
    return config


def reset() -> None:
    """Forget the installed value (tests): the next `current()` reads the environment again."""
    global _installed
    _installed = None


@contextmanager
def using(config: EngineConfig):
    global _installed
    previous = _installed
    _installed = config
    try:
        yield config
    finally:
        _installed = previous
