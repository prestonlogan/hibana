"""What the launcher knows about GLM-5.4-NVFP4. No torch import: read before the engine starts."""

from __future__ import annotations

from hibana.v1.models.glm54.target import config

DEFAULTS = {
    "HIBANA_SERVICE": "hibana-glm54",
    "HIBANA_PORT": "30010",
    "HIBANA_PROFILE": "exact",
    "HIBANA_PROPOSER": "dflash2",
    "HIBANA_VERIFY_STATE": "reconstruct",
    "HIBANA_DRAFT_PRECISION": "bf16",
    "HIBANA_MAX_CONTEXT": "17408",
    "HIBANA_HOST_FLOOR_GIB": "2",
    "default_tp": 4,
    "GLM54_FABRIC": "rdma",
    "GLM54_HEAD": "4",
    "GLM54_Q_TP": "3",
    "GLM54_PAIRED_EXPERT_LAYERS": "r3",
    "GLM54_DRAFT": "triton",
    "GLM54_DRAFT_TP": "2",
    "GLM54_DRAFT_FC": "4",
    "GLM54_DRAFT_SHORT": "1",
    "GLM54_REPLAY": "1",
    "GLM54_PRIME_REPLAY": "1",
    "GLM54_VERIFY_ROWS": "8",
}

# Resident weights + KV + RoCE staging per Spark (~108 GiB load peak above host floor at 17,408 capacity).
LOAD_PEAK_KIB = config.WEIGHT_LOAD_PEAK_BYTES // 1024


def apply_defaults(values: dict[str, str], explicit: dict[str, str]) -> None:
    """Adjust dependent defaults without overwriting an explicit kernel choice."""
    if values.get("HIBANA_SPEC") == "0":
        if "GLM54_DRAFT_FC" not in explicit:
            values["GLM54_DRAFT_FC"] = "1"
        if "GLM54_ADAPT" not in explicit:
            values["GLM54_ADAPT"] = "off"
    # Drop the full projection copies only if every draft path can use the distributed workers.
    if "GLM54_DRAFT_COMPACT" not in explicit:
        compact = (
            values.get("HIBANA_SPEC") != "0"
            and values.get("GLM54_DRAFT") == "triton"
            and values.get("GLM54_DRAFT_TP") in ("2", "4")
            and values.get("GLM54_DRAFT_SHORT") == "1"
        )
        values["GLM54_DRAFT_COMPACT"] = "1" if compact else "0"
    if values.get("GLM54_ROUTER") != "ordered" and "GLM54_ROUTER_STORAGE" not in explicit:
        values["GLM54_ROUTER_STORAGE"] = "full"
    if values.get("GLM54_RDMA") == "ordered" or values.get("GLM54_PREFILL_FABRIC") == "off":
        if "GLM54_PREFILL_BF16" not in explicit:
            values["GLM54_PREFILL_BF16"] = "0"


def adaptive_width(value, maximum):
    """Parse increasing LOW@PERCENT rules. Each width includes the anchor."""
    if value == "off":
        return None
    rules = []
    previous = 1
    for rule in value.split("+"):
        low, sep, percent = rule.partition("@")
        if not (
            sep
            and low.isdecimal()
            and percent.isdecimal()
            and previous < int(low) < maximum
            and 1 <= int(percent) <= 99
        ):
            raise ValueError(
                "Expected off or increasing LOW@PERCENT rules joined by +, "
                "with 2 <= LOW < VERIFY_ROWS and 1..99 percent"
            )
        previous = int(low)
        rules.append((previous, int(percent) / 100))
    return tuple(rules)


def problems(values: dict[str, str], tp: int = 4):
    """Why these settings cannot serve GLM-5.4-NVFP4, one message each."""
    if tp != 4:
        yield "GLM-5.4-NVFP4 requires four Sparks in tensor parallel (tp == 4)"
    accept = values.get("HIBANA_ACCEPT_DEFAULT", "off").strip().lower()
    if accept not in ("", "off", "exact", "0", "1", "1:0", "1:0.0") or float(values.get("HIBANA_ACCEPT_SOFT", "0")):
        yield "GLM-5.4 requires exact acceptance (HIBANA_ACCEPT_DEFAULT=off, HIBANA_ACCEPT_SOFT=0)"
    proposer = values.get("HIBANA_PROPOSER", "dflash2")
    if proposer != "dflash2":
        yield "GLM-5.4 drafts with HIBANA_PROPOSER=dflash2 (set HIBANA_SPEC=0 for plain greedy)"
    if values.get("HIBANA_VERIFY_STATE", "reconstruct") != "reconstruct":
        yield "GLM-5.4 commits by replaying verified rows: HIBANA_VERIFY_STATE=reconstruct"
    if values.get("GLM54_FABRIC", "rdma") not in ("rdma", "nccl", "gloo"):
        yield "GLM54_FABRIC must be rdma, nccl or gloo"
    if values.get("GLM54_RDMA", "fast") not in ("ordered", "fast"):
        yield "GLM54_RDMA must be ordered or fast"
    if values.get("GLM54_PREFILL_BF16", "0") != "0" and (
        values.get("GLM54_RDMA") == "ordered" or values.get("GLM54_PREFILL_FABRIC") == "off"
    ):
        yield "GLM54_PREFILL_BF16 requires GLM54_RDMA=fast and an enabled prefill fabric"
    if values.get("GLM54_WINDOW", "ring") not in ("dense", "ring"):
        yield "GLM54_WINDOW must be dense or ring"
    if values.get("GLM54_DRAFT_FC", "4") not in ("1", "4"):
        yield "GLM54_DRAFT_FC must be 1 or 4"
    if values.get("GLM54_PREFILL", "paired") not in ("default", "ordered", "tiled", "paired", "ptx"):
        yield "GLM54_PREFILL must be default, ordered, tiled, paired or ptx"
    if values.get("GLM54_PREFILL_MOE", "grouped5") not in ("cutlass", "grouped", "grouped4", "grouped5"):
        yield "GLM54_PREFILL_MOE must be cutlass, grouped, grouped4 or grouped5"
    if values.get("GLM54_PREFILL_FABRIC", "both") not in ("off", "sum", "share", "both"):
        yield "GLM54_PREFILL_FABRIC must be off, sum, share or both"
    raw_vrows = values.get("GLM54_VERIFY_ROWS", "8")
    if not raw_vrows.isdigit() or not 2 <= int(raw_vrows) <= 8:
        yield "GLM54_VERIFY_ROWS must be an integer in [2, 8]"
    else:
        try:
            adaptive_width(values.get("GLM54_ADAPT", "off"), int(raw_vrows))
        except ValueError:
            yield "GLM54_ADAPT must be off or increasing LOW@PERCENT rules below GLM54_VERIFY_ROWS"
