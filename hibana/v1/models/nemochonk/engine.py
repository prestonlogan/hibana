"""NemoChonk-Nano-95B-A7B-Preview on one Spark: the v1 engine's entry point."""

from __future__ import annotations

from pathlib import Path

from hibana.kernels import nf12, w3, wide_residual
from hibana.v1.contract import CachePolicy, Engine
from hibana.v1.models.nemochonk.draft.proposer import drafter
from hibana.v1.models.nemochonk.graphs import DecodeGraphs
from hibana.v1.models.nemochonk.round import NemoChonkRound
from hibana.v1.models.nemochonk.target.kernels import (dsa_topk, gdp_verify, mxfp4_moe, mxfp8_gemv, nemochonk_ops, nf11,
                                                       q8g32_asym)
from hibana.v1.models.nemochonk.target.model import NemoChonk
from hibana.weights.mistral import snapshot_identity


def load(target, snap: Path, log=print, **kwargs) -> NemoChonk:
    model = NemoChonk(snap, target, log=log, **kwargs)
    model.weights_identity = snapshot_identity(snap)
    model.engine = ENGINE
    return model


KERNELS = (dsa_topk.module, gdp_verify.module, mxfp4_moe.module, mxfp4_moe.prefill_module, mxfp8_gemv.module, nemochonk_ops.module,
           nf11.module, q8g32_asym.module, nf12._module, w3._module, wide_residual._module)
ENGINE = Engine("nemochonk", load, drafter, NemoChonkRound, DecodeGraphs, CachePolicy(), KERNELS)
