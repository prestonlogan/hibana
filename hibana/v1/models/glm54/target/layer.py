"""GLM-5.4 decoder layers and learned residual gates at loop boundaries."""

import os

import torch
import torch.nn.functional as F

from hibana.v1.models.glm54.target.attention import Attention, rmsnorm
from hibana.v1.models.glm54.target.layout import LOOP_END, LOOP_START
from hibana.v1.models.glm54.target.projections import linear

_GATE = os.environ.get("GLM54_GATE", "eager")


def sub(params, prefix):
    return {name[len(prefix) :]: tensor for name, tensor in params.items() if name.startswith(prefix)}


def router(x, weight, bias):
    """The correction bias only changes expert selection."""
    logits = linear(x.float(), weight)
    if _GATE == "triton" and x.is_cuda:
        from hibana.v1.models.glm54.target.kernels.gate import select

        return select(logits, bias)
    if _GATE not in ("eager", "triton"):
        raise ValueError("Expected GLM54_GATE=eager or triton")
    scores = logits.sigmoid()
    # GLM's AOT gate breaks ties by lowest id and accumulates in selection order.
    ids = (scores + bias).argsort(dim=1, descending=True, stable=True)[:, :8].contiguous()
    selected = scores.gather(1, ids)
    total = selected[:, :1]
    for slot in range(1, 8):
        total = total + selected[:, slot : slot + 1]
    probs = selected * torch.where(total > 0, total, 1.0).reciprocal()
    return ids.int(), probs * 2.5


def blend(base, output, gate):
    # The parameter-free gate norm uses torch's default eps, unlike the layer norms.
    normalized = F.rms_norm(base, (base.shape[-1],))
    beta = linear(normalized, *gate).sigmoid()
    return base + beta * (output - base)


class Layer:
    def __init__(self, reader, i, capacity):
        self.i = i
        params = reader.layer(i)
        self.pre, self.post = params["input_layernorm.weight"], params["post_attention_layernorm.weight"]
        self.attn = Attention(sub(params, "self_attn."), capacity, loop=LOOP_START <= i < LOOP_END)
        mlp = sub(params, "mlp.")
        self.routed = None
        if i >= 3:
            self.router_weight = mlp["gate.weight"].float()
            self.bias = mlp["gate.e_score_correction_bias"].float()
            self.routed = reader.load_routed(i)
            mlp = sub(mlp, "shared_experts.")
        self.up, self.gate, self.down = (mlp[p + "_proj.weight"] for p in ("up", "gate", "down"))

    def mlp(self, x):
        dense = F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)
        if self.routed is None:
            return dense
        ids, weights = router(x, self.router_weight, self.bias)
        return dense + self.routed(x, ids, weights)

    def __call__(self, x, start, indices=None, *, cycle=0):
        attention, ids = self.attn(rmsnorm(x, self.pre), start, indices, cycle=cycle)
        residual = x + attention
        return residual + self.mlp(rmsnorm(residual, self.post)), ids
