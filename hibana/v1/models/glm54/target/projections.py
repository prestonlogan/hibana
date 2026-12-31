"""Align small GEMMs to verifier geometry without writing extra cache rows."""

import os

import torch.nn.functional as F

_MODE = os.environ.get("GLM54_LINEAR", "native")
if _MODE not in ("native", "aligned"):
    raise ValueError("Expected GLM54_LINEAR=native or aligned")


def align(x):
    n = len(x)
    if _MODE == "aligned" and 0 < n < 8:
        return F.pad(x, (0, 0) * (x.ndim - 1) + (0, 8 - n))
    return x


def linear(x, weight, bias=None):
    return F.linear(align(x), weight, bias)[: len(x)]
