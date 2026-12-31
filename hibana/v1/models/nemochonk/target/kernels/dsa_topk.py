"""Exact top-k page selection for the indexer's prompt path (csrc/dsa_topk.cu)."""

from __future__ import annotations

from functools import cache

from hibana.v1.models.nemochonk.target.kernels import load


@cache
def module():
    return load("dsa_topk")

