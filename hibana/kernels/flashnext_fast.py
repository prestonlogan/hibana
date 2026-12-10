"""SM120/121 CUDA kernels for Flash-Next small BF16 projections, 1-block route_budget, and PDL inject_combine_norm."""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

_SRC = Path(__file__).resolve().parent / "csrc" / "flashnext_fast.cu"


@functools.cache
def module():
    from torch.utils.cpp_extension import load
    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    rev = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    return load(name=f"hibana_flashnext_fast_{rev}", sources=[str(_SRC)],
                extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def bf16_small_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return module().bf16_small_gemm(x.contiguous(), w.contiguous())


def route_budget_256(logits: torch.Tensor, k: int, keep: int, budget: int, slots: torch.Tensor | None = None,
                     steps: int = 1, repeat: bool = False, per_request: int = 0, min_cap: int = 0):
    return tuple(module().route_budget_256(logits.contiguous(), int(k), int(keep), int(budget), slots,
                                           int(steps), bool(repeat), int(per_request), int(min_cap)))


def router_route_256(x: torch.Tensor, w: torch.Tensor, k: int, keep: int, budget: int, slots: torch.Tensor | None = None,
                     steps: int = 1, per_request: int = 0, min_cap: int = 0):
    return tuple(module().router_route_256(x.contiguous(), w.contiguous(), int(k), int(keep), int(budget), slots,
                                           int(steps), int(per_request), int(min_cap)))


def inject_combine_norm_cuda(hyper: torch.Tensor, block: torch.Tensor, inj, hc: int, hidden: int,
                             weight: torch.Tensor, eps: float, need_amax: bool = True):
    if isinstance(inj, tuple):
        x, wi = inj
        return tuple(module().inject_combine_norm_cuda(hyper.contiguous(), block.contiguous(), None,
                                                       x.contiguous(), wi.contiguous(), weight.contiguous(),
                                                       int(hc), int(hidden), float(eps), bool(need_amax)))
    return tuple(module().inject_combine_norm_cuda(hyper.contiguous(), block.contiguous(), inj.contiguous(),
                                                   None, None, weight.contiguous(), int(hc), int(hidden),
                                                   float(eps), bool(need_amax)))


def moe_combine_pairs_2048(y: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, shared: torch.Tensor,
                           x: torch.Tensor, gate_w: torch.Tensor, e_lo: int, e_n: int) -> torch.Tensor:
    return module().moe_combine_pairs_2048(y.contiguous(), ids.contiguous(), weights.contiguous(),
                                           shared.contiguous(), x.contiguous(), gate_w.contiguous(),
                                           int(e_lo), int(e_n))


def silu_mul_cuda(gu: torch.Tensor) -> torch.Tensor:
    return module().silu_mul_cuda(gu.contiguous())


def ple_verify_gather(hp: torch.Tensor, drafts: torch.Tensor, mult: torch.Tensor, sizes: torch.Tensor,
                      offsets: torch.Tensor, table: torch.Tensor, out: torch.Tensor,
                      hpn: int, eos: int, base: int) -> None:
    module().ple_verify_gather(hp.contiguous(), drafts, mult, sizes, offsets, table, out, int(hpn), int(eos), int(base))


def ple_verify_gather_1seq(h0: int, h1: int, pending: int, drafts: torch.Tensor, mult: torch.Tensor, sizes: torch.Tensor,
                           offsets: torch.Tensor, table: torch.Tensor, out: torch.Tensor,
                           hpn: int, eos: int, base: int) -> None:
    module().ple_verify_gather_1seq(int(h0), int(h1), int(pending), drafts, mult, sizes, offsets, table, out, int(hpn), int(eos), int(base))


def ple_verify_gather_tree_1seq(h0: int, h1: int, pending: int, drafts: torch.Tensor, alts: torch.Tensor,
                                mult: torch.Tensor, sizes: torch.Tensor, offsets: torch.Tensor, table: torch.Tensor,
                                out: torch.Tensor, hpn: int, eos: int, base: int, leaves1: int, leaves2: int) -> None:
    module().ple_verify_gather_tree_1seq(int(h0), int(h1), int(pending), drafts, alts, mult, sizes, offsets, table, out,
                                         int(hpn), int(eos), int(base), int(leaves1), int(leaves2))


def draft_fill_1seq(st: dict, kv_lens: torch.Tensor, intws: torch.Tensor, table: torch.Tensor, row: int, last_tok: int,
                    mask_tok: int, pos0: int, base: int, end: int, window: int, s: int) -> None:
    module().draft_fill_1seq(st['tokens'], st['positions'], st['pages'], st['indices'], st['kv'], st['qo'], st['last'],
                             kv_lens, intws, table, int(row), int(last_tok), int(mask_tok), int(pos0), int(base), int(end),
                             int(window), int(s))


def qsa_static_rows_1seq(pages: torch.Tensor, first: int, n: int, ratio: int,
                         members_out: torch.Tensor, writes_out: torch.Tensor) -> None:
    module().qsa_static_rows_1seq(pages, int(first), int(n), int(ratio), members_out, writes_out)


def fill_verify_1seq(drafts: torch.Tensor, new_pages: torch.Tensor,
                     pending_tok: int, pos0: int, rope_delta: int, slot: int, s_len: int,
                     out_tokens: torch.Tensor, out_pos: torch.Tensor,
                     out_rope: torch.Tensor | None, out_pages: torch.Tensor, out_slots: torch.Tensor) -> None:
    module().fill_verify_1seq(drafts, new_pages, int(pending_tok), int(pos0), int(rope_delta), int(slot), int(s_len),
                              out_tokens, out_pos, out_rope, out_pages, out_slots)


def fp8_kv_write(k: torch.Tensor, v: torch.Tensor, pages: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor) -> None:
    """kc[pages[t], 0] = k[t].to(float8_e4m3fn) and the same for v, in one launch (HIBANA_KV_WRITE_FUSED)."""
    module().fp8_kv_write(k, v, pages, kc, vc)


def fp8_shortlist_rescore(x: torch.Tensor, w_fp8: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    return module().fp8_shortlist_rescore(x.contiguous(), w_fp8.contiguous(), cand.contiguous())


def silu_mul_split_bf16(gate_up: torch.Tensor) -> torch.Tensor:
    return module().silu_mul_split_bf16(gate_up.contiguous())
