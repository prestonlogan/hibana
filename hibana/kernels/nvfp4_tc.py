# SPDX-License-Identifier: Apache-2.0
"""Small-M (1..16 rows) BF16-activation x NVFP4-weight tensor-core GEMM (`csrc/nvfp4_tc.cu`)."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("csrc") / "nvfp4_tc.cu"
MAX_ROWS = 16


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    from hibana.engine.config import current
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", current().cuda_arch)
    revision = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:16]
    return load(name=f"hibana_nvfp4_tc_{revision}", sources=[str(_SRC)], extra_cuda_cflags=["-O3"], verbose=False)


def pack_weight_mma(weight: torch.Tensor, global_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16 [N, K] to NVFP4 and pre-pack for coalesced 128-bit MMA loads.
    Returns (w_fp4_orig, w_sf_swz_clone, w_pack, sf_pack) so prefill M>16 can use mm_fp4 and M<=16 uses W4A16 TC."""
    from hibana.kernels.nvfp4_quant import nvfp4_quantize
    w_fp4, w_sf_swz = nvfp4_quantize(weight.contiguous(), global_scale)
    w_sf_swz = w_sf_swz.clone()
    n, k = weight.shape
    groups = k // 16
    k_pad = (groups + 3) // 4 * 4
    rows = torch.arange(n, device=weight.device, dtype=torch.int64)[:, None]
    cols = torch.arange(groups, device=weight.device, dtype=torch.int64)[None, :]
    off = (rows // 128) * (128 * k_pad) + ((rows % 128) % 32) * 16 + (((rows % 128) // 32) % 4) * 4 + (cols // 4) * 512 + (cols % 4)
    w_sf_lin = w_sf_swz.view(torch.uint8).reshape(-1)[off].contiguous()  # [N, K/16]

    # Pack w_fp4 [N, K/2] -> [N/16, K/64, 8(g), 4(t), 4(sub), 4(a0,a1,a2,a3)] uint8
    # For each (tile_n, st, g, t, sub):
    #   a0 = w_fp4[tile_n*16 + g,     (st*4 + sub)*8 + t]
    #   a1 = w_fp4[tile_n*16 + g + 8, (st*4 + sub)*8 + t]
    #   a2 = w_fp4[tile_n*16 + g,     (st*4 + sub)*8 + 4 + t]
    #   a3 = w_fp4[tile_n*16 + g + 8, (st*4 + sub)*8 + 4 + t]
    w_view = w_fp4.view(n // 16, 2, 8, k // 64, 4, 2, 4)  # [tile_n, half_r(2), g(8), st, sub(4), half_k(2), t(4)]
    w_pack = w_view.permute(0, 3, 2, 6, 4, 5, 1).contiguous()  # [tile_n, st, g, t, sub, half_k, half_r] -> 16 bytes/lane!
    # Pack w_sf_lin [N, K/16] -> [tile_n, st, half_r(2), g(8), sub(4)] -> 64 bytes per warp step (16 uint32)!
    sf_view = w_sf_lin.view(n // 16, 2, 8, k // 64, 4)  # [tile_n, half_r(2), g(8), st, sub(4)]
    sf_pack = sf_view.permute(0, 3, 1, 2, 4).contiguous()
    return w_fp4, w_sf_swz, w_pack.view(-1), sf_pack.view(-1)


def nvfp4_w4a16_tc(x: torch.Tensor, w_pack: torch.Tensor, sf_pack: torch.Tensor, inv_gs_w: torch.Tensor, n_out: int) -> torch.Tensor:
    """x BF16 [M<=16, K] -> BF16 [M, N] using pre-packed NVFP4 weights."""
    return _module().nvfp4_w4a16_tc(x.contiguous(), w_pack, sf_pack, inv_gs_w, int(n_out))


def nvfp4_w4a16_tc_tiles(x: torch.Tensor, w_pack: torch.Tensor, sf_pack: torch.Tensor, inv_gs_tiles: torch.Tensor,
                         n_out: int) -> torch.Tensor:
    """x BF16 [M<=16, K] -> BF16 [M, N] over packed weights concatenated along N, one global scale per 16-row tile."""
    return _module().nvfp4_w4a16_tc_tiles(x.contiguous(), w_pack, sf_pack, inv_gs_tiles, int(n_out))


def nvfp4_w4a16_tc_split2(x: torch.Tensor, w_pack: torch.Tensor, sf_pack: torch.Tensor, inv_gs_w: torch.Tensor,
                          n1_out: int, n2_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x BF16 [M<=16, K] -> (BF16 [M, n1], BF16 [M, n2]) directly without split copy."""
    return _module().nvfp4_w4a16_tc_split2(x.contiguous(), w_pack, sf_pack, inv_gs_w, int(n1_out), int(n2_out))


def nvfp4_w4a16_tc_silu_mul(gu: torch.Tensor, w_pack: torch.Tensor, sf_pack: torch.Tensor, inv_gs_w: torch.Tensor,
                            n_out: int) -> torch.Tensor:
    """gu BF16 [M<=16, 2*K] -> silu(gate)*up @ W^T BF16 [M, N] in one fused kernel."""
    return _module().nvfp4_w4a16_tc_silu_mul(gu.contiguous(), w_pack, sf_pack, inv_gs_w, int(n_out))
