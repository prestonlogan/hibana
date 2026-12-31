"""GEMM choices for prefill: CUTLASS tactics for the NVFP4 MLP GEMMs, cuBLASLt algorithms for the FP8 projections.

Every one of FlashInfer 0.6.17's 32 CUTLASS FP4 tactics (SM120 on GB10, SM100 on Thor) produces bitwise-identical
output for these shapes: the tactics differ in tiling and schedule, not in the K reduction order. The choice therefore
only moves time. FlashInfer's default heuristic is up to 1.2x (GB10) / 1.43x (Thor) slower on gate/up from 1,024 rows,
and up to 1.65x (GB10) / 1.85x (Thor) slower on down at the 3-4K rows a batched prefill reaches
(`profiling/prefill_gemm_tactics.py` measures every tactic and checks the output; `tests/gpu/test_prefill_gemm.py`).
Below the listed row counts the default stays: the measured gains there are within noise.

The FP8 projections (attention q/k/v and o, GDN in_qkv, in_z, out, Nemotron Mamba/attention) run cuBLASLt through
torch._scaled_mm. For a full 2,048-row prefill chunk, every algorithm in FlashInfer's cuBLASLt enumeration gives the
same bits as _scaled_mm, and the listed one is faster (1-9% on GB10, 5-53% on Thor). The enumeration is per exact
shape, so the choice applies at 2,048 rows only, and the first call of each shape checks it against _scaled_mm bit for
bit (a different cuBLAS may enumerate differently): on a mismatch that shape keeps _scaled_mm.
"""

from __future__ import annotations

from functools import lru_cache

import torch

# Per SM major (12: GB10 SM120, 11: Thor SM110): (out_features, in_features) -> (fewest rows, tactic).
TACTICS = {
    12: {(34816, 5120): (1024, 24), (5120, 17408): (1536, 25),
         (6656, 19968): (2048, 24)},  # Muse Glimmer's down: 2.13 -> 1.74 ms at 2,048 rows
    11: {(34816, 5120): (1024, 28), (5120, 17408): (2048, 2)},
}
# Per SM major: (out_features, in_features) of an FP8 linear at FP8_ROWS rows -> cuBLASLt enumeration index.
FP8_ROWS = 2048
FP8_ALGOS = {
    12: {(10240, 5120): 2, (6144, 5120): 2, (5120, 6144): 2, (14336, 5120): 0,
         (10240, 320): 3, (320, 10240): 0, (10240, 2560): 2, (6144, 2560): 3, (2560, 6144): 2, (13312, 2560): 2,
         (2560, 640): 1},
    11: {(6144, 5120): 1, (14336, 5120): 1, (10240, 2560): 4, (2560, 6144): 0, (13312, 2560): 5,
         (18560, 4096): 2, (4096, 4096): 3},
}
_fp8_checked: dict[tuple[int, int], bool] = {}


@lru_cache(maxsize=None)
def _sm_major(device_index: int | None = 0) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def tactic(m: int, n: int, k: int, device: torch.device) -> int | None:
    """The tactic for an [m, k] x [k, n] FP4 GEMM, or None for FlashInfer's default."""
    rule = TACTICS.get(_sm_major(device.index), {}).get((n, k))
    return rule[1] if rule is not None and m >= rule[0] else None


@lru_cache(maxsize=None)
def _runner(major: int):
    from flashinfer.gemm.gemm_base import get_gemm_sm100_module_cutlass_fp4, get_gemm_sm120_module_cutlass_fp4
    mod = get_gemm_sm120_module_cutlass_fp4 if major == 12 else get_gemm_sm100_module_cutlass_fp4
    return mod().cutlass_fp4_gemm_runner()


def fp4_gemm(x_fp4: torch.Tensor, x_sf: torch.Tensor, lin, chosen: int) -> torch.Tensor:
    """`mm_fp4(..., backend="cutlass")` for a BF16 output with the given tactic."""
    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE, _get_cache_buf
    out = torch.empty((x_fp4.shape[0], lin.out_features), device=x_fp4.device, dtype=torch.bfloat16)
    workspace = _get_cache_buf("mm_fp4_workspace", DEFAULT_WORKSPACE_SIZE, x_fp4.device)
    # The runner's sixth, eighth and ninth inputs (output dtype, block size, layout flag) are unused by the CUTLASS path.
    _runner(_sm_major(x_fp4.device.index)).forward(
        [x_fp4, lin.weight.T, x_sf, lin.weight_scale_swizzled.T, lin.alpha, None, out, None, None, workspace],
        tactic=chosen)
    return out


@lru_cache(maxsize=None)
def _fp8_runner():
    from flashinfer.gemm.gemm_base import get_gemm_module
    return get_gemm_module().cublas_fp8_gemm_runner()


def fp8_gemm(x_q: torch.Tensor, weight: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor | None:
    """x_q [M, K] @ weight [N, K]^T in FP8 with per-tensor scales, BF16 out, through the chosen cuBLASLt algorithm;
    None for torch._scaled_mm."""
    n, k = weight.shape
    algo = FP8_ALGOS.get(_sm_major(x_q.device.index), {}).get((n, k))
    if algo is None or x_q.shape[0] != FP8_ROWS or _fp8_checked.get((n, k)) is False:
        return None
    from flashinfer.gemm.gemm_base import DEFAULT_WORKSPACE_SIZE, _get_cache_buf
    out = torch.empty((1, FP8_ROWS, n), device=x_q.device, dtype=torch.bfloat16)
    workspace = _get_cache_buf("bmm_fp8_workspace", DEFAULT_WORKSPACE_SIZE, x_q.device)
    _fp8_runner().forward([x_q[None], weight.t()[None], scale_a.reshape(()), scale_b.reshape(()), out, workspace], tactic=algo)
    if (n, k) not in _fp8_checked:  # once per shape: the same bits as the default dispatch, or keep the default
        reference = torch._scaled_mm(x_q, weight.t(), scale_a=scale_a.reshape(1, 1), scale_b=scale_b.reshape(1, 1),
                                     out_dtype=torch.bfloat16)
        _fp8_checked[n, k] = torch.equal(out[0].view(torch.int16), reference.view(torch.int16))
        if not _fp8_checked[n, k]:
            return reference
    return out[0]
