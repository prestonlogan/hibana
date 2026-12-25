"""Native GB10 (SM 12.1) CUDA kernels for the NemoChonk DSA Lightning Indexer (K6).

Geometry: H_idx=4, D_idx=128, topk=2048, norm_eps=1e-6, upward power-of-two
UE8M0 FP8 (float8_e4m3fn) quantization.

Page aux row layout (132 bytes/token):
    [128 bytes E4M3 quantized key | 4-byte float32 power-of-two scale]
stored in [N_pages, page_size, 132] (or [N_pages, 132] for page_size=1) uint8.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from hibana.kernels.builds import load_cuda_extension

INDEX_HEADS = 4
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
INDEX_NORM_EPS = 1e-6
PAGE_AUX_BYTES = 132
WEIGHTS_SCALE = INDEX_HEAD_DIM ** -0.5 * INDEX_HEADS ** -0.5
DEFAULT_AMAX_FLOOR = 1e-10

_SRC = Path(__file__).resolve().parent / "csrc" / "dsa_indexer.cu"
_TILE_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_TOPK_WORKSPACE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _topk_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ws = _TOPK_WORKSPACE.get(device)
    if ws is None:
        ws = (
            torch.empty((8, 32, 2048), dtype=torch.int32, device=device),
            torch.empty((8, 2048), dtype=torch.int64, device=device),
            torch.empty((8, 4096), dtype=torch.int64, device=device),
            torch.empty((8, 8), dtype=torch.int32, device=device),
        )
        _TOPK_WORKSPACE[device] = ws
    return ws


@functools.cache
def _module():
    return load_cuda_extension("hibana_dsa_indexer", _SRC)


def _tile_workspace(device: torch.device, max_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    tiles, count = _TILE_WORKSPACE.get(device, (None, None))
    if tiles is None or tiles.shape[0] < max_rows:
        cap = max(max_rows, 1024)
        tiles = torch.empty((cap, 3), dtype=torch.int32, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        _TILE_WORKSPACE[device] = (tiles, count)
    return tiles, count


def layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = INDEX_NORM_EPS,
) -> torch.Tensor:
    """BF16 LayerNorm with weight and bias (default eps=1e-6) for q_input_norm."""
    return _module().layernorm_bf16(
        x if x.stride(-1) == 1 else x.contiguous(),
        weight if weight.is_contiguous() else weight.contiguous(),
        bias if bias.is_contiguous() else bias.contiguous(),
        float(eps),
    )


def fused_q_quant_scale(
    q: torch.Tensor,
    weights: torch.Tensor,
    *,
    weights_scale: float = WEIGHTS_SCALE,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused upward power-of-two UE8M0 FP8 quantization of q [T, 4, 128] and weight scaling.

    Computes w_scaled = weights * q_scale * weights_scale in float32.
    Returns (q_fp8 [T, 4, 128] float8_e4m3fn, w_scaled [T, 4] float32).
    """
    return _module().fused_q_quant_scale(
        q if q.stride(-1) == 1 else q.contiguous(),
        weights if weights.stride(-1) == 1 else weights.contiguous(),
        float(weights_scale),
        float(amax_floor),
    )


def fused_k_norm_scatter(
    k_raw: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    page_aux: torch.Tensor,
    slots: torch.Tensor,
    *,
    eps: float = INDEX_NORM_EPS,
    amax_floor: float = DEFAULT_AMAX_FLOOR,
) -> None:
    """Fused K LayerNorm (weight+bias) + UE8M0 FP8 quantization + paged page_aux scatter.

    Writes 132-byte rows [128 E4M3 | 4-byte F32 pow2 scale] into page_aux at `slots`
    (negative slots are skipped cleanly; CUDA-graph safe).
    """
    _module().fused_k_norm_scatter(
        k_raw if k_raw.stride(-1) == 1 else k_raw.contiguous(),
        weight if weight.is_contiguous() else weight.contiguous(),
        bias if bias.is_contiguous() else bias.contiguous(),
        page_aux,
        slots if slots.is_contiguous() else slots.contiguous(),
        float(eps),
        float(amax_floor),
    )


def _as_int32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def score_mqa(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    page_aux: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    row_seq: torch.Tensor,
    positions: torch.Tensor,
    max_len: int,
    *,
    out: torch.Tensor | None = None,
    row_offset: int = 0,
    chunk_rows: int | None = None,
    write_masked_inf: bool = True,
    verify_steps: int = 1,
) -> torch.Tensor:
    """Native ReLU MQA scoring with causal masking over paged FP8 indexer keys.

    Computes:
        score(t, j) = k_scale[j] * sum_h w_scaled[t, h] * relu(q_fp8[t, h] . k_fp8[j])
    for 0 <= j <= min(positions[t], seq_len(row_seq[t]) - 1), and -inf otherwise
    (upper-triangle -inf writes may be skipped internally when `write_masked_inf=False`).
    If `chunk_rows` is omitted, score all rows from `row_offset` to the end.
    For `verify_steps` in 2..8, each consecutive group of that many rows starting at
    row zero must share one `row_seq` value. Only chunks aligned at both ends reuse
    the group's KV pages. Leave `verify_steps=1` for variable-length groups.
    """
    rows = q_fp8.shape[0] - row_offset if chunk_rows is None else chunk_rows
    if row_offset < 0 or rows < 0 or max_len < 0 or row_offset + rows > q_fp8.shape[0]:
        raise ValueError("score_mqa: row range or max_len out of bounds")
    if out is None:
        out = torch.empty((rows, max_len), dtype=torch.float32, device=q_fp8.device)
    if rows == 0 or max_len == 0:
        return out
    mod = _module()
    kv_indices = _as_int32_contig(kv_indices)
    kv_indptr = _as_int32_contig(kv_indptr)
    row_seq = row_seq.contiguous()
    positions = positions.contiguous()

    if 2 <= verify_steps <= 8 and row_offset % verify_steps == 0 and rows % verify_steps == 0:
        mod.score_mqa_verify(
            q_fp8, w_scaled, page_aux, kv_indices, kv_indptr, row_seq, positions,
            out, row_offset, rows, max_len, int(verify_steps), bool(write_masked_inf),
        )
    elif rows > 32 and not torch.cuda.is_current_stream_capturing():
        tiles, count = _tile_workspace(q_fp8.device, rows)
        mod.score_mqa_mma(
            q_fp8, w_scaled, page_aux, kv_indices, kv_indptr, row_seq, positions,
            out, tiles, count, row_offset, rows, max_len, bool(write_masked_inf),
        )
    else:
        mod.score_mqa_warp(
            q_fp8, w_scaled, page_aux, kv_indices, kv_indptr, row_seq, positions,
            out, row_offset, rows, max_len, bool(write_masked_inf),
        )
    return out


def _output_kind(output: str) -> int:
    if output == "pages":
        return 0
    if output == "local":
        return 1
    raise ValueError(f"Unsupported output kind {output!r}; expected 'pages' or 'local'")


def select_topk(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    page_aux: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    row_seq: torch.Tensor,
    positions: torch.Tensor,
    *,
    topk: int = INDEX_TOPK,
    max_len: int | None = None,
    output: str = "pages",
    scores_scratch: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    verify_steps: int = 1,
) -> torch.Tensor:
    """Score + causal mask + exact Top-K selection (`int32`, `-1` padded).

    - CUDA-graph safe for decode/verify when `max_len` (and optionally static
      `scores_scratch` / `out`) are provided: zero host synchronizations.
    - Variable-length prefill automatically chunks over query rows so scratch
      memory remains bounded regardless of batch/sequence length.
    - A row with `topk` causal keys or fewer gets all of them in order.
    - `verify_steps` uses the same fixed-size `row_seq` groups as `score_mqa`.
    """
    kind = _output_kind(output)
    rows = q_fp8.shape[0]
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp8.device)
    if rows == 0:
        return out

    kv_indices = _as_int32_contig(kv_indices)
    kv_indptr = _as_int32_contig(kv_indptr)
    row_seq = row_seq.contiguous()
    positions = positions.contiguous()
    if max_len is None:
        max_len = int(kv_indices.shape[0])

    mod = _module()
    if scores_scratch is not None:
        assert scores_scratch.ndim == 2 and scores_scratch.shape[1] >= max_len
        step = min(rows, scores_scratch.shape[0])
    else:
        step = max(1, min(rows, (16 << 20) // max(max_len, 1)))  # at most 64 MiB of float32 scores a chunk
        scores_scratch = torch.empty((step, max_len), dtype=torch.float32, device=q_fp8.device)

    grouped_steps = verify_steps if (2 <= verify_steps <= 8 and rows % verify_steps == 0 and step >= verify_steps) else 1
    if grouped_steps > 1:
        step = (step // grouped_steps) * grouped_steps

    for r0 in range(0, rows, step):
        n = min(step, rows - r0)
        sc = scores_scratch[:n, :max_len]
        score_mqa(
            q_fp8, w_scaled, page_aux, kv_indices, kv_indptr, row_seq, positions,
            max_len, out=sc, row_offset=r0, chunk_rows=n, write_masked_inf=False,
            verify_steps=grouped_steps if (n % grouped_steps == 0) else 1,
        )
        use_split = (
            n <= 4
            and max_len >= 8192
            and (q_fp8.device in _TOPK_WORKSPACE or not torch.cuda.is_current_stream_capturing())
        )
        if use_split:
            ws_hist, ws_win, ws_cand, ws_meta = _topk_workspace(q_fp8.device)
            mod.topk_2048_split(
                sc, kv_indices, kv_indptr, row_seq, positions, out,
                ws_hist, ws_win, ws_cand, ws_meta,
                r0, n, topk, kind,
            )
        else:
            mod.topk_2048(sc, kv_indices, kv_indptr, row_seq, positions, out, r0, n, topk, kind)

    return out
