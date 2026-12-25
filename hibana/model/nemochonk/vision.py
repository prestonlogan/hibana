"""Pixtral vision encoder implementing `hibana.engine.contracts.VisionEncoder` for NemoChonk."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana.model.nemochonk.wide_residual import rms_norm

IMAGE_TOKEN, IMAGE_BREAK, IMAGE_END, MARKER = 10, 12, 13, "[IMG]"
IDENTITY = b"nemochonk pixtral: 14-pixel patches, 2x2 merge, max 1540px rounded, cv2 INTER_AREA resize, CLIP normalized\n"
NORM_MEAN, NORM_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
# One encode's device memory beyond its output, on the executor's side stream: 871 MiB at the peak of a largest image
# (110 x 110 patches), 1,022 MiB with the allocator's blocks (measured on GB10)
ENCODE_BYTES = 1100 * 2**20


def _target_size(width: int, height: int, max_image_size: int, patch_size: int, merge_size: int) -> tuple[int, int]:
    """`(h_patches, w_patches)` as mistral_common's `ImageEncoder._image_to_num_tokens`, times `merge_size`: an image
    larger than `max_image_size` is scaled to fit with each side rounded, then each side rounds up to whole tokens."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    ratio, step = max(height / max_image_size, width / max_image_size), patch_size * merge_size
    if ratio > 1:
        width, height = max(round(width / ratio), 1), max(round(height / ratio), 1)
    return tuple(((dim - 1) // step + 1) * merge_size for dim in (height, width))


def _area_taps(src: int, dst: int, area: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """One axis of OpenCV's INTER_AREA resize (mistral_common's) as (first, weights): output pixel d is the sum over k
    of weights[d, k] * x[first[d] + k]. Shrinking both axes (`area`), each output pixel averages the source cell it
    covers; otherwise OpenCV takes two taps with its own fractions. Its arithmetic: scale is 1 / (dst / src)."""
    inv = dst / src
    scale, first, rows = 1.0 / inv, [], []
    for d in range(dst):
        if area:
            lo, hi = d * scale, d * scale + scale
            cell = min(scale, src - lo)
            s2 = min(math.floor(hi), src - 1)
            s1 = min(math.ceil(lo), s2)
            lead = s1 - lo > 1e-3  # a partly covered source pixel before s1
            start, w = (s1 - 1, [(s1 - lo) / cell]) if lead else (s1, [])
            w += [1.0 / cell] * (s2 - s1)
            if hi - s2 > 1e-3:
                w.append(min(hi - s2, 1.0, cell) / cell)
        else:
            start = math.floor(d * scale)
            f = float(np.float32((d + 1) - (start + 1) * inv))  # OpenCV's float: 0.99999999999994 is 1, a whole tap
            f = 0.0 if f <= 0 else f - math.floor(f)
            if start >= src - 1:
                start, f = src - 1, 0.0
            w = [1.0 - f, f]
        first.append(start)
        rows.append(w)
    taps = max(map(len, rows))
    return torch.tensor(first), torch.tensor([w + [0.0] * (taps - len(w)) for w in rows], dtype=torch.float32)


def _resize_axis(t: torch.Tensor, dim: int, dst: int, area: bool) -> torch.Tensor:
    first, weights = _area_taps(t.shape[dim], dst, area)
    shape = [1] * t.dim()
    shape[dim] = dst
    out = None
    for k in range(weights.shape[1]):  # taps in source order, as OpenCV sums them
        term = t.index_select(dim, (first + k).clamp_max(t.shape[dim] - 1)) * weights[:, k].view(shape)
        out = term if out is None else out + term
    return out


def _precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float, device: torch.device) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    fh = torch.outer(torch.arange(height, device=device, dtype=torch.float32), freqs[::2])[:, None, :].expand(height, width, -1)
    fw = torch.outer(torch.arange(width, device=device, dtype=torch.float32), freqs[1::2])[None, :, :].expand(height, width, -1)
    freqs_2d = torch.cat([fh, fw], dim=-1)
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def _apply_rotary_2d(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = freqs_cis[None, :, None, :]
    return (
        torch.view_as_real(torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2)) * freqs).flatten(-2).to(xq.dtype),
        torch.view_as_real(torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2)) * freqs).flatten(-2).to(xk.dtype),
    )


class _PixtralBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float = 1e-5):
        super().__init__()
        self.num_heads, self.head_dim, self.eps = num_heads, hidden_size // num_heads, eps
        for name, shape, init in (
            ("attention_norm", (hidden_size,), torch.ones), ("ffn_norm", (hidden_size,), torch.ones),
            ("wq", (hidden_size, hidden_size), torch.empty), ("wk", (hidden_size, hidden_size), torch.empty),
            ("wv", (hidden_size, hidden_size), torch.empty), ("wo", (hidden_size, hidden_size), torch.empty),
            ("w1", (intermediate_size, hidden_size), torch.empty), ("w2", (hidden_size, intermediate_size), torch.empty),
            ("w3", (intermediate_size, hidden_size), torch.empty),
        ):
            setattr(self, name, nn.Parameter(init(shape, dtype=torch.bfloat16), requires_grad=False))

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        h_in = rms_norm(x, self.attention_norm, eps=self.eps)
        n = h_in.shape[0]
        q, k, v = (F.linear(h_in, w).view(1, n, self.num_heads, self.head_dim) for w in (self.wq, self.wk, self.wv))
        q, k = _apply_rotary_2d(q, k, freqs_cis)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False).transpose(1, 2).reshape(n, -1)
        x = x + F.linear(attn, self.wo)
        f_in = rms_norm(x, self.ffn_norm, eps=self.eps)
        return x + F.linear(F.silu(F.linear(f_in, self.w1)) * F.linear(f_in, self.w3), self.w2)


class PixtralVision(nn.Module):
    """Pixtral ViT + spatial patch merger + GELU-tanh language adapter."""

    image_token, image_start, image_break, image_end, marker = IMAGE_TOKEN, None, IMAGE_BREAK, IMAGE_END, MARKER
    mrope, identity, workspace_bytes = False, IDENTITY, ENCODE_BYTES

    def __init__(self, lm_hidden_size: int, hidden_size: int = 2048, num_layers: int = 30, num_heads: int = 16,
                 intermediate_size: int = 6144, patch_size: int = 14, spatial_merge_size: int = 2,
                 max_image_size: int = 1540, rope_theta: float = 10000.0, eps: float = 1e-5):
        super().__init__()
        self.lm_hidden_size, self.hidden_size, self.num_heads, self.head_dim = lm_hidden_size, hidden_size, num_heads, hidden_size // num_heads
        self.patch_size, self.spatial_merge_size, self.max_image_size, self.rope_theta, self.eps = patch_size, spatial_merge_size, max_image_size, rope_theta, eps
        self.patch_conv = nn.Parameter(torch.empty((hidden_size, 3, patch_size, patch_size), dtype=torch.bfloat16), requires_grad=False)
        self.ln_pre = nn.Parameter(torch.ones((hidden_size,), dtype=torch.bfloat16), requires_grad=False)
        self.layers = nn.ModuleList([_PixtralBlock(hidden_size, num_heads, intermediate_size, eps=eps) for _ in range(num_layers)])
        self.pre_mm_projector_norm = nn.Parameter(torch.ones((hidden_size,), dtype=torch.bfloat16), requires_grad=False)
        self.merging_layer = nn.Parameter(torch.empty((hidden_size, hidden_size * spatial_merge_size**2), dtype=torch.bfloat16), requires_grad=False)
        self.adapter_in = nn.Parameter(torch.empty((lm_hidden_size, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.adapter_out = nn.Parameter(torch.empty((lm_hidden_size, lm_hidden_size), dtype=torch.bfloat16), requires_grad=False)

    def grid(self, width: int, height: int) -> tuple[int, int]:
        h_p, w_p = _target_size(width, height, self.max_image_size, self.patch_size, self.spatial_merge_size)
        return h_p // self.spatial_merge_size, w_p // self.spatial_merge_size

    def tokens(self, width: int, height: int) -> int:
        rows, cols = self.grid(width, height)
        return rows * cols

    def preprocess(self, rgb: np.ndarray) -> torch.Tensor:
        h_p, w_p = _target_size(rgb.shape[1], rgb.shape[0], self.max_image_size, self.patch_size, self.spatial_merge_size)
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(torch.float32)
        (h, w), (oh, ow) = t.shape[-2:], (h_p * self.patch_size, w_p * self.patch_size)
        if (h, w) != (oh, ow):  # mistral_common resizes with cv2.INTER_AREA: across the row first, then down
            area = h >= oh and w >= ow
            t = _resize_axis(_resize_axis(t, 2, ow, area), 1, oh, area)
        mean = torch.tensor(NORM_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(NORM_STD, dtype=torch.float32).view(3, 1, 1)
        return ((t / 255.0 - mean) / std).to(torch.bfloat16)

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        dev = self.patch_conv.device
        patches = F.conv2d(pixels.unsqueeze(0).to(device=dev, dtype=torch.bfloat16), self.patch_conv, stride=self.patch_size)
        _, c, h_p, w_p = patches.shape
        x_seq = rms_norm(patches.squeeze(0).permute(1, 2, 0).reshape(h_p * w_p, c), self.ln_pre, eps=self.eps)
        freqs = _precompute_freqs_cis_2d(self.head_dim, h_p, w_p, self.rope_theta, dev).reshape(h_p * w_p, -1)
        for layer in self.layers:
            x_seq = layer(x_seq, freqs)
        x_seq = rms_norm(x_seq, self.pre_mm_projector_norm, eps=self.eps)
        m = self.spatial_merge_size
        merged = F.linear(x_seq.view(h_p // m, m, w_p // m, m, c).permute(0, 2, 4, 1, 3).reshape((h_p // m) * (w_p // m), c * m * m), self.merging_layer)
        return F.linear(F.gelu(F.linear(merged, self.adapter_in), approximate="tanh"), self.adapter_out)
