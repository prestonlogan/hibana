"""Pixtral vision encoder for NemoChonk-Nano (30-layer ViT, 2D RoPE, 2x2 patch merger, tanh-GELU adapter).

Implements `hibana.engine.contracts.VisionEncoder`. Pixtral places `[IMG_BREAK]` (12) between rows of merged
`[IMG]` (10) patches and `[IMG_END]` (13) at the end (no image_start token). We return one contiguous span of
`nrows * ncols + (nrows - 1)` embeddings where each break position carries `tok_embeddings[12]`, followed by
`image_end = 13`, so Hibana's media pipeline, radix prefix cache, and SSD tier work unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

VISION_BYTES = 3_400_000_000  # ~3.34 GB resident BF16 weights

# Standard Mistral Pixtral normalization (CLIP mean/std)
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def _precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float, device: torch.device) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    h = torch.arange(height, device=device, dtype=torch.float32)
    w = torch.arange(width, device=device, dtype=torch.float32)
    freqs_h = torch.outer(h, freqs[::2])
    freqs_w = torch.outer(w, freqs[1::2])
    freqs_2d = torch.cat([
        freqs_h[:, None, :].expand(height, width, -1),
        freqs_w[None, :, :].expand(height, width, -1),
    ], dim=-1)
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)  # complex64 [H, W, dim/2]


def _apply_rotary_2d(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [N, heads, head_dim]; freqs_cis: complex64 [N, head_dim/2]
    f = freqs_cis.unsqueeze(1)
    qc = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    kc = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    qo = torch.view_as_real(qc * f).flatten(-2).to(q.dtype)
    ko = torch.view_as_real(kc * f).flatten(-2).to(k.dtype)
    return qo, ko


def _pixtral_target_hw(width: int, height: int, patch_size: int, max_size: int, merge: int) -> tuple[int, int, int, int]:
    """Exact Mistral Pixtral resize rule: fit inside max_size x max_size preserving aspect, round up to patch*merge."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    ratio = max(height / max_size, width / max_size)
    if ratio > 1.0:
        new_h = int(math.floor(height / ratio))
        new_w = int(math.floor(width / ratio))
    else:
        new_h, new_w = height, width
    unit = patch_size * merge
    n_h = max(1, math.ceil(new_h / unit))
    n_w = max(1, math.ceil(new_w / unit))
    return n_h * unit, n_w * unit, n_h, n_w


class _VitBlock:
    def __init__(self, w, prefix: str, device: torch.device, num_heads: int, head_dim: int):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_norm = w.get(f"{prefix}.attention_norm.weight").to(device).contiguous()
        self.ffn_norm = w.get(f"{prefix}.ffn_norm.weight").to(device).contiguous()
        self.qkv = torch.cat([
            w.get(f"{prefix}.attention.wq.weight"),
            w.get(f"{prefix}.attention.wk.weight"),
            w.get(f"{prefix}.attention.wv.weight"),
        ], dim=0).to(device).contiguous()
        self.wo = w.get(f"{prefix}.attention.wo.weight").to(device).contiguous()
        self.w13 = torch.cat([
            w.get(f"{prefix}.feed_forward.w1.weight"),
            w.get(f"{prefix}.feed_forward.w3.weight"),
        ], dim=0).to(device).contiguous()
        self.w2 = w.get(f"{prefix}.feed_forward.w2.weight").to(device).contiguous()

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        n, d = x.shape
        h = _rms_norm(x, self.attn_norm)
        qkv = F.linear(h, self.qkv)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(n, self.num_heads, self.head_dim)
        k = k.view(n, self.num_heads, self.head_dim)
        v = v.view(n, self.num_heads, self.head_dim)
        q, k = _apply_rotary_2d(q, k, freqs_cis)
        # SDPA expects [B, H, N, D]
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=False,
        ).squeeze(0).transpose(0, 1).reshape(n, d)
        x = x + F.linear(attn, self.wo)
        h2 = _rms_norm(x, self.ffn_norm)
        g, u = F.linear(h2, self.w13).chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, self.w2)


class NemochonkVision:
    """Pixtral vision tower + patch merger + adapter implementing VisionEncoder."""

    marker = "[IMG]"
    mrope = False
    identity = b"nemochonk-pixtral-v1"
    workspace_bytes = 256 * 2**20

    def __init__(self, w, cfg: dict, tok_embeddings: torch.Tensor, device: torch.device):
        vc = cfg["vision_encoder"]
        self.device = device
        self.image_token = int(vc["image_token_id"])  # 10
        self.image_break = int(vc["image_break_token_id"])  # 12
        self.image_end = int(vc["image_end_token_id"])  # 13
        self.image_start = None  # Pixtral has no image_start token
        self.patch_size = int(vc["patch_size"])  # 14
        self.max_image_size = int(vc["max_image_size"])  # 1540
        self.merge = int(vc["spatial_merge_size"])  # 2
        self.hidden = int(vc["hidden_size"])  # 2048
        self.num_heads = int(vc["num_attention_heads"])  # 16
        self.head_dim = self.hidden // self.num_heads  # 128
        self.gelu_approx = "tanh" if vc.get("projector_gelu_tanh_approximate", True) else "none"
        self.break_embed = tok_embeddings[self.image_break].detach().clone()  # [3072] bf16

        self.patch_conv = w.get("vision_encoder.patch_conv.weight").to(device).contiguous()  # [2048, 3, 14, 14]
        self.ln_pre = w.get("vision_encoder.ln_pre.weight").to(device).contiguous()
        self.blocks = [
            _VitBlock(w, f"vision_encoder.transformer.layers.{i}", device, self.num_heads, self.head_dim)
            for i in range(int(vc["num_hidden_layers"]))
        ]
        self.pre_mm_norm = w.get("pre_mm_projector_norm.weight").to(device).contiguous()
        self.patch_merger = w.get("patch_merger.merging_layer.weight").to(device).contiguous()  # [2048, 8192]
        self.adapter_in = w.get("vision_language_adapter.w_in.weight").to(device).contiguous()  # [3072, 2048]
        self.adapter_out = w.get("vision_language_adapter.w_out.weight").to(device).contiguous()  # [3072, 3072]
        max_side = self.max_image_size // self.patch_size
        self.freqs_cis = _precompute_freqs_cis_2d(self.head_dim, max_side, max_side, float(vc["rope_theta"]), device)

    def grid(self, width: int, height: int) -> tuple[int, int]:
        _, _, n_h, n_w = _pixtral_target_hw(width, height, self.patch_size, self.max_image_size, self.merge)
        return (n_h, n_w)

    def tokens(self, width: int, height: int) -> int:
        n_h, n_w = self.grid(width, height)
        # nrows * ncols image tokens + (nrows - 1) [IMG_BREAK] tokens; [IMG_END] is appended by api/media.py
        return n_h * n_w + (n_h - 1)

    def preprocess(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        th, tw, n_h, n_w = _pixtral_target_hw(w, h, self.patch_size, self.max_image_size, self.merge)
        img = Image.fromarray(rgb, mode="RGB").resize((tw, th), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        chw = (chw - _MEAN) / _STD
        return (np.ascontiguousarray(chw), n_h, n_w)

    @torch.inference_mode()
    def encode(self, pixels) -> torch.Tensor:
        chw_np, n_h, n_w = pixels
        p = self.patch_size
        m = self.merge
        img = torch.from_numpy(chw_np).to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)  # [1, 3, H, W]
        feats = F.conv2d(img, self.patch_conv, stride=p)  # [1, 2048, ph, pw]
        ph, pw = feats.shape[2], feats.shape[3]
        x = feats.squeeze(0).permute(1, 2, 0).reshape(ph * pw, self.hidden)
        x = _rms_norm(x, self.ln_pre)

        pos_h = torch.arange(ph, device=self.device).unsqueeze(1).expand(ph, pw).reshape(-1)
        pos_w = torch.arange(pw, device=self.device).unsqueeze(0).expand(ph, pw).reshape(-1)
        freqs = self.freqs_cis[pos_h, pos_w]
        for blk in self.blocks:
            x = blk.forward(x, freqs)

        x = _rms_norm(x, self.pre_mm_norm)
        # Spatial merge: [ph, pw, D] -> [n_h, m, n_w, m, D] -> [n_h, n_w, m*m*D]
        x = x.view(n_h, m, n_w, m, self.hidden).permute(0, 2, 4, 1, 3).reshape(n_h * n_w, self.hidden * m * m)
        x = F.linear(x, self.patch_merger)
        x = F.linear(F.gelu(F.linear(x, self.adapter_in), approximate=self.gelu_approx), self.adapter_out)  # [n_h*n_w, 3072]

        if n_h == 1:
            return x
        # Interleave [IMG_BREAK] embedding between rows
        rows = x.view(n_h, n_w, -1)
        brk = self.break_embed.view(1, 1, -1).expand(n_h, 1, -1)
        with_brk = torch.cat([rows, brk], dim=1).reshape(n_h * (n_w + 1), -1)
        return with_brk[:-1].contiguous()
