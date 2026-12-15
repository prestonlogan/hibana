# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen DFlash2 backbone, without Transformers or SGLang.

Model equations and checkpoint names follow the publishers' draft models and
the Apache-2.0 SGLang implementation (see THIRD_PARTY_NOTICES.md). The five
target features feed context K/V directly; only the short noise block traverses
the draft layers. Attention planning and cache ownership stay in the adapter.
"""
import json
import os
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open


def rms_reference(x, weight, eps=1e-6):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def rms(x, weight, eps=1e-6):
    if x.is_cuda and x.dtype == weight.dtype == torch.bfloat16:
        from hibana.kernels.draft_norm import rms_bf16
        return rms_bf16(x, weight, eps)
    return rms_reference(x, weight, eps)


def frequencies(cfg, capacity, device):
    rope = cfg['rope_parameters']
    dim, base = cfg['head_dim'], rope['rope_theta']
    inv = 1 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    magnitude = 1.
    if rope['rope_type'] == 'yarn':
        factor, original = rope['factor'], rope['original_max_position_embeddings']
        correction = lambda rotations: dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(0, math.floor(correction(rope['beta_fast'])))
        high = min(dim - 1, math.ceil(correction(rope['beta_slow'])))
        ramp = ((torch.arange(dim // 2, device=device) - low) / max(high - low, .001)).clamp(0, 1)
        inv = inv / factor * ramp + inv * (1 - ramp)
        magnitude = .1 * math.log(factor) + 1 if factor > 1 else 1
    elif rope['rope_type'] != 'default':
        raise ValueError('unsupported draft RoPE')
    angles = torch.arange(capacity, device=device, dtype=torch.float32)[:, None] * inv[None]
    return angles.cos() * magnitude, angles.sin() * magnitude


def rotate_reference(x, positions, cos, sin):
    # HF computes rotations with cos/sin cast to the activation dtype.
    c, s = cos[positions].to(x.dtype)[:, None], sin[positions].to(x.dtype)[:, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def rotate(x, positions, cos, sin):
    if x.is_cuda and x.dtype == torch.bfloat16:
        from hibana.kernels.draft_rope import rotate_bf16
        return rotate_bf16(x, positions, cos, sin)
    return rotate_reference(x, positions, cos, sin)


def rotate_and_cache(k, v, positions, cos, sin, caches, pages):
    if k.is_cuda and k.dtype == v.dtype == torch.bfloat16:
        from hibana.kernels.draft_rope import rotate_bf16
        rotate_bf16(k, positions, cos, sin, values=v, caches=caches, pages=pages)
    else:
        caches[0][pages, 0] = rotate_reference(k, positions, cos, sin)
        caches[1][pages, 0] = v


def convolve_reference(x, coefficients, base):
    """Block-local two-tap convolution; the anchor's predecessor is zero."""
    batch, steps, hidden = x.shape
    grouped = x.view(batch, steps, hidden // 16, 16)
    previous = F.pad(grouped[:, :-1], (0, 0, 0, 0, 1, 0))
    output = torch.zeros_like(grouped)
    for tap, values in enumerate((grouped, previous)):
        output = output + base[tap].view(1, 1, hidden // 16, 16) * values
        output = torch.addcmul(output, coefficients[:, :, tap, :, None], values)
    return output.flatten(-2)


def convolve(x, coefficients, base):
    if x.is_cuda and x.dtype == coefficients.dtype == base.dtype == torch.bfloat16:
        from hibana.kernels.draft_conv import convolve_bf16
        return convolve_bf16(x, coefficients, base)
    return convolve_reference(x, coefficients, base)


class ParallelDraftModel:
    final_norm = False  # the last tap is the target's final norm
    unary_softcap = score_softcap = None

    def __init__(self, snapshot, target, max_context, *, precision='bf16'):
        if precision not in ('bf16', 'fp8'):
            raise ValueError('unsupported draft precision')
        self.precision, self.fp8_weights = precision, {}
        self.cfg = json.loads((snapshot / 'config.json').read_text())
        self.source = str(snapshot)  # identifies a non-pinned checkpoint in cache identities
        cfg = self.cfg
        self.kind = cfg['architectures'][0]
        if self.kind != 'DFlash2DraftModel':
            raise ValueError('unsupported draft architecture')
        # The geometry is the checkpoint's: hidden width, heads, KV heads, head size and layers.
        self.hidden, self.heads, self.kv_heads, self.head_dim = (cfg['hidden_size'], cfg['num_attention_heads'],
                                                                 cfg['num_key_value_heads'], cfg['head_dim'])
        self.layers = cfg['num_hidden_layers']
        if self.hidden != target.embed.shape[1]:
            raise ValueError(f"the draft's hidden width {self.hidden} is not the target's embedding width {target.embed.shape[1]} (the draft reads the target's embeddings)")
        self.target, self.device = target, target.device
        from hibana.proposers.draft_head import TargetHead
        self.draft_head = TargetHead(lambda x: self.target.head_logits(x))  # the vocabulary projection the selector reads; resolved per call
        taps = tuple(cfg['dflash_config']['target_layer_ids'])
        # A last tap one past the target's layers is its final norm (Inkling's drafters), which the target computes anyway
        layers = getattr(getattr(target, 'target', None), 'num_layers', None)
        self.final_norm = layers is not None and taps[-1] == layers
        self.features = taps[:-1] if self.final_norm else taps
        self.mask_token = cfg['dflash_config']['mask_token_id']
        # The selector's softcap: on the head's logits (the default), or on its scores after the predecessor correction
        softcap = cfg['dflash_config'].get('final_logit_softcapping')
        mode = cfg['dflash_config'].get('selector_softcap_mode', 'before_correction')
        if mode not in ('before_correction', 'after_correction'):
            raise ValueError(f'unsupported selector softcap mode {mode!r}')
        self.unary_softcap, self.score_softcap = (softcap, None) if mode == 'before_correction' else (None, softcap)
        self.window = cfg['sliding_window']
        self.cos, self.sin = frequencies(cfg, max_context + 32, self.device)
        self.weights = {name: weight.to(self.device) for name, weight in self.read_weights(snapshot, cfg).items()}
        if precision == 'fp8':
            from hibana.model.draft_linear import DraftFp8Linear
            for name in list(self.weights):
                if self.is_fp8_name(name):
                    self.fp8_weights[name] = DraftFp8Linear.from_bf16(self.weights.pop(name))
            from hibana.kernels import w3
            if w3.enabled() and getattr(target, "precision", None) == "fp8" and getattr(getattr(target, "lm_head", None), "w3", None) is not None:  # the 3-bit decode copies cover the FP8 draft as well
                w3.attach_draft(self)

    @staticmethod
    def is_fp8_name(name):
        return name == 'fc.weight' or name.endswith(('self_attn.q_proj.weight', 'self_attn.kv', 'self_attn.o_proj.weight', 'mlp.gate_up', 'mlp.down_proj.weight'))

    @staticmethod
    def read_weights(snapshot, cfg):
        """The checkpoint's tensors on the CPU with the serving fusion applied (k|v, gate|up)."""
        with safe_open(str(snapshot / 'model.safetensors'), framework='pt', device='cpu') as source:
            # clone() reads the mmap view into RAM first: copying the view to the
            # device page-faults the file through DMA staging at ~200 MB/s on GB10
            # (19 s for this draft); memcpy plus a device copy takes about a second.
            weights = {key: source.get_tensor(key).clone() for key in source.keys()}
        for layer in range(cfg['num_hidden_layers']):
            prefix = f'layers.{layer}.'
            for output, members in [('self_attn.kv', ('self_attn.k_proj.weight', 'self_attn.v_proj.weight')),
                                    ('mlp.gate_up', ('mlp.gate_proj.weight', 'mlp.up_proj.weight'))]:
                weights[prefix + output] = torch.cat([weights.pop(prefix + name) for name in members])
        return weights

    def _bf16_linear(self, x, weight):
        flat = x.reshape(-1, x.shape[-1])
        rows = flat.shape[0]
        from hibana.engine.config import current
        if (current().trunk_tc_rows >= rows > 4 and flat.dtype == torch.bfloat16 and flat.is_cuda
                and flat.shape[1] % 256 == 0 and weight.shape[0] % 16 == 0):
            from hibana.kernels import inkling
            return inkling.qkv(flat.contiguous(), weight).reshape(*x.shape[:-1], weight.shape[0])
        return x @ weight.T

    def _linear(self, x, name):
        if name in self.fp8_weights:
            return self.fp8_weights[name](x)
        return self._bf16_linear(x, self.weights[name])

    @property
    def bytes(self):
        return (sum(t.numel() * t.element_size() for t in (*self.weights.values(), self.cos, self.sin))
                + sum(w.bytes for w in self.fp8_weights.values()))

    @property
    def feature_width(self) -> int:
        """The width of each tapped target layer's rows: what `fc` projects, per tap."""
        w = self.fp8_weights['fc.weight'] if 'fc.weight' in self.fp8_weights else self.weights['fc.weight']
        k = w.in_features if hasattr(w, 'in_features') else w.shape[1]
        return k // (len(self.features) + self.final_norm)

    def project_features(self, features, norm=None):
        """The target's rows at the draft's taps ({layer: [N, W]}, and its final norm [N, W] when the draft taps it)
        -> the draft's context rows [N, hidden]."""
        joined = torch.cat([features[i] for i in self.features] + ([norm] if self.final_norm else []), dim=-1)
        projected = self._linear(joined, 'fc.weight')
        if os.environ.get('HIBANA_DRAFT_FUSE') == '1' and projected.is_cuda and projected.dtype == torch.bfloat16:
            from hibana.kernels.draft_norm import rms_bf16_fast
            return rms_bf16_fast(projected, self.weights['hidden_norm.weight'])
        return rms(projected, self.weights['hidden_norm.weight'])

    def _kv_batch(self):
        """HIBANA_DRAFT_KV_BATCH=1: every layer's packed NVFP4 k|v weight concatenated along N with one global scale
        per 16-row tile, so the context rows' K/V projections are one launch (each tile's arithmetic is the separate
        launch's: the same bits). None when a layer's projection is not packed NVFP4."""
        if getattr(self, '_kv_cat', False) is False:
            self._kv_cat = None
            names = [f'layers.{layer}.self_attn.kv' for layer in range(self.layers)]
            lins = [self.fp8_weights.get(n) for n in names]
            if os.environ.get('HIBANA_DRAFT_KV_BATCH') == '1' and all(l is not None and l.nvfp4 is not None and getattr(l, 'w3', None) is None for l in lins):
                widths = [l.nvfp4[3] for l in lins]
                if len(set(widths)) == 1 and widths[0] % 16 == 0:
                    tiles = torch.cat([l.nvfp4[2].float().reshape(1).expand(w // 16) for l, w in zip(lins, widths)])
                    self._kv_cat = (torch.cat([l.nvfp4[0].view(-1) for l in lins]),
                                    torch.cat([l.nvfp4[1].view(-1) for l in lins]),
                                    tiles.contiguous(), widths[0], sum(widths))
        return self._kv_cat

    def _fp8_qkv_fused(self, layer):
        """HIBANA_DRAFT_FP8_FUSE: one FP8 tensor-core projection for a layer's q and packed k|v weights."""
        if os.environ.get('HIBANA_DRAFT_FP8_FUSE', '0') != '1':
            return None
        cache = getattr(self, '_fp8_qkv_cat', None)
        if cache is None:
            cache = {}
            self._fp8_qkv_cat = cache
        if layer in cache:
            return cache[layer]
        p = f'layers.{layer}.self_attn.'
        q_lin = self.fp8_weights.get(p + 'q_proj.weight')
        kv_lin = self.fp8_weights.get(p + 'kv')
        out = None
        if (q_lin is not None and kv_lin is not None and getattr(q_lin, 'w3', None) is None
                and getattr(kv_lin, 'w3', None) is None and q_lin.nvfp4 is None and kv_lin.nvfp4 is None
                and q_lin.weight.shape[1] == kv_lin.weight.shape[1]):
            q_width, kv_width = q_lin.weight.shape[0], kv_lin.weight.shape[0]
            if q_width % 16 == 0 and kv_width % 16 == 0:
                w_cat = torch.cat([q_lin.weight, kv_lin.weight], dim=0).contiguous()
                scales = torch.cat([q_lin.scale.float().reshape(1), kv_lin.scale.float().reshape(1)]).contiguous()
                out = (w_cat, scales, q_width, kv_width)
        cache[layer] = out
        return out

    def _fp8_kv_batches(self):
        """HIBANA_DRAFT_FP8_FUSE: the five context k|v projections as three plus two stacked FP8 segments."""
        if os.environ.get('HIBANA_DRAFT_FP8_FUSE', '0') != '1' or self.layers != 5:
            return None
        if hasattr(self, '_fp8_kv_cat'):
            return self._fp8_kv_cat
        groups = []
        for members in ((0, 1, 2), (3, 4)):
            lins = [self.fp8_weights.get(f'layers.{layer}.self_attn.kv') for layer in members]
            if not all(lin is not None and lin.nvfp4 is None and getattr(lin, 'w3', None) is None for lin in lins):
                groups = None
                break
            widths = [lin.weight.shape[0] for lin in lins]
            inputs = [lin.weight.shape[1] for lin in lins]
            if len(set(widths)) != 1 or len(set(inputs)) != 1 or widths[0] % 16:
                groups = None
                break
            w_cat = torch.cat([lin.weight for lin in lins], dim=0).contiguous()
            scales = torch.cat([lin.scale.float().reshape(1) for lin in lins]).contiguous()
            groups.append((members, w_cat, scales, widths[0]))
        self._fp8_kv_cat = groups
        return groups

    def _cache_context_kv(self, layer, k, v, positions, cache_pair, pages, *, fused_rope):
        p = f'layers.{layer}.self_attn.'
        keys, values = cache_pair
        k = k.view(-1, self.kv_heads, self.head_dim)
        v = v.view(-1, self.kv_heads, self.head_dim)
        if fused_rope and os.environ.get('HIBANA_DRAFT_FUSE') == '1' and k.is_cuda and k.dtype == torch.bfloat16:
            from hibana.kernels.draft_rope import rms_rotate_bf16
            rms_rotate_bf16(k, self.weights[p + 'k_norm.weight'], positions, self.cos, self.sin,
                            values=v, caches=(keys, values), pages=pages)
        else:
            k = rms(k, self.weights[p + 'k_norm.weight'])
            rotate_and_cache(k, v, positions, self.cos, self.sin, (keys, values), pages)

    def context_kv(self, hidden, positions, caches, pages):
        cat = self._kv_batch()
        flat = hidden.reshape(-1, hidden.shape[-1])
        rows = flat.shape[0]
        fp8_groups = self._fp8_kv_batches()
        if fp8_groups is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and flat.shape[1] % 256 == 0:
            from hibana.engine.config import current
            if 5 <= rows <= current().trunk_tc_rows:
                from hibana.kernels import inkling
                x = flat.contiguous()
                for members, w_cat, scales, width in fp8_groups:
                    second = 2 * width if len(members) == 3 else None
                    out = inkling.qkv(x, w_cat, first=width, second=second, scales=scales)
                    for j, layer in enumerate(members):
                        k, v = out[:, j * width:(j + 1) * width].chunk(2, dim=-1)
                        self._cache_context_kv(layer, k, v, positions, caches[layer], pages, fused_rope=True)
                return
        if cat is not None and 1 <= rows <= 16 and flat.dtype == torch.bfloat16 and flat.is_cuda:
            from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc_tiles
            w_pack, sf_pack, tiles, width, total = cat
            out = nvfp4_w4a16_tc_tiles(flat, w_pack, sf_pack, tiles, total)
            for layer in range(self.layers):
                k, v = out[:, layer * width:(layer + 1) * width].chunk(2, dim=-1)
                self._cache_context_kv(layer, k, v, positions, caches[layer], pages, fused_rope=True)
            return
        fused_rope = self.precision == 'fp8' and os.environ.get('HIBANA_DRAFT_FP8_FUSE') == '1'
        for layer in range(self.layers):
            p = f'layers.{layer}.self_attn.'
            k, v = self._linear(hidden, p + 'kv').chunk(2, dim=-1)
            self._cache_context_kv(layer, k, v, positions, caches[layer], pages, fused_rope=fused_rope)

    def _prepare_conv(self, hidden, name):
        coefficients = self._bf16_linear(hidden, self.weights[name + '.kernel_projection.weight']).view(*hidden.shape[:-1], 2, 2, self.hidden // 16)
        return convolve(hidden, coefficients[:, :, 0], self.weights[name + '.base_kernel'][0]), coefficients[:, :, 1]

    def _finish_conv(self, hidden, coefficients, name):
        return convolve(hidden, coefficients, self.weights[name + '.base_kernel'][1])

    def embed(self, tokens):
        """The block's inputs: the target's own token embedding (Inkling's applies its embedding norm)."""
        if hasattr(self.target, 'embed_ids'):
            return self.target.embed_ids(tokens.reshape(-1)).view(*tokens.shape, -1)
        return F.embedding(tokens, self.target.embed)

    def attend(self, query, cache, attention, layer):
        return attention.run(query, cache)

    def forward(self, tokens, positions, pages, caches, attention, *, start=0, stop=None, hidden=None):
        """Static noise-block forward. attention is a planned FlashInfer wrapper. `start`/`stop` run layers
        [start, stop) only, from `hidden` (the residual stream after layer start - 1) when start > 0; a run that stops
        before the last layer returns that stream without the final norm (the draft graphs split here, same kernels)."""
        batch, steps = tokens.shape
        stop = self.layers if stop is None else stop
        if start == 0:
            hidden = self.embed(tokens)
        fuse = os.environ.get('HIBANA_DRAFT_FUSE') == '1' and self.hidden == 2048
        x = None
        for layer in range(start, stop):
            p = f'layers.{layer}.'
            if x is None:
                x = rms(hidden, self.weights[p + 'input_layernorm.weight'])
            residual = hidden
            x, coefficients = self._prepare_conv(x, p + 'attention_conv')
            flat = x.view(-1, self.hidden)
            fused_qkv = self._fp8_qkv_fused(layer)
            if fused_qkv is not None and flat.is_cuda and flat.dtype == torch.bfloat16 and flat.shape[1] % 256 == 0:
                from hibana.engine.config import current
                if 5 <= flat.shape[0] <= current().trunk_tc_rows:
                    from hibana.kernels import inkling
                    w_cat, scales, q_width, kv_width = fused_qkv
                    projected_qkv = inkling.qkv(flat.contiguous(), w_cat, first=q_width, scales=scales)
                    q = projected_qkv[:, :q_width].view(-1, self.heads, self.head_dim)
                    k, v = projected_qkv[:, q_width:].chunk(2, dim=-1)
                else:
                    q = self._linear(flat, p + 'self_attn.q_proj.weight').view(-1, self.heads, self.head_dim)
                    k, v = self._linear(flat, p + 'self_attn.kv').chunk(2, dim=-1)
            else:
                q = self._linear(flat, p + 'self_attn.q_proj.weight').view(-1, self.heads, self.head_dim)
                k, v = self._linear(flat, p + 'self_attn.kv').chunk(2, dim=-1)
            k = k.view(-1, self.kv_heads, self.head_dim)
            v = v.view(-1, self.kv_heads, self.head_dim)
            if fuse and q.is_cuda and q.dtype == torch.bfloat16:
                from hibana.kernels.draft_rope import rms_rotate_bf16
                q = rms_rotate_bf16(q, self.weights[p + 'self_attn.q_norm.weight'], positions, self.cos, self.sin)
                rms_rotate_bf16(k, self.weights[p + 'self_attn.k_norm.weight'], positions, self.cos, self.sin,
                                values=v, caches=caches[layer], pages=pages)
            else:
                q = rms(q, self.weights[p + 'self_attn.q_norm.weight'])
                k = rms(k, self.weights[p + 'self_attn.k_norm.weight'])
                q = rotate(q, positions, self.cos, self.sin)
                rotate_and_cache(k, v, positions, self.cos, self.sin, caches[layer], pages)
            attended = self.attend(q, caches[layer], attention, layer).reshape(batch, steps, self.heads * self.head_dim)
            projected = self._linear(attended, p + 'self_attn.o_proj.weight')
            if fuse and projected.is_cuda and projected.dtype == torch.bfloat16:
                from hibana.kernels.draft_conv import convolve_add_rms_bf16
                hidden, x = convolve_add_rms_bf16(projected, coefficients, self.weights[p + 'attention_conv.base_kernel'][1],
                                                  residual, self.weights[p + 'post_attention_layernorm.weight'])
            else:
                hidden = residual + self._finish_conv(projected, coefficients, p + 'attention_conv')
                x = rms(hidden, self.weights[p + 'post_attention_layernorm.weight'])
            residual = hidden
            x, coefficients = self._prepare_conv(x, p + 'mlp_conv')
            gate_up = self._linear(x, p + 'mlp.gate_up')
            if (os.environ.get('HIBANA_DRAFT_FP8_FUSE') == '1' and self.fp8_weights
                    and gate_up.is_cuda and gate_up.dtype == torch.bfloat16):
                from hibana.kernels.flashnext_fast import silu_mul_split_bf16
                activated = silu_mul_split_bf16(gate_up)
            else:
                gate, up = gate_up.chunk(2, dim=-1)
                activated = F.silu(gate) * up
            x = self._linear(activated, p + 'mlp.down_proj.weight')
            continuing = layer + 1 < stop
            completing = stop == self.layers and layer == self.layers - 1
            if fuse and (continuing or completing) and x.is_cuda and x.dtype == torch.bfloat16:
                if continuing:
                    norm_weight = self.weights[f'layers.{layer + 1}.input_layernorm.weight']
                else:
                    norm_weight = self.weights['norm.weight']
                from hibana.kernels.draft_conv import convolve_add_rms_bf16
                hidden, x = convolve_add_rms_bf16(x, coefficients, self.weights[p + 'mlp_conv.base_kernel'][1],
                                                  residual, norm_weight)
            else:
                hidden = residual + self._finish_conv(x, coefficients, p + 'mlp_conv')
                x = None
        if stop == self.layers and fuse:
            return x
        if stop < self.layers:
            return hidden
        return rms(hidden, self.weights['norm.weight'])

    def selector(self, hidden, anchor):
        """DFlash2's sparse conditional lattice, including predecessor effects."""
        # Keep the reference top-k until a deterministic fused kernel is gated.
        k = self.cfg['dflash_config']['selector_top_k']
        values, candidates = self.draft_head.topk(hidden.reshape(-1, self.hidden), k)
        values, candidates = values.view(*hidden.shape[:2], k), candidates.view(*hidden.shape[:2], k)
        p = 'candidate_selector.'
        gate = hidden @ self.weights[p + 'hidden_projection.weight'].T
        predecessors = torch.cat([anchor[:, None, None].expand(-1, 1, candidates.shape[-1]), candidates[:, :-1]], dim=1)
        a = self.weights[p + 'predecessor_codebook'][predecessors]
        b = self.weights[p + 'successor_codebook'][candidates]
        unary, score = getattr(self, 'unary_softcap', None), getattr(self, 'score_softcap', None)
        if unary:
            values = torch.tanh(values.float() / unary) * unary
        scores = (a * gate[:, :, None]) @ b.transpose(-1, -2) + values[:, :, None]
        if score:
            scores = torch.tanh(scores.float() / score) * score
        return candidates, scores
