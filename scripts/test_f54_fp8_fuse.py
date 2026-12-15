import json
import os
import sys
from pathlib import Path

os.environ.setdefault('HIBANA_TRUNK_TC_ROWS', '16')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from hibana.model.draft_linear import DraftFp8Linear
from hibana.model.parallel_draft import ParallelDraftModel


def closeness(a, b):
    aa = a.float().reshape(-1)
    bb = b.float().reshape(-1)
    return {
        'max_abs': float((aa - bb).abs().max().item()),
        'cosine': float(F.cosine_similarity(aa, bb, dim=0, eps=1e-12).item()),
        'nan': int(torch.isnan(a).sum().item() + torch.isnan(b).sum().item()),
    }


def require(name, stat):
    assert stat['nan'] == 0, (name, stat)
    assert stat['max_abs'] < 0.05, (name, stat)
    assert stat['cosine'] > 0.99999, (name, stat)


def make_model():
    torch.manual_seed(7101)
    device = torch.device('cuda')
    m = ParallelDraftModel.__new__(ParallelDraftModel)
    m.precision = 'fp8'
    m.fp8_weights = {}
    m.weights = {}
    m.layers = 5
    m.hidden = 256
    m.heads = 4
    m.kv_heads = 2
    m.head_dim = 128
    m.device = device
    for layer in range(m.layers):
        p = f'layers.{layer}.self_attn.'
        m.fp8_weights[p + 'q_proj.weight'] = DraftFp8Linear.from_bf16(
            torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.04)
        m.fp8_weights[p + 'kv'] = DraftFp8Linear.from_bf16(
            torch.randn(512, 256, device=device, dtype=torch.bfloat16) * 0.04)
        m.weights[p + 'k_norm.weight'] = (1.0 + 0.01 * torch.randn(128, device=device)).to(torch.bfloat16)
    inv = torch.arange(0, 128, 2, device=device, dtype=torch.float32) / 128.0
    angles = torch.arange(4096, device=device, dtype=torch.float32)[:, None] * inv[None]
    m.cos = angles.cos()
    m.sin = angles.sin()
    return m


def make_caches(m, count):
    return [(torch.zeros(count + 3, 1, m.kv_heads, m.head_dim, device='cuda', dtype=torch.bfloat16),
             torch.zeros(count + 3, 1, m.kv_heads, m.head_dim, device='cuda', dtype=torch.bfloat16))
            for _ in range(m.layers)]


def cache_rows(caches, rows):
    keys = torch.stack([pair[0][:rows, 0] for pair in caches])
    values = torch.stack([pair[1][:rows, 0] for pair in caches])
    return keys, values


def check_context(m, rows):
    hidden = torch.randn(rows, m.hidden, device='cuda', dtype=torch.bfloat16) * 0.2
    positions = torch.arange(rows, device='cuda', dtype=torch.int64) + 17
    pages = torch.arange(rows, device='cuda', dtype=torch.int32)

    os.environ['HIBANA_DRAFT_FP8_FUSE'] = '0'
    os.environ['HIBANA_DRAFT_FUSE'] = '0'
    reference = make_caches(m, rows)
    m.context_kv(hidden, positions, reference, pages)

    os.environ['HIBANA_DRAFT_FP8_FUSE'] = '1'
    os.environ['HIBANA_DRAFT_FUSE'] = '1'
    fused = make_caches(m, rows)
    m.context_kv(hidden, positions, fused, pages)
    torch.cuda.synchronize()

    rk, rv = cache_rows(reference, rows)
    fk, fv = cache_rows(fused, rows)
    return {'k': closeness(fk, rk), 'v': closeness(fv, rv)}


def main():
    assert torch.cuda.is_available()
    m = make_model()
    results = {}

    os.environ['HIBANA_DRAFT_FP8_FUSE'] = '1'
    x = torch.randn(8, m.hidden, device='cuda', dtype=torch.bfloat16) * 0.2
    fused = m._fp8_qkv_fused(0)
    assert fused is not None
    w_cat, scales, q_width, kv_width = fused
    from hibana.kernels import inkling
    out = inkling.qkv(x, w_cat, first=q_width, scales=scales)
    q_ref = m.fp8_weights['layers.0.self_attn.q_proj.weight'](x)
    kv_ref = m.fp8_weights['layers.0.self_attn.kv'](x)
    results['qkv_q'] = closeness(out[:, :q_width], q_ref)
    results['qkv_kv'] = closeness(out[:, q_width:], kv_ref)
    require('qkv_q', results['qkv_q'])
    require('qkv_kv', results['qkv_kv'])

    results['context_rows8'] = check_context(m, 8)
    require('context_rows8_k', results['context_rows8']['k'])
    require('context_rows8_v', results['context_rows8']['v'])
    results['context_rows4'] = check_context(m, 4)
    require('context_rows4_k', results['context_rows4']['k'])
    require('context_rows4_v', results['context_rows4']['v'])

    gate_up = torch.randn(3, 2, 1024, device='cuda', dtype=torch.bfloat16) * 0.7
    from hibana.kernels.flashnext_fast import silu_mul_split_bf16
    got = silu_mul_split_bf16(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    want = F.silu(gate) * up
    torch.cuda.synchronize()
    results['silu'] = closeness(got, want)
    require('silu', results['silu'])

    print(json.dumps(results, indent=2, sort_keys=True))
    print('f54 fp8 fusion unit test: pass')


if __name__ == '__main__':
    main()
