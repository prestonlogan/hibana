"""HIBANA_GDN_FUSED_COMMIT bit-exactness: two verify rounds, reference (verify, commit, verify, commit) vs fused
(verify, defer, verify-with-replay [twice: idempotent], defer, flush). Outputs and final states must be bitwise equal."""
import os
import torch
from hibana.kernels import gdn_verify as gv

torch.manual_seed(0)
dev = "cuda"
L, SLOTS, H, HV, K = 3, 4, 16, 32, 128
B, S = 2, int(os.environ.get("TEST_S", "13"))  # rows (row 1 padded: count 0 on the dummy slot 0), ring steps


def inputs(T):
    q = (torch.randn(1, B * T, H, K, device=dev) * 0.5).bfloat16()
    k = (torch.randn(1, B * T, H, K, device=dev) * 0.5).bfloat16()
    v = (torch.randn(1, B * T, HV, K, device=dev) * 0.5).bfloat16()
    a = torch.randn(B * T, HV, device=dev).bfloat16()
    b = torch.randn(B * T, HV, device=dev).bfloat16()
    return q, k, v, a, b


A_log = [torch.randn(HV, device=dev) * 0.3 for _ in range(L)]
dt_bias = [torch.randn(HV, device=dev).bfloat16() for _ in range(L)]
state0 = torch.randn(L, SLOTS, HV, K, K, device=dev) * 0.05
slots = torch.tensor([2, 0], dtype=torch.int32, device=dev)
scratch = torch.arange(B, dtype=torch.int32, device=dev)
T1, T2 = 5, int(os.environ.get("TEST_T2", "7"))
r1 = [inputs(T1) for _ in range(L)]
r2 = [inputs(T2) for _ in range(L)]
c1 = torch.tensor([3, 0], dtype=torch.int32, device=dev)
c2 = torch.tensor([int(os.environ.get("TEST_C2", "6")), 0], dtype=torch.int32, device=dev)


def run_verify(state, l, x, ring, extra):
    q, k, v, a, b = x
    return gv.verify(A_log[l], dt_bias[l], 1.0, 20.0, q, k, v, a, b, state[l], slots, cache_ring=True,
                     ring_uses_scratch=True, intermediate_state_indices=scratch, replayssm_rawk=ring[0][l],
                     replayssm_rawv=ring[1][l], replayssm_g=ring[2][l], replayssm_beta=ring[3][l], **extra(l))


def rings(halves):
    return (torch.zeros(*halves, L, B, H, S, K, dtype=torch.bfloat16, device=dev),
            torch.zeros(*halves, L, B, HV, S, K, dtype=torch.bfloat16, device=dev),
            torch.zeros(*halves, L, B, HV, S, device=dev), torch.zeros(*halves, L, B, HV, S, device=dev))


# reference
st = state0.clone()
ring = rings(())
o1 = [run_verify(st, l, r1[l], ring, lambda l: {}) for l in range(L)]
gv.commit(st, *ring, slots, c1)
o2 = [run_verify(st, l, r2[l], ring, lambda l: {}) for l in range(L)]
gv.commit(st, *ring, slots, c2)
ref_state = st

# fused
st = state0.clone()
rall = rings((2,))
half0 = tuple(t[0] for t in rall)
halves = [t.stride(0) for t in rall]
applied = torch.zeros(L, B, HV * 2, dtype=torch.int32, device=dev)
epoch = torch.zeros(1, dtype=torch.int32, device=dev)
counts = torch.zeros(B, dtype=torch.int32, device=dev)
fslots = torch.zeros(B, dtype=torch.int32, device=dev)
extra = lambda l: dict(fc_applied=applied[l], fc_epoch=epoch, fc_counts=counts, ring_halves=halves)


def defer(c):
    want = (torch.cat([c, c.new_zeros(B - c.numel())]), torch.cat([slots, slots.new_zeros(B - slots.numel())]), epoch + 1)
    gv.fc_defer(c, slots, counts, fslots, epoch)
    global defer_ok
    defer_ok &= torch.equal(counts, want[0]) and torch.equal(fslots, want[1]) and torch.equal(epoch, want[2])


defer_ok = True


f1 = [run_verify(st, l, r1[l], half0, extra) for l in range(L)]
defer(c1)
f2 = [run_verify(st, l, r2[l], half0, extra) for l in range(L)]
f2b = [run_verify(st, l, r2[l], half0, extra) for l in range(L)]  # a second replay must not re-apply
defer(c2)
gv.commit(st, *half0, fslots, counts, fc_applied=applied, fc_epoch=epoch, ring_halves=halves)
gv.commit(st, *half0, fslots, counts, fc_applied=applied, fc_epoch=epoch, ring_halves=halves)  # idempotent flush
torch.cuda.synchronize()

ok = True
for name, x, y in [("o1", o1, f1), ("o2", o2, f2), ("o2 replay", o2, f2b)]:
    eq = all(torch.equal(p, q) for p, q in zip(x, y))
    ok &= eq
    print(name, "bitwise" if eq else f"DIFF max {max((p.float() - q.float()).abs().max().item() for p, q in zip(x, y))}")
eq = torch.equal(ref_state, st)
ok &= eq
print("state", "bitwise" if eq else f"DIFF max {(ref_state - st).abs().max().item()}")
print("state changed vs state0:", not torch.equal(state0, st), " applied flags all == epoch:", bool((applied == epoch).all()))
print("defer values", "ok" if defer_ok else "WRONG")
ok &= defer_ok
print("PASS" if ok else "FAIL")
