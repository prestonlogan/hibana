"""accept_copy.copy3 == the three strided torch copies (HIBANA_ACCEPT_PACKED)."""
import torch
from hibana.kernels import accept_copy

def main():
    d = "cuda"
    for b, width, k, w in [(1, 12, 12, 32), (1, 15, 12, 32), (1, 15, 5, 16), (3, 12, 7, 8)]:
        y = torch.randint(0, 1 << 40, (b, width), dtype=torch.int64, device=d)
        q = torch.rand((b, width, w), dtype=torch.float32, device=d)
        sup = torch.randint(-3, 1 << 20, (b, width, w), dtype=torch.int64, device=d)
        outs = [(torch.full((b, k), -7, dtype=torch.int64, device=d), torch.full((b, k, w), -7., device=d),
                 torch.full((b, k, w), -7, dtype=torch.int64, device=d)) for _ in range(2)]
        assert accept_copy.supported(y, q, sup, *outs[0], k)
        accept_copy.copy3(y, q, sup, *outs[0], k)
        accept_copy.reference(y, q, sup, *outs[1], k)
        torch.cuda.synchronize()
        for a, r in zip(*outs):
            assert torch.equal(a, r), (b, width, k, w)
    print("accept_copy OK")

if __name__ == "__main__":
    main()
