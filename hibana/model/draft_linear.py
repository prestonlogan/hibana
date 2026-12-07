"""Dynamic-activation FP8 linears for the parallel draft's large matrices."""
from dataclasses import dataclass

import torch


@dataclass
class DraftFp8Linear:
    weight: torch.Tensor
    scale: torch.Tensor
    w3: object = None  # 3-bit decode copy (hibana.kernels.w3.W3Weight) when HIBANA_W3_DECODE=1

    @classmethod
    def from_bf16(cls, weight):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError('draft FP8 requires a BF16 matrix')
        scale = (weight.float().abs().amax() / 448).clamp_min(1e-12).reshape(1, 1)
        packed = (weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        return cls(packed, scale)

    @property
    def bytes(self):
        return self.weight.numel() + self.scale.numel() * self.scale.element_size()

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    def dequantize(self) -> torch.Tensor:
        return self.weight.float() * self.scale.float()

    def __call__(self, x):
        from hibana.kernels.draft_fp8 import quant_dynamic
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if self.w3 is not None:
            from hibana.kernels import w3
            if flat.shape[0] <= w3.MAX_ROWS:
                return w3.w3_linear(flat, self.w3).reshape(*x.shape[:-1], self.weight.shape[0])
        from hibana.engine.config import current
        tc_rows = current().trunk_tc_rows
        if (tc_rows >= flat.shape[0] > 4 and flat.shape[1] % 256 == 0
                and self.weight.shape[0] % 16 == 0 and flat.dtype == torch.bfloat16 and flat.is_cuda):
            from hibana.kernels import inkling
            return inkling.qkv(flat, self.weight, scales=self.scale.reshape(1)).reshape(*x.shape[:-1], self.weight.shape[0])
        packed, scale = quant_dynamic(flat)
        out = torch._scaled_mm(packed, self.weight.T, scale_a=scale, scale_b=self.scale,
                               out_dtype=torch.bfloat16)
        return out.reshape(*x.shape[:-1], self.weight.shape[0])
