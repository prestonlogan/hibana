"""Dynamic-activation FP8 linears for the parallel draft's large matrices."""
from dataclasses import dataclass

import torch


@dataclass
class DraftFp8Linear:
    weight: torch.Tensor
    scale: torch.Tensor
    w3: object = None  # 3-bit decode copy (hibana.kernels.w3.W3Weight) when HIBANA_W3_DECODE=1
    nvfp4: tuple | None = None  # (w_pack, sf_pack, inv_gs_w, n_out) when HIBANA_FLASHNEXT_TRUNK=nvfp4

    @classmethod
    def from_bf16(cls, weight):
        if weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError('draft FP8 requires a BF16 matrix')
        scale = (weight.float().abs().amax() / 448).clamp_min(1e-12).reshape(1, 1)
        packed = (weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        nvfp4 = None
        from hibana.engine.config import current
        if (current().flashnext_trunk == "nvfp4" and weight.is_cuda
                and weight.shape[0] % 32 == 0 and weight.shape[1] % 512 == 0):
            from hibana.kernels.nvfp4_tc import pack_weight_mma
            gs = (2688.0 / weight.float().abs().amax().clamp_min(1e-12)).reshape(1)
            _, _, w_pack, sf_pack = pack_weight_mma(weight, gs)
            nvfp4 = (w_pack, sf_pack, (1.0 / gs).reshape(1), weight.shape[0])
        return cls(packed, scale, nvfp4=nvfp4)

    @property
    def bytes(self):
        nv_bytes = (self.nvfp4[0].nbytes + self.nvfp4[1].nbytes) if self.nvfp4 is not None else 0
        return self.weight.numel() + self.scale.numel() * self.scale.element_size() + nv_bytes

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
        if self.nvfp4 is not None and 1 <= flat.shape[0] <= 16 and flat.dtype == torch.bfloat16 and flat.is_cuda:
            from hibana.kernels.nvfp4_tc import nvfp4_w4a16_tc
            w_pack, sf_pack, inv_gs_w, n_out = self.nvfp4
            return nvfp4_w4a16_tc(flat, w_pack, sf_pack, inv_gs_w, n_out).reshape(*x.shape[:-1], n_out)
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
