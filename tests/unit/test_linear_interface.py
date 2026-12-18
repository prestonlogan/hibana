"""One linear interface over every weight format."""
import torch

from hibana.weights.linear import Linear


def _formats():
    from hibana.model.draft_linear import DraftFp8Linear
    from hibana.model.flashnext.linear import TrunkLinear
    from hibana.weights.modelopt import Fp8Linear, Nvfp4Linear, swizzle_block_scales
    torch.manual_seed(0)
    bf16 = torch.randn(32, 64).to(torch.bfloat16)
    fp8 = Fp8Linear(weight=torch.randn(32, 64).to(torch.float8_e4m3fn), weight_scale=torch.tensor(0.5), input_scale=torch.tensor(0.25))
    packed = torch.randint(0, 256, (128, 32), dtype=torch.uint8)
    scales = torch.full((128, 4), 1.0).to(torch.float8_e4m3fn)
    nvfp4 = Nvfp4Linear(weight=packed, weight_scale_swizzled=swizzle_block_scales(scales).view(torch.float8_e4m3fn),
                        alpha=torch.tensor(2.0), input_scale_inv=torch.tensor(4.0), out_features=128, in_features=64)
    return {"fp8": fp8, "nvfp4": nvfp4, "trunk-fp8": TrunkLinear.from_bf16(bf16, "fp8"), "trunk-bf16": TrunkLinear.from_bf16(bf16, "bf16"),
            "draft": DraftFp8Linear.from_bf16(bf16)}


def test_every_format_implements_the_interface():
    for name, lin in _formats().items():
        assert isinstance(lin, Linear), name
        w = lin.dequantize()
        assert w.dtype == torch.float32 and w.shape == (lin.out_features, lin.in_features), name
        assert lin.bytes > 0 and lin.w3 is None, name


def test_dequantize_matches_the_packed_sources():
    f = _formats()
    assert torch.equal(f["fp8"].dequantize(), f["fp8"].weight.float() * f["fp8"].weight_scale.float())
    assert torch.equal(f["draft"].dequantize(), f["draft"].weight.float() * f["draft"].scale.float())
    assert torch.equal(f["trunk-bf16"].dequantize(), f["trunk-bf16"].weight.float())
    from hibana.weights.modelopt import unpack_fp4
    n = f["nvfp4"]
    ref = unpack_fp4(n.weight, torch.ones(128, 4)) * (n.alpha * n.input_scale_inv).float()
    assert torch.equal(n.dequantize(), ref)


def test_an_nvfp4_trunk_matrix_routes_by_row_count(monkeypatch):
    """Up to NVFP4_ROWS rows take the packed copy; wider calls its GEMM layout, or the FP8 copy of a head that has one."""
    from hibana.model.flashnext.linear import NVFP4_ROWS, Nvfp4Copy, TrunkLinear
    assert Nvfp4Copy.fits(2048, 2048) and Nvfp4Copy.fits(1024, 2048)
    assert not Nvfp4Copy.fits(256, 8192) and not Nvfp4Copy.fits(2048, 320) and not Nvfp4Copy.fits(1032, 512)
    calls = []
    for name in ("small", "wide"):
        monkeypatch.setattr(Nvfp4Copy, name, lambda self, x, name=name: calls.append(name) or torch.zeros(x.shape[0], 1024))
    copy = Nvfp4Copy(torch.zeros(1024 * 256, dtype=torch.uint8), torch.zeros(1024 * 32, dtype=torch.uint8), torch.ones(1), (1024, 512))
    lin = TrunkLinear(torch.zeros(1024, 256, dtype=torch.uint8), nvfp4=copy)
    assert (lin.out_features, lin.in_features, lin.bytes) == (1024, 512, 1024 * 288)
    assert lin(torch.zeros(1, NVFP4_ROWS, 512, dtype=torch.bfloat16)).shape == (1, NVFP4_ROWS, 1024)
    lin(torch.zeros(NVFP4_ROWS + 1, 512, dtype=torch.bfloat16))
    assert calls == ["small", "wide"]
    # on the CPU, and for shapes the kernels do not take, the precision falls back to FP8
    assert TrunkLinear.from_bf16(torch.randn(32, 64).to(torch.bfloat16), "nvfp4").scale is not None
