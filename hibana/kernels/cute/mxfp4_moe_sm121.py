"""SM121 (DGX Spark) grouped MXFP8 x MXFP4 MoE up-projection with fused clamped_relu2 + MXFP8 quant epilogue.

Replaces the separate FlashInfer `gemm_up` (which writes [P_pad, 4096] BF16 to HBM) +
`grouped_quant_mxfp8_cuda` (`quant_dn`, which reads BF16 and writes [P_pad, 4096] FP8 + swizzled E8M0)
with a single persistent warp-specialized TMA `MmaMXF8F6F4Op` kernel that outputs `(hq, h_sf)` directly.
"""

from __future__ import annotations

import functools
import torch

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warp.mma import Field as WarpField
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from flashinfer.cute_dsl.utils import (
    sm120_make_smem_layout_sfa,
    sm120_make_smem_layout_sfb,
)


@dsl_user_op
def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        Float32.mlir_type, [x.ir_value(loc=loc, ip=ip)], "tanh.approx.f32 $0, $1;", "=f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    ))


@dsl_user_op
def _round_bf16_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        Float32.mlir_type, [x.ir_value(loc=loc, ip=ip)], "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", "=f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    ))


@dsl_user_op
def _clamped_relu2(x: Float32, clamp_scale: Float32, inv_clamp_scale: Float32, *, loc=None, ip=None) -> Float32:
    c = clamp_scale * _tanh_approx_f32(x * inv_clamp_scale, loc=loc, ip=ip)
    cb = _round_bf16_f32(c, loc=loc, ip=ip)
    r = cute.arch.fmax(cb, Float32(0.0)) if hasattr(cute.arch, "fmax") else (cb if cb > Float32(0.0) else Float32(0.0))
    return r * r


@dsl_user_op
def _fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        Float32.mlir_type, [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], "max.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    ))


@dsl_user_op
def _fabs_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        Float32.mlir_type, [a.ir_value(loc=loc, ip=ip)], "abs.f32 $0, $1;", "=f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    ))


@dsl_user_op
def _e8m0_and_inv_from_amax(mx: Float32, *, loc=None, ip=None):
    # Matches tc_e8m0_from_amax in mxfp4_moe.cu bit-for-bit.
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type, Float32.mlir_type]),
        [mx.ir_value(loc=loc, ip=ip)],
        """{
            .reg .f32 raw, rinv;
            .reg .u32 bits, exp, mant, m1, e_up, e_clamped, inv_bits;
            .reg .pred p_zero, p_nz_m, p_exp_nz, p_gt_half, p_up;
            mul.f32 raw, $2, 0f3B124925;
            mov.b32 bits, raw;
            bfe.u32 exp, bits, 23, 8;
            and.b32 mant, bits, 0x007FFFFF;
            setp.ne.u32 p_nz_m, mant, 0;
            setp.ne.u32 p_exp_nz, exp, 0;
            setp.gt.u32 p_gt_half, mant, 0x00400000;
            or.pred p_up, p_exp_nz, p_gt_half;
            and.pred p_up, p_nz_m, p_up;
            selp.u32 e_up, 1, 0, p_up;
            add.u32 e_up, exp, e_up;
            min.u32 e_clamped, e_up, 254;
            setp.eq.f32 p_zero, raw, 0f00000000;
            selp.u32 $0, 0, e_clamped, p_zero;
            sub.u32 inv_bits, 254, $0;
            shl.b32 inv_bits, inv_bits, 23;
            mov.b32 rinv, inv_bits;
            selp.f32 $1, 0f00000000, rinv, p_zero;
        }""",
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    e8m0 = Int32(llvm.extractvalue(Int32.mlir_type, res, [0], loc=loc, ip=ip))
    inv = Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip))
    return e8m0, inv


@dsl_user_op
def _cvt_f32x2_to_e4m3x2_u16(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Int32:
    # Clamp to [-448, 448] then convert to packed e4m3x2 in lower 16 bits of Int32.
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [v0.ir_value(loc=loc, ip=ip), v1.ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 c0, c1;
                .reg .b16 p16;
                max.f32 c0, $1, 0fC3E00000;
                min.f32 c0, c0, 0f43E00000;
                max.f32 c1, $2, 0fC3E00000;
                min.f32 c1, c1, 0f43E00000;
                cvt.rn.satfinite.e4m3x2.f32 p16, c1, c0;
                cvt.u32.u16 $0, p16;
            }""",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _get_ptr_i64(tensor: cute.Tensor, offset, *, loc=None, ip=None) -> Int64:
    elem_ptr = tensor.iterator + offset
    return Int64(llvm.ptrtoint(T.i64(), elem_ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _st_global_u64(addr: Int64, w0: Uint32, w1: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [addr.ir_value(loc=loc, ip=ip), w0.ir_value(loc=loc, ip=ip), w1.ir_value(loc=loc, ip=ip)],
        "st.global.v2.u32 [$0], {$1, $2};", "l,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_global_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;", "l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _mxfp8_sf_offset(sf_base, gt, row_local, n_groups_out) -> Int64:
    return (
        Int64(sf_base)
        + Int64(gt >> 2) * Int64(512)
        + Int64(row_local & 31) * Int64(16)
        + Int64((row_local & 127) >> 5) * Int64(4)
        + Int64(row_local >> 7) * Int64(128 * n_groups_out)
    )


def _copy_ab_kblock(
    smem_tiled_copy_A, smem_tiled_copy_B,
    tCsA_p, tCrA_copy_view, tCsB_p, tCrB_copy_view, k_block_idx,
) -> None:
    cute.copy(smem_tiled_copy_A, tCsA_p[None, None, k_block_idx], tCrA_copy_view[None, None, k_block_idx])
    cute.copy(smem_tiled_copy_B, tCsB_p[None, None, k_block_idx], tCrB_copy_view[None, None, k_block_idx])
    tCrB_u32 = cute.recast_tensor(tCrB_copy_view[None, None, k_block_idx], Uint32)
    for _si in range(cute.size(tCrB_u32)):
        tCrB_u32[_si] = tCrB_u32[_si] << Uint32(2)


def _convert_layout_acc_mn(acc_layout: cute.Layout) -> cute.Layout:
    acc_layout_col_major = cute.make_layout(acc_layout.shape)
    shape = (
        (acc_layout_col_major.shape[0][1], acc_layout_col_major.shape[1]),
        (acc_layout_col_major.shape[0][0], *acc_layout_col_major.shape[0][2:], acc_layout_col_major.shape[2]),
        *acc_layout_col_major.shape[3:],
    )
    stride = (
        (acc_layout_col_major.stride[0][1], acc_layout_col_major.stride[1]),
        (
            acc_layout_col_major.stride[0][0],
            *acc_layout_col_major.stride[0][2:],
            acc_layout_col_major.stride[2],
        ),
        *acc_layout_col_major.stride[3:],
    )
    return cute.composition(acc_layout, cute.make_layout(shape, stride=stride))


def _reshape_acc_to_mn(acc: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(acc.iterator, _convert_layout_acc_mn(acc.layout))


class Sm121GroupedMxfp4UpFusedQuantKernel:
    """SM121 warp-specialized TMA MmaMXF8F6F4Op grouped up-GEMM + fused clamped_relu2 + MXFP8 quant."""

    def __init__(
        self,
        num_experts: int,
        n_dim: int,
        k_dim: int,
        tile_m: int = 64,
        tile_n: int = 128,
        tile_k: int = 128,
        ab_stage: int = 4,
    ):
        self.num_experts = int(num_experts)
        self.n_dim = int(n_dim)
        self.k_dim = int(k_dim)
        self.tile_m = int(tile_m)
        self.tile_n = int(tile_n)
        self.tile_k = int(tile_k)
        self.ab_stage = int(ab_stage)
        self.sf_vec_size = 32
        self.mma_k = 32

        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.acc_dtype = Float32
        self.a_layout = utils.LayoutEnum.ROW_MAJOR
        self.b_layout = utils.LayoutEnum.ROW_MAJOR

        self.tile_shape_mnk = (self.tile_m, self.tile_n, self.tile_k)
        self.sfa_tile_shape_mk = (max(128, self.tile_m), self.tile_k)
        self.sfa_tiles_per_block = self.sfa_tile_shape_mk[0] // self.tile_m
        self.sfb_tile_shape_nk = (self.tile_n, self.tile_k)
        self.cluster_shape_mnk = (1, 1, 1)

        self.atom_shape = (4, 2, 1)
        self.num_mma_warps = 8
        self.tma_load_warp_id = 8
        self.threads_per_cta = 288
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.buffer_align_bytes = 1024

        self.num_m_tiles_per_atom = self.tile_m // (16 * self.atom_shape[0])
        self.num_n_tiles_per_atom = self.tile_n // (8 * self.atom_shape[1])
        self.num_k_blocks = self.tile_k // self.mma_k
        self.num_n_tiles = self.n_dim // self.tile_n
        self.num_k_tiles = self.k_dim // self.tile_k
        self.epi_half_m = min(64, self.tile_m)
        self.epi_stride = self.tile_n + 8

    def _setup_attributes(self):
        mma_op = cute.nvgpu.warp.MmaMXF8F6F4Op(
            self.a_dtype,
            self.b_dtype,
            self.acc_dtype,
            self.sf_dtype,
        )
        atom_layout = cute.make_layout(self.atom_shape)
        permutation_mnk = sm120_utils.get_permutation_mnk(
            self.tile_shape_mnk,
            self.sf_vec_size,
            True,  # MXF8F6F4
        )
        self.tiled_mma = cute.make_tiled_mma(
            mma_op,
            atom_layout,
            permutation_mnk=permutation_mnk,
        )
        self.mma_atom = cute.make_mma_atom(mma_op)
        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)

        a_smem_shape = cute.slice_(self.tile_shape_mnk, (None, 0, None))
        a_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.a_layout, self.a_dtype, self.tile_k),
            self.a_dtype,
        )
        self.a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom,
            cute.append(a_smem_shape, self.ab_stage),
            order=(0, 1, 2),
        )

        b_smem_shape = cute.slice_(self.tile_shape_mnk, (0, None, None))
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.b_layout, cutlass.Uint8, self.tile_k),
            cutlass.Uint8,
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom,
            cute.append(b_smem_shape, self.ab_stage),
            order=(0, 1, 2),
        )

        self.sfa_smem_layout_staged = sm120_make_smem_layout_sfa(
            self.tiled_mma,
            self.tile_shape_mnk,
            self.sf_vec_size,
            self.ab_stage,
        )
        self.sfb_smem_layout_staged = sm120_make_smem_layout_sfb(
            self.tiled_mma,
            self.tile_shape_mnk,
            self.sf_vec_size,
            self.ab_stage,
        )

    @cute.jit
    def __call__(
        self,
        aq: cute.Tensor,         # (P_pad, K) Float8E4M3FN
        w1_u8: cute.Tensor,      # (E, N, K // 2) Uint8
        a_sf_u8: cute.Tensor,    # (sf_rows, K // 32) Uint8
        s1_u8: cute.Tensor,      # (E, N, K // 32) Uint8
        m_indptr: cute.Tensor,   # (E + 1,) Int32
        sf_offsets: cute.Tensor, # (E,) Int32
        hq: cute.Tensor,         # (P_pad, N) Float8E4M3FN
        h_sf_u8: cute.Tensor,    # (sf_rows, N // 32) Uint8
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        num_sms: Int32,
        stream: cuda.CUstream,
    ):
        self._setup_attributes()

        b_raw = cute.recast_tensor(w1_u8, self.b_dtype)
        b_tensor = cute.make_tensor(
            b_raw.iterator,
            cute.make_layout(
                (self.n_dim, self.k_dim, self.num_experts),
                stride=(self.k_dim, 1, self.n_dim * self.k_dim),
            ),
        )

        sf_rows = cute.size(a_sf_u8, mode=[0])
        sfa_raw = cute.recast_tensor(a_sf_u8, self.sf_dtype)
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF((sf_rows, self.k_dim, 1), self.sf_vec_size)
        sfa_tensor = cute.make_tensor(sfa_raw.iterator, sfa_layout)

        sfb_raw = cute.recast_tensor(s1_u8, self.sf_dtype)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            (self.n_dim, self.k_dim, self.num_experts), self.sf_vec_size
        )
        sfb_tensor = cute.make_tensor(sfb_raw.iterator, sfb_layout)

        op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            op, aq, cute.slice_(self.a_smem_layout_staged, (None, None, 0)), (self.tile_m, self.tile_k)
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            op,
            b_tensor,
            cute.slice_(self.b_smem_layout_staged, (None, None, 0)),
            (self.tile_n, self.tile_k),
            internal_type=cutlass.Uint8,
        )
        tma_atom_sfa, tma_tensor_sfa = cpasync.make_tiled_tma_atom(
            op,
            sfa_tensor,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, 0)),
            self.sfa_tile_shape_mk,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(
            op,
            sfb_tensor,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, 0)),
            self.sfb_tile_shape_nk,
            internal_type=cutlass.Int16,
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[Int64, self.ab_stage * 2]
            tile_offsets: cute.struct.MemRange[Int32, self.num_experts + 1]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, cute.cosize(self.b_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[BFloat16, self.epi_half_m * self.epi_stride],
                128,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            m_indptr,
            sf_offsets,
            hq,
            h_sf_u8,
            clamp_scale,
            inv_clamp_scale,
            self.tiled_mma,
            self.mma_atom,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
        ).launch(
            grid=(num_sms, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _decode_work(self, linear_idx: Int32, tile_offsets: cute.Tensor):
        m_tile_global = linear_idx // Int32(self.num_n_tiles)
        n_tile = linear_idx - m_tile_global * Int32(self.num_n_tiles)
        lo = Int32(0)
        hi = Int32(self.num_experts)
        for _step in cutlass.range_constexpr(10):
            if lo + 1 < hi:
                mid = (lo + hi) >> 1
                if tile_offsets[mid] <= m_tile_global:
                    lo = mid
                else:
                    hi = mid
        e = lo
        m_tile_local = m_tile_global - tile_offsets[e]
        return e, m_tile_local, n_tile

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mk: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nke: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mk: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nke: cute.Tensor,
        m_indptr: cute.Tensor,
        sf_offsets: cute.Tensor,
        hq: cute.Tensor,
        h_sf_u8: cute.Tensor,
        clamp_scale: Float32,
        inv_clamp_scale: Float32,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        if warp_idx == self.tma_load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        a_smem_l0 = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_l0 = cute.slice_(b_smem_layout_staged, (None, None, 0))
        sfa_smem_l0 = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
        sfb_smem_l0 = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
        tma_copy_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_l0)
            + cute.size_in_bytes(self.b_dtype, b_smem_l0)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_l0)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_l0)
        )

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        mainloop_pipeline_array_ptr = storage.mainloop_pipeline_array_ptr.data_ptr()
        cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_mma_warps),
            tx_count=tma_copy_bytes,
            barrier_storage=mainloop_pipeline_array_ptr,
            cta_layout_vmnk=cta_layout_vmnk,
        )

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC_tensor = storage.sC.get_tensor(
            cute.make_layout((self.epi_half_m, self.epi_stride), stride=(self.epi_stride, 1))
        )
        tile_offsets = storage.tile_offsets.get_tensor(cute.make_layout((self.num_experts + 1,)))

        # Wait for producer (mxfp4_plan_padded4) before warp 0 reads m_indptr under PDL overlap.
        griddepcontrol_wait()

        # Build cumulative M-tile offsets across all E experts using warp 0.
        if warp_idx == 0:
            lane = tidx & 31
            running = Int32(0)
            if lane == 0:
                tile_offsets[0] = Int32(0)
            for e0 in cutlass.range_constexpr(0, self.num_experts, 32):
                e = e0 + lane
                nt = Int32(0)
                if e < self.num_experts:
                    cnt = m_indptr[e + 1] - m_indptr[e]
                    nt = (cnt + Int32(self.tile_m - 1)) // Int32(self.tile_m)
                # Warp-inclusive prefix sum across 32 lanes
                val = nt
                for offset in cutlass.range_constexpr(5):
                    step = 1 << offset
                    other = cute.arch.shuffle_sync_up(val, offset=step)
                    if lane >= step:
                        val = val + other
                if e < self.num_experts:
                    tile_offsets[e + 1] = running + val
                last_val = cute.arch.shuffle_sync(val, offset=31)
                running = running + last_val

        cute.arch.sync_threads()

        total_m_tiles = tile_offsets[self.num_experts]
        total_tiles = total_m_tiles * Int32(self.num_n_tiles)

        block_idx_x, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()

        gB_nke = cute.local_tile(mB_nke, cute.slice_(self.tile_shape_mnk, (0, None, None)), (None, None, None))
        gSFA_mk = cute.local_tile(mSFA_mk, self.sfa_tile_shape_mk, (None, None, None))
        gSFB_nke = cute.local_tile(mSFB_nke, self.sfb_tile_shape_nk, (None, None, None))

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)

        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, Int32(0), b_cta_layout, cute.group_modes(sB, 0, 2), cute.group_modes(gB_nke, 0, 2)
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, Int32(0), a_cta_layout, cute.group_modes(sSFA, 0, 2), cute.group_modes(gSFA_mk, 0, 2)
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, Int32(0), b_cta_layout, cute.group_modes(sSFB, 0, 2), cute.group_modes(gSFB_nke, 0, 2)
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        thr_mma = tiled_mma.get_slice(tidx)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, 0]))
        acc_shape = tiled_mma.partition_shape_C(cute.slice_(self.tile_shape_mnk, (None, None, 0)))
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        tCrSFA_full = sm120_utils.partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
        tCrSFB_full = sm120_utils.partition_fragment_SFB(sSFB[None, None, 0], thr_mma, tidx)

        mainloop_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
        mainloop_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)

        if warp_idx < self.num_mma_warps:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            num_k_blocks = cute.size(tCrA, mode=[2])

            atom_copy_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(self.a_layout.is_m_major_a(), 4), self.a_dtype
            )
            atom_copy_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4, unpack_bits=4), cutlass.Uint8
            )
            smem_tiled_copy_A = cute.make_tiled_copy_A(atom_copy_A, tiled_mma)
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_B, tiled_mma)

            atom_copy_SF = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
            smem_tiled_copy_SFA = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFA_TV(tiled_mma),
                (cute.size(tiled_mma.permutation_mnk[0]), cute.size(tiled_mma.permutation_mnk[2])),
            )
            smem_tiled_copy_SFB = cute.make_tiled_copy(
                atom_copy_SF,
                sm120_utils.get_layoutSFB_TV(tiled_mma),
                (cute.size(tiled_mma.permutation_mnk[1]), cute.size(tiled_mma.permutation_mnk[2])),
            )

            thr_copy_A = smem_tiled_copy_A.get_slice(tidx)
            thr_copy_B = smem_tiled_copy_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_A.partition_S(sA)
            tCrA_copy_view = thr_copy_A.retile(tCrA)
            tCsB_copy_view = thr_copy_B.partition_S(sB)
            tCrB_copy_view = thr_copy_B.retile(tCrB)

            thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
            thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)
            tCsSFA_copy_view_full = thr_copy_SFA.partition_S(sSFA)
            tCrSFA_copy_view_full = thr_copy_SFA.retile(tCrSFA_full)
            tCsSFB_copy_view_full = thr_copy_SFB.partition_S(sSFB)
            tCrSFB_copy_view_full = thr_copy_SFB.retile(tCrSFB_full)

            c_identity = cute.make_identity_tensor((self.tile_m, self.tile_n))
            coord_mn = _reshape_acc_to_mn(thr_mma.partition_C(c_identity))
            acc_mn = _reshape_acc_to_mn(accumulators)

            n_groups_out = self.n_dim // 32
            warp = tidx >> 5
            lane = tidx & 31
            row_in_warp = lane >> 4       # 0..1
            g_local = (lane >> 2) & 3     # 0..3
            sub = lane & 3                # 0..3
            col_in_tile = g_local * 32 + sub * 8

            linear_idx = Int32(block_idx_x)
            while linear_idx < total_tiles:
                e, m_tile_local, n_tile = self._decode_work(linear_idx, tile_offsets)
                sfa_tile_offset = m_tile_local % self.sfa_tiles_per_block

                if cutlass.const_expr(self.sfa_tiles_per_block > 1):
                    sSFA_tile = cute.local_tile(
                        sSFA, cute.slice_(self.tile_shape_mnk, (None, 0, None)), (sfa_tile_offset, 0, None)
                    )
                    tCsSFA_tile_copy_view = thr_copy_SFA.partition_S(sSFA_tile)
                    tCrSFA_tile = sm120_utils.partition_fragment_SFA(sSFA_tile[None, None, 0], thr_mma, tidx)
                    tCrSFA_tile_copy_view = thr_copy_SFA.retile(tCrSFA_tile)
                else:
                    tCsSFA_tile_copy_view = tCsSFA_copy_view_full
                    tCrSFA_tile = tCrSFA_full
                    tCrSFA_tile_copy_view = tCrSFA_copy_view_full

                accumulators.fill(0.0)
                mainloop_consumer_state.reset_count()

                peek_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
                mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_status)

                stage_idx = mainloop_consumer_state.index
                tCsA_p = tCsA_copy_view[None, None, None, stage_idx]
                tCsB_p = tCsB_copy_view[None, None, None, stage_idx]
                tCsSFA_p = cute.filter_zeros(tCsSFA_tile_copy_view[None, None, None, stage_idx])
                tCsSFB_p = cute.filter_zeros(tCsSFB_copy_view_full[None, None, None, stage_idx])

                _copy_ab_kblock(smem_tiled_copy_A, smem_tiled_copy_B, tCsA_p, tCrA_copy_view, tCsB_p, tCrB_copy_view, 0)
                cute.copy(smem_tiled_copy_SFA, tCsSFA_p, cute.filter_zeros(tCrSFA_tile_copy_view))
                cute.copy(smem_tiled_copy_SFB, tCsSFB_p, cute.filter_zeros(tCrSFB_copy_view_full))

                for _k_tile in range(0, self.num_k_tiles - 1, 1, unroll=2):
                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        k_block_next = 0 if k_block_idx + 1 == num_k_blocks else k_block_idx + 1
                        if k_block_idx == num_k_blocks - 1:
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()
                            peek_status = mainloop_pipeline.consumer_try_wait(mainloop_consumer_state)
                            stage_idx = mainloop_consumer_state.index
                            tCsA_p = tCsA_copy_view[None, None, None, stage_idx]
                            tCsB_p = tCsB_copy_view[None, None, None, stage_idx]
                            tCsSFA_p = cute.filter_zeros(tCsSFA_tile_copy_view[None, None, None, stage_idx])
                            tCsSFB_p = cute.filter_zeros(tCsSFB_copy_view_full[None, None, None, stage_idx])
                            mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_status)

                        for _mt in cutlass.range_constexpr(self.num_m_tiles_per_atom):
                            for _nt in cutlass.range_constexpr(self.num_n_tiles_per_atom):
                                mma_atom.set(WarpField.SFA, tCrSFA_tile[None, _mt, k_block_idx].iterator)
                                mma_atom.set(WarpField.SFB, tCrSFB_full[None, _nt, k_block_idx].iterator)
                                cute.gemm(
                                    mma_atom, accumulators[None, _mt, _nt],
                                    tCrA[None, _mt, k_block_idx], tCrB[None, _nt, k_block_idx], accumulators[None, _mt, _nt],
                                )
                        _copy_ab_kblock(
                            smem_tiled_copy_A, smem_tiled_copy_B,
                            tCsA_p, tCrA_copy_view, tCsB_p, tCrB_copy_view, k_block_next,
                        )
                        if k_block_idx == num_k_blocks - 1:
                            cute.copy(smem_tiled_copy_SFA, tCsSFA_p, cute.filter_zeros(tCrSFA_tile_copy_view))
                            cute.copy(smem_tiled_copy_SFB, tCsSFB_p, cute.filter_zeros(tCrSFB_copy_view_full))

                # Tail K-tile
                for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                    if k_block_idx + 1 < num_k_blocks:
                        _copy_ab_kblock(
                            smem_tiled_copy_A, smem_tiled_copy_B,
                            tCsA_p, tCrA_copy_view, tCsB_p, tCrB_copy_view, k_block_idx + 1,
                        )
                    for _mt in cutlass.range_constexpr(self.num_m_tiles_per_atom):
                        for _nt in cutlass.range_constexpr(self.num_n_tiles_per_atom):
                            mma_atom.set(WarpField.SFA, tCrSFA_tile[None, _mt, k_block_idx].iterator)
                            mma_atom.set(WarpField.SFB, tCrSFB_full[None, _nt, k_block_idx].iterator)
                            cute.gemm(
                                mma_atom, accumulators[None, _mt, _nt],
                                tCrA[None, _mt, k_block_idx], tCrB[None, _nt, k_block_idx], accumulators[None, _mt, _nt],
                            )
                mainloop_pipeline.consumer_release(mainloop_consumer_state)
                mainloop_consumer_state.advance()

                # Epilogue: clamped_relu2 -> sC -> MXFP8 quant + swizzled h_sf write
                row_base = m_indptr[e]
                row_end = m_indptr[e + 1]
                len_e = row_end - row_base
                sf_base = Int64(sf_offsets[e]) * Int64(n_groups_out)
                gt = n_tile * Int32(4)  # 4 scale groups per 128-col tile, aligned to 4!
                col_base = n_tile * Int32(self.tile_n) + col_in_tile

                num_halves = self.tile_m // self.epi_half_m
                for mh in cutlass.range_constexpr(num_halves):
                    m_lo = mh * self.epi_half_m
                    m_hi = m_lo + self.epi_half_m
                    for am in cutlass.range_constexpr(cute.size(acc_mn.shape[0])):
                        for an in cutlass.range_constexpr(cute.size(acc_mn.shape[1])):
                            crd = coord_mn[am, an]
                            if crd[0] >= Int32(m_lo) and crd[0] < Int32(m_hi):
                                act = _clamped_relu2(acc_mn[am, an], clamp_scale, inv_clamp_scale)
                                sC_tensor[crd[0] - Int32(m_lo), crd[1]] = act.to(BFloat16)

                    cute.arch.barrier(barrier_id=1, number_of_threads=256)

                    # 16 rows/pass -> 4 passes cover 64 rows
                    for rpass in cutlass.range_constexpr(4):
                        row_in_half = Int32(rpass * 16) + warp * Int32(2) + row_in_warp
                        row_local = m_tile_local * Int32(self.tile_m) + Int32(m_lo) + row_in_half
                        row_global = row_base + row_local

                        if row_local < len_e:
                            v0 = sC_tensor[row_in_half, col_in_tile + 0].to(Float32)
                            v1 = sC_tensor[row_in_half, col_in_tile + 1].to(Float32)
                            v2 = sC_tensor[row_in_half, col_in_tile + 2].to(Float32)
                            v3 = sC_tensor[row_in_half, col_in_tile + 3].to(Float32)
                            v4 = sC_tensor[row_in_half, col_in_tile + 4].to(Float32)
                            v5 = sC_tensor[row_in_half, col_in_tile + 5].to(Float32)
                            v6 = sC_tensor[row_in_half, col_in_tile + 6].to(Float32)
                            v7 = sC_tensor[row_in_half, col_in_tile + 7].to(Float32)

                            mx = _fmax_f32(_fabs_f32(v0), _fabs_f32(v1))
                            mx = _fmax_f32(mx, _fmax_f32(_fabs_f32(v2), _fabs_f32(v3)))
                            mx = _fmax_f32(mx, _fmax_f32(_fabs_f32(v4), _fabs_f32(v5)))
                            mx = _fmax_f32(mx, _fmax_f32(_fabs_f32(v6), _fabs_f32(v7)))
                            mx = _fmax_f32(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))
                            mx = _fmax_f32(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))

                            e8m0, inv = _e8m0_and_inv_from_amax(mx)
                            p0 = _cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv)
                            p1 = _cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv)
                            p2 = _cvt_f32x2_to_e4m3x2_u16(v4 * inv, v5 * inv)
                            p3 = _cvt_f32x2_to_e4m3x2_u16(v6 * inv, v7 * inv)
                            w0 = Uint32(p0 | (p1 << 16))
                            w1 = Uint32(p2 | (p3 << 16))
                            hq_addr = _get_ptr_i64(hq, Int64(row_global) * Int64(self.n_dim) + Int64(col_base))
                            _st_global_u64(hq_addr, w0, w1)

                            s0 = Uint32(e8m0 & 0xFF)
                            s1 = cute.arch.shuffle_sync_bfly(s0, offset=4)
                            s2 = cute.arch.shuffle_sync_bfly(s0, offset=8)
                            s3 = cute.arch.shuffle_sync_bfly(s1, offset=8)
                            if sub == 0 and g_local == 0:
                                packed = Uint32(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24))
                                _st_global_u32(_get_ptr_i64(h_sf_u8, _mxfp8_sf_offset(sf_base, gt, row_local, n_groups_out)), packed)
                        else:
                            # Zero padding scales inside the expert's 128-row SF block
                            sf_limit = ((len_e + Int32(127)) >> 7) << 7
                            if row_local < sf_limit and sub == 0 and g_local == 0:
                                _st_global_u32(_get_ptr_i64(h_sf_u8, _mxfp8_sf_offset(sf_base, gt, row_local, n_groups_out)), Uint32(0))

                    cute.arch.barrier(barrier_id=1, number_of_threads=256)

                linear_idx = linear_idx + grid_dim_x

        elif warp_idx == self.tma_load_warp_id:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            linear_idx = Int32(block_idx_x)
            while linear_idx < total_tiles:
                e, m_tile_local, n_tile = self._decode_work(linear_idx, tile_offsets)
                row_start = m_indptr[e] + m_tile_local * Int32(self.tile_m)
                sfa_block_idx = (sf_offsets[e] >> 7) + (m_tile_local // self.sfa_tiles_per_block)

                mA_shifted = cute.domain_offset((row_start, Int32(0)), mA_mk)
                gA_tile = cute.local_tile(mA_shifted, (self.tile_m, self.tile_k), (0, None))
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a, Int32(0), a_cta_layout, cute.group_modes(sA, 0, 2), cute.group_modes(gA_tile, 0, 2)
                )

                tBgB_tile = tBgB[(None, n_tile, None, e)]
                tAgSFA_tile = tAgSFA[(None, sfa_block_idx, None, Int32(0))]
                tBgSFB_tile = tBgSFB[(None, n_tile, None, e)]

                mainloop_producer_state.reset_count()
                for k_tile in cutlass.range_constexpr(self.num_k_tiles):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    st_idx = mainloop_producer_state.index
                    bar_ptr = mainloop_pipeline.producer_get_barrier(mainloop_producer_state)
                    cute.copy(tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, st_idx)], tma_bar_ptr=bar_ptr)
                    cute.copy(tma_atom_b, tBgB_tile[(None, k_tile)], tBsB[(None, st_idx)], tma_bar_ptr=bar_ptr)
                    cute.copy(tma_atom_sfa, tAgSFA_tile[(None, k_tile)], tAsSFA[(None, st_idx)], tma_bar_ptr=bar_ptr)
                    cute.copy(tma_atom_sfb, tBgSFB_tile[(None, k_tile)], tBsSFB[(None, st_idx)], tma_bar_ptr=bar_ptr)
                    mainloop_producer_state.advance()

                linear_idx = linear_idx + grid_dim_x

            mainloop_pipeline.producer_tail(mainloop_producer_state)

        griddepcontrol_launch_dependents()


_COMPILED_KEYS: set[tuple[int, int, int, int, int, int, int, int]] = set()
_NUM_SMS: dict[int, int] = {}


@functools.cache
def _sm12x_supported(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 12


def is_supported(device: torch.device, num_experts: int, n_dim: int, k_dim: int) -> bool:
    return (
        device.type == "cuda" and _sm12x_supported(device.index)
        and 1 <= num_experts <= 1024 and n_dim >= 128 and k_dim >= 128
        and n_dim % 128 == 0 and k_dim % 128 == 0
    )


def select_tile_config(m: int) -> tuple[int, int, int]:
    """Return `(tile_m, tile_n, ab_stage)` tuned for routed pair density."""
    return (64, 128, 3) if m < 1024 else (128, 128, 2)


def is_compiled(
    device: torch.device, num_experts: int, n_dim: int, k_dim: int,
    tile_m: int, tile_n: int = 128, ab_stage: int = 2,
) -> bool:
    return (num_experts, n_dim, k_dim, tile_m, tile_n, 128, ab_stage, device.index) in _COMPILED_KEYS


@functools.cache
def _compiled_up_fused_quant(
    num_experts: int, n_dim: int, k_dim: int,
    tile_m: int, tile_n: int, tile_k: int, ab_stage: int, device_index: int,
):
    kernel = Sm121GroupedMxfp4UpFusedQuantKernel(
        num_experts=num_experts, n_dim=n_dim, k_dim=k_dim,
        tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, ab_stage=ab_stage,
    )
    p_pad = cute.sym_int(divisibility=4)
    sf_rows = cute.sym_int(divisibility=128)
    t_row = lambda dt, shape, so, a=16: cute.runtime.make_fake_compact_tensor(dt, shape, stride_order=so, assumed_align=a)
    with torch.cuda.device(device_index):
        fn = cute.compile(
            kernel,
            t_row(cutlass.Float8E4M3FN, (p_pad, k_dim), (1, 0)),
            t_row(cutlass.Uint8, (num_experts, n_dim, k_dim // 2), (2, 1, 0)),
            t_row(cutlass.Uint8, (sf_rows, k_dim // 32), (1, 0)),
            t_row(cutlass.Uint8, (num_experts, n_dim, k_dim // 32), (2, 1, 0)),
            t_row(Int32, (num_experts + 1,), (0,), 4),
            t_row(Int32, (num_experts,), (0,), 4),
            t_row(cutlass.Float8E4M3FN, (p_pad, n_dim), (1, 0)),
            t_row(cutlass.Uint8, (sf_rows, n_dim // 32), (1, 0)),
            Float32(16.0), Float32(1.0 / 16.0), Int32(48),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    _COMPILED_KEYS.add((num_experts, n_dim, k_dim, tile_m, tile_n, tile_k, ab_stage, device_index))
    return fn


def grouped_mxfp4_up_fused_quant_sm121(
    aq: torch.Tensor, w1: torch.Tensor, a_sf: torch.Tensor, s1_sw: torch.Tensor,
    m_indptr: torch.Tensor, sf_offsets: torch.Tensor, clamp_scale: float = 16.0,
    tile_m: int = 128, tile_n: int = 128, ab_stage: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM121 CuTe DSL grouped MXFP8xMXFP4 up-proj + clamped_relu2 + swizzled MXFP8 quant."""
    p_pad, k_dim = aq.shape
    num_experts, n_dim, _ = w1.shape
    hq = torch.empty((p_pad, n_dim), dtype=torch.float8_e4m3fn, device=aq.device)
    h_sf = torch.zeros((a_sf.shape[0], n_dim // 32), dtype=torch.uint8, device=aq.device)
    dev_idx = aq.device.index
    num_sms = _NUM_SMS.get(dev_idx)
    if num_sms is None:
        num_sms = _NUM_SMS[dev_idx] = torch.cuda.get_device_properties(dev_idx).multi_processor_count
    fn = _compiled_up_fused_quant(num_experts, n_dim, k_dim, tile_m, tile_n, 128, ab_stage, dev_idx)
    fn(aq, w1, a_sf, s1_sw, m_indptr, sf_offsets, hq, h_sf, float(clamp_scale), 1.0 / float(clamp_scale), int(num_sms))
    return hq, h_sf
