// Native vectorized small-M MXFP8 GEMV/GEMM kernels for GB10 (SM120/SM121):
//   1. mxfp8_small_m_kernel: M <= 4 (or K % 128 != 0) BF16-act x MXFP8-wt GEMV/GEMM.
//   2. mxfp8_bf16_staged_kernel: M = 4..32 (K % 128 == 0) 100%-BF16-act staged TC kernel
//      (cp.async.cg.L2::256B + register FP8->BF16 dequant + mma.m16n8k16.bf16).
//   3. mxfp8_sm121_staged_kernel + quant_mxfp8_linear_kernel: M = 1..64 (K % 128 == 0, N % 32 == 0)
//      native SM120/121 block-32 mma.mxf8f6f4 with PDL and optional fused clamped_relu2 -> MXFP8.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

constexpr int kTileK = 512;  // 32 lanes * 16 weights/lane = 16 groups of 32 weights
constexpr int kMaxM = 32;
constexpr int kTcTileK = 256;            // 4x larger K-tile cuts __syncthreads() by 4x
constexpr int kTcSubK = 64;              // 4 mma_k16 steps per sw staging block
constexpr int kTcSmemStrideA = kTcTileK + 8;
constexpr int kTcSmemStrideW = kTcSubK + 8;

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
  return __int_as_float(static_cast<int>(e) << 23);
}

__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  x = bf16r(x);  // the unfused paths activate the BF16 output of w1
  if (x <= 0.0f) return 0.0f;
  const float cb = bf16r(clamp_scale * tanhf(x * inv_clamp_scale));
  return cb > 0.0f ? (cb * cb) : 0.0f;
}

__device__ __forceinline__ float clamped_relu2_bf16_round(float x, float clamp_scale, float inv_clamp_scale) {
  const float r2 = clamped_relu2(x, clamp_scale, inv_clamp_scale);
  return r2 > 0.0f ? bf16r(r2) : 0.0f;  // matches clamped_relu2_mxfp8 BF16 activation round before E4M3 quant
}

__device__ __forceinline__ int e8m0_from_amax(float amax, float& inv) {
  const float raw = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  const int exp = (bits >> 23) & 0xFF;
  const uint32_t mant = bits & 0x7FFFFFu;
  const bool round_up = (mant != 0u) && ((exp != 0) || (mant > 0x400000u));
  const int e8m0 = (raw == 0.0f) ? 0 : min(exp + (round_up ? 1 : 0), 254);
  inv = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);
  return e8m0;
}

__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async16_w256(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#endif
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ uint16_t lds16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_scaled(uint16_t fp8x2, float scale) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f.x * scale, f.y * scale));
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint8_t sfa0, uint8_t sfb0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const uint16_t z = 0;
  const uint32_t sfa = static_cast<uint32_t>(sfa0);
  const uint32_t sfb = static_cast<uint32_t>(sfb0);
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#endif
}

inline int device_cc_major() {
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<int> cache[64] = {};
  if (dev >= 0 && dev < 64) {
    const int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  if (dev >= 0 && dev < 64 && major > 0) cache[dev].store(major, std::memory_order_relaxed);
  return major;
}

template <typename KernelT>
inline void ensure_max_dynamic_smem(KernelT kernel, int smem_bytes) {
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  static std::atomic<uint64_t> configured_mask{0};
  const uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
  if (!bit || (configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    if (bit) configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

template <typename... Params, typename... Args>
cudaError_t launch_pdl(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  if (device_cc_major() >= 9) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...);
}

template <bool kOutFp32>
__device__ __forceinline__ void store_elem(void* out, int64_t idx, float v) {
  if constexpr (kOutFp32) {
    reinterpret_cast<float*>(out)[idx] = v;
  } else {
    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
  }
}

template <bool kActRelu2, bool kOutFp32>
__device__ __forceinline__ void store_tc_quad(
    void* out,
    int M,
    int N,
    int m0,
    int m1,
    int col0,
    int col1,
    float v0,
    float v1,
    float v2,
    float v3,
    float clamp_scale,
    float inv_clamp_scale) {
  if constexpr (kActRelu2) {
    v0 = clamped_relu2(v0, clamp_scale, inv_clamp_scale);
    v1 = clamped_relu2(v1, clamp_scale, inv_clamp_scale);
    v2 = clamped_relu2(v2, clamp_scale, inv_clamp_scale);
    v3 = clamped_relu2(v3, clamp_scale, inv_clamp_scale);
  }
  if (m0 < M) {
    if (col0 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m0) * N + col0, v0);
    if (col1 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m0) * N + col1, v1);
  }
  if (m1 < M) {
    if (col0 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m1) * N + col0, v2);
    if (col1 < N) store_elem<kOutFp32>(out, static_cast<int64_t>(m1) * N + col1, v3);
  }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Tensor-Core small-M kernel (M <= 32, K % 64 == 0) using mma.sync.aligned.m16n8k16.
// Supports kSplitK in {1, 2, 4} where kSplitK warps cooperate on the same output row group along K,
// and overlaps DRAM weight loads with Tensor Core MMA across k_sub steps.
template <int kThreads, int kSmemStride>
__device__ __forceinline__ void mxfp8_load_x_tile(
    const __nv_bfloat16* __restrict__ x, int64_t stride_x, __nv_bfloat16* sx,
    int M, int k0, int tile_k, int tid) {
  const int vecs_x = tile_k >> 3;
  for (int idx = tid; idx < M * vecs_x; idx += kThreads) {
    const int m = idx / vecs_x, v = idx - m * vecs_x;
    *reinterpret_cast<uint4*>(sx + m * kSmemStride + (v << 3)) =
        *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * stride_x + k0 + (v << 3));
  }
  __syncthreads();
}

template <int kWarpNTiles>
__device__ __forceinline__ void mxfp8_prefetch_w_tile(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    int N, int64_t stride_w, int64_t stride_ws, int warp_row0, int w_r, int k_abs_c,
    uint4 (&wv)[kWarpNTiles], uint8_t (&sb)[kWarpNTiles], bool init_zero) {
#pragma unroll
  for (int nt = 0; nt < kWarpNTiles; ++nt) {
    const int row = warp_row0 + nt * 8 + w_r;
    if (row < N) {
      wv[nt] = __ldcs(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * stride_w + k_abs_c));
      sb[nt] = __ldcs(ws + static_cast<int64_t>(row) * stride_ws + (k_abs_c >> 5));
    } else if (init_zero) {
      wv[nt] = make_uint4(0, 0, 0, 0);
      sb[nt] = 127;
    }
  }
}

template <int kNumWarps, int kWarpNTiles, int kMTiles, int kSplitK, bool kActRelu2, bool kOutFp32>
__global__ void __launch_bounds__(kNumWarps * 32) mxfp8_small_tc_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    void* __restrict__ out, int M, int N, int K, int64_t stride_x, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  static_assert(kNumWarps % kSplitK == 0 && (kSplitK == 1 || kWarpNTiles == 1));
  constexpr int kRowGroups = kNumWarps / kSplitK;

  __shared__ __align__(16) __nv_bfloat16 sx[kMTiles * 16][kTcSmemStrideA];
  __shared__ __align__(16) __nv_bfloat16 sw[kNumWarps][kWarpNTiles][8][kTcSmemStrideW];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row_grp = (kSplitK > 1) ? (warp / kSplitK) : warp;
  const int split_id = (kSplitK > 1) ? (warp % kSplitK) : 0;
  const int warp_row0 = (blockIdx.x * kRowGroups + row_grp) * (kWarpNTiles * 8);

  float acc[kMTiles][kWarpNTiles][4] = {};
  const int w_r = lane >> 2, w_c = (lane & 3) << 4;
  const int a_r = lane & 15, a_c_off = (lane >> 4) << 3;
  const int b_r = lane & 7, b_c_off = (lane >> 3) << 3;

  for (int k0 = 0; k0 < K; k0 += kTcTileK) {
    const int tile_k = min(kTcTileK, K - k0);
  const int total_rows = kMTiles * 16;
  const int vecs_x = tile_k >> 3;
  for (int idx = tid; idx < total_rows * vecs_x; idx += kNumWarps * 32) {
    const int m = idx / vecs_x, v = idx - m * vecs_x;
    *reinterpret_cast<uint4*>(&sx[m][v << 3]) = (m < M)
        ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * stride_x + k0 + (v << 3))
        : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

    if (warp_row0 < N) {
      const int k_sub_start = split_id * kTcSubK, k_sub_step = kSplitK * kTcSubK;
      if (k_sub_start < tile_k) {
        uint4 wv_curr[kWarpNTiles];
        uint8_t sb_curr[kWarpNTiles];
        mxfp8_prefetch_w_tile<kWarpNTiles>(w, ws, N, stride_w, stride_ws, warp_row0, w_r, k0 + k_sub_start + w_c, wv_curr, sb_curr, true);

        for (int k_sub = k_sub_start; k_sub < tile_k; k_sub += k_sub_step) {
#pragma unroll
          for (int nt = 0; nt < kWarpNTiles; ++nt) {
            const float w_scale = e8m0_to_f32(sb_curr[nt]);
            const uint32_t w_words[4] = {wv_curr[nt].x, wv_curr[nt].y, wv_curr[nt].z, wv_curr[nt].w};
            uint32_t bf_words[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const __half2_raw h_lo = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w_words[q] & 0xFFFFu), __NV_E4M3);
              const __half2_raw h_hi = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w_words[q] >> 16), __NV_E4M3);
              const float2 f_lo = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
              const float2 f_hi = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
              const __nv_bfloat162 b_lo = __float22bfloat162_rn(make_float2(f_lo.x * w_scale, f_lo.y * w_scale));
              const __nv_bfloat162 b_hi = __float22bfloat162_rn(make_float2(f_hi.x * w_scale, f_hi.y * w_scale));
              bf_words[2 * q] = *reinterpret_cast<const uint32_t*>(&b_lo);
              bf_words[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&b_hi);
            }
            *reinterpret_cast<uint4*>(sw[warp][nt][w_r] + w_c) = make_uint4(bf_words[0], bf_words[1], bf_words[2], bf_words[3]);
            *reinterpret_cast<uint4*>(sw[warp][nt][w_r] + w_c + 8) = make_uint4(bf_words[4], bf_words[5], bf_words[6], bf_words[7]);
          }
          __syncwarp();

          const int k_sub_next = k_sub + k_sub_step;
          if (k_sub_next < tile_k) {
            mxfp8_prefetch_w_tile<kWarpNTiles>(w, ws, N, stride_w, stride_ws, warp_row0, w_r, k0 + k_sub_next + w_c, wv_curr, sb_curr, false);
          }

#pragma unroll
          for (int nt = 0; nt < kWarpNTiles; ++nt) {
            uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
            ldmatrix_x4(b00, b01, b10, b11, sw[warp][nt][b_r] + b_c_off);
            ldmatrix_x4(b20, b21, b30, b31, sw[warp][nt][b_r] + 32 + b_c_off);
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
              uint32_t a0, a1, a2, a3;
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b00, b01, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 16 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b10, b11, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 32 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b20, b21, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
              ldmatrix_x4(a0, a1, a2, a3, sx[mt * 16 + a_r] + k_sub + 48 + a_c_off);
              mma_m16n8k16_bf16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2, a3, b30, b31, acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }

  const int group_id = lane >> 2, n_off0 = (lane & 3) * 2, n_off1 = n_off0 + 1;

  if constexpr (kSplitK > 1) {
    float* red = reinterpret_cast<float*>(&sx[0][0]);
    const int stride_m = kMTiles * 16 * 8, grp_base = (row_grp * kSplitK + split_id) * stride_m;
    if (warp_row0 < N) {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m0 = mt * 16 + group_id, m1 = m0 + 8;
        red[grp_base + m0 * 8 + n_off0] = acc[mt][0][0]; red[grp_base + m0 * 8 + n_off1] = acc[mt][0][1];
        red[grp_base + m1 * 8 + n_off0] = acc[mt][0][2]; red[grp_base + m1 * 8 + n_off1] = acc[mt][0][3];
      }
    }
    __syncthreads();
    if (warp_row0 >= N) return;
    if (split_id == 0) {
      const int r_base = row_grp * kSplitK * stride_m;
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m0 = mt * 16 + group_id, m1 = m0 + 8;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplitK; ++s) {
          v0 += red[r_base + s * stride_m + m0 * 8 + n_off0]; v1 += red[r_base + s * stride_m + m0 * 8 + n_off1];
          v2 += red[r_base + s * stride_m + m1 * 8 + n_off0]; v3 += red[r_base + s * stride_m + m1 * 8 + n_off1];
        }
        store_tc_quad<kActRelu2, kOutFp32>(out, M, N, m0, m1, warp_row0 + n_off0, warp_row0 + n_off1, v0, v1, v2, v3, clamp_scale, inv_clamp_scale);
      }
    }
    return;
  }

  if (warp_row0 >= N) return;

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int m0 = mt * 16 + group_id, m1 = m0 + 8;
#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
      store_tc_quad<kActRelu2, kOutFp32>(
          out, M, N, m0, m1, warp_row0 + nt * 8 + n_off0, warp_row0 + nt * 8 + n_off1,
          acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], clamp_scale, inv_clamp_scale);
    }
  }
}

template <int kNumWarps, int kWarpNTiles, int kMTiles, int kSplitK = 1>
void dispatch_tc(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* ws, void* out,
    int M, int N, int K, int64_t sx, int64_t sw, int64_t sws,
    bool act_relu2, float cs, bool out_fp32, cudaStream_t stream) {
  constexpr int rows_per_block = (kNumWarps / kSplitK) * kWarpNTiles * 8;
  const int blocks = (N + rows_per_block - 1) / rows_per_block;
  const float inv_cs = act_relu2 ? (1.0f / cs) : 0.0f;
  auto launch = [&](auto act, auto fp32) {
    mxfp8_small_tc_kernel<kNumWarps, kWarpNTiles, kMTiles, kSplitK, decltype(act)::value, decltype(fp32)::value>
        <<<blocks, kNumWarps * 32, 0, stream>>>(x, w, ws, out, M, N, K, sx, sw, sws, cs, inv_cs);
  };
  if (act_relu2) { out_fp32 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{}); }
  else { out_fp32 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}); }
}

template <int kNumWarps, int kRows, int kM, bool kActRelu2, bool kOutFp32>
__global__ void __launch_bounds__(kNumWarps * 32) mxfp8_small_m_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
    void* __restrict__ out, int M, int N, int K, int64_t stride_x, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __align__(16) __nv_bfloat16 sx[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row0 = (blockIdx.x * kNumWarps + warp) * kRows;

  float acc[kRows][kM] = {};
  const bool row_valid = row0 < N;

  for (int k0 = 0; k0 < K; k0 += kTileK) {
    const int tile_k = min(kTileK, K - k0);
    mxfp8_load_x_tile<kNumWarps * 32, kTileK>(x, stride_x, sx, M, k0, tile_k, tid);

    const int lane_k = lane << 4;
    if (row_valid && lane_k < tile_k) {
      const int g = (k0 + lane_k) >> 5, k_global = k0 + lane_k;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int row = row0 + r;
        if (row >= N) break;
        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * stride_w + k_global));
        const float w_scale = e8m0_to_f32(__ldcs(ws + static_cast<int64_t>(row) * stride_ws + g));
        const uint16_t* w2 = reinterpret_cast<const uint16_t*>(&wv);
        float w_f[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(w2[i], __NV_E4M3);
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
          w_f[2 * i] = f2.x; w_f[2 * i + 1] = f2.y;
        }
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          if (m >= M) break;
          const uint4* xp = reinterpret_cast<const uint4*>(sx + m * kTileK + lane_k);
          const uint4 xv0 = xp[0], xv1 = xp[1];
          const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
          const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
          float dot = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 xf0 = __bfloat1622float2(xb0[j]), xf1 = __bfloat1622float2(xb1[j]);
            dot = fmaf(w_f[2 * j], xf0.x, dot); dot = fmaf(w_f[2 * j + 1], xf0.y, dot);
            dot = fmaf(w_f[8 + 2 * j], xf1.x, dot); dot = fmaf(w_f[8 + 2 * j + 1], xf1.y, dot);
          }
          acc[r][m] = fmaf(dot, w_scale, acc[r][m]);
        }
      }
    }
    __syncthreads();
  }
  if (!row_valid) return;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = row0 + r;
    if (row >= N) break;
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      if (m >= M) break;
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) {
        if constexpr (kActRelu2) v = clamped_relu2(v, clamp_scale, inv_clamp_scale);
        store_elem<kOutFp32>(out, static_cast<int64_t>(m) * N + row, v);
      }
    }
  }
}

template <int kNumWarps, int kRows>
void dispatch_m(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* ws, void* out,
    int M, int N, int K, int64_t sx, int64_t sw, int64_t sws,
    bool act_relu2, float cs, bool out_fp32, cudaStream_t stream) {
  const int blocks = (N + kNumWarps * kRows - 1) / (kNumWarps * kRows);
  const size_t smem_bytes = static_cast<size_t>(M) * kTileK * sizeof(__nv_bfloat16);
  const float inv_cs = act_relu2 ? (1.0f / cs) : 0.0f;
  auto go = [&](auto km) {
    constexpr int kM = decltype(km)::value;
    auto launch = [&](auto act, auto fp32) {
      mxfp8_small_m_kernel<kNumWarps, kRows, kM, decltype(act)::value, decltype(fp32)::value>
          <<<blocks, kNumWarps * 32, smem_bytes, stream>>>(x, w, ws, out, M, N, K, sx, sw, sws, cs, inv_cs);
    };
    if (act_relu2) { out_fp32 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{}); }
    else { out_fp32 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}); }
  };
  if (M == 1) go(std::integral_constant<int, 1>{});
  else if (M <= 4) go(std::integral_constant<int, 4>{});
  else if (M <= 6) go(std::integral_constant<int, 6>{});
  else if (M <= 8) go(std::integral_constant<int, 8>{});
  else if (M <= 12) go(std::integral_constant<int, 12>{});
  else if (M <= 16) go(std::integral_constant<int, 16>{});
  else if (M <= 24) go(std::integral_constant<int, 24>{});
  else go(std::integral_constant<int, 32>{});
}

// ---------------------------------------------------------------------------
// 100%-BF16-activation staged TC kernel (M = 4..32, K % 128 == 0, zero input quant):
//   - 128B-coalesced cp.async.cg.L2::256B on FP8 W + cp.async.cg on BF16 X
//   - Zero BF16 weight SMEM: dequantizes 4 FP8s/lane directly into mma.bf16 B-regs
// ---------------------------------------------------------------------------
constexpr int kStagedBK = 128;
constexpr int kBf16ARowBytes = kStagedBK * 2;

template <int BM, int BN>
constexpr int bf16_stage_bytes() {
  return BM * kBf16ARowBytes + BN * kStagedBK;
}

template <int MT, int WM, int NT, int WN, int STAGES, bool ACT_RELU2, bool OUT_FP32>
__global__ void __launch_bounds__(WM * WN * 32, (STAGES * bf16_stage_bytes<WM * MT * 16, WN * NT * 8>() <= 33000) ? 3 : 2)
mxfp8_bf16_staged_kernel(
    void* __restrict__ out_ptr,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    int M, int N, int K, int64_t stride_x, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  constexpr int kThreads = WM * WN * 32;
  constexpr int BM = WM * MT * 16;
  constexpr int BN = WN * NT * 8;
  constexpr int kABytes = BM * kBf16ARowBytes;
  constexpr int kStage = bf16_stage_bytes<BM, BN>();

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, wm = warp / WN, wn = warp % WN;
  const int KC = K / kStagedBK;
  const int n_blk0 = blockIdx.x * BN;

  constexpr int kWRows = kThreads / 8;
  const int w_r0 = tid >> 3, w_k16 = tid & 7;
  const uint32_t w_off0 = w_r0 * kStagedBK + ((w_k16 ^ (w_r0 & 7)) << 4);

  constexpr int kARows = kThreads / 16;
  const int a_r0 = tid >> 4, a_k16 = tid & 15;

  const bool full_n = (n_blk0 + BN) <= N;
  auto load_w = [&](int c, int stage) {
    const uint32_t b_dst0 = sbase + stage * kStage + kABytes + w_off0;
    const int k0 = c * kStagedBK + (w_k16 << 4);
    if constexpr (BN < kWRows) {
      if (w_r0 < BN) {
        const int row = n_blk0 + w_r0;
        if (full_n) {
          cp_async16_w256(b_dst0, w + static_cast<int64_t>(row) * stride_w + k0);
        } else {
          const bool ok = row < N;
          cp_async16_pred(b_dst0, w + static_cast<int64_t>(ok ? row : 0) * stride_w + k0, ok);
        }
      }
    } else if (full_n) {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        cp_async16_w256(b_dst0 + i * (kWRows * kStagedBK), w + static_cast<int64_t>(row) * stride_w + k0);
      }
    } else {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        const bool ok = row < N;
        cp_async16_pred(b_dst0 + i * (kWRows * kStagedBK),
                        w + static_cast<int64_t>(ok ? row : 0) * stride_w + k0, ok);
      }
    }
  };

  auto load_a = [&](int c, int stage) {
    const uint32_t st_base = sbase + stage * kStage;
    const int k_elem = c * kStagedBK + (a_k16 << 3);
#pragma unroll
    for (int i = 0; i < BM / kARows; ++i) {
      const int r = a_r0 + i * kARows;
      const bool ok = r < M;
      cp_async16_pred(st_base + r * kBf16ARowBytes + ((a_k16 ^ (r & 7)) << 4),
                      x + static_cast<int64_t>(ok ? r : 0) * stride_x + k_elem, ok);
    }
  };

  float acc[MT][NT][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KC) {
      load_w(s, s);
      load_a(s, s);
    }
    cp_commit();
  }

  const int a_row_local = wm * MT * 16 + (lane & 7) + (((lane >> 3) & 1) * 8);
  const int a_k16_half = lane >> 4;
  const int a_swiz = a_row_local & 7;

  const int b_row_base = wn * NT * 8 + g;
  const int b_swiz = b_row_base & 7;
  const int b_byte0 = 2 * t;
  const int b_byte1 = 8 + 2 * t;

  int cur_stage = 0, nxt_stage = STAGES - 1;

  for (int c = 0; c < KC; ++c) {
    uint32_t sb_w[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = n_blk0 + b_row_base + nt * 8;
      sb_w[nt] = (row < N) ? __ldg(reinterpret_cast<const uint32_t*>(ws + static_cast<int64_t>(row) * stride_ws + c * 4)) : 0x7f7f7f7fu;
    }

    cp_wait<STAGES - 2>();
    __syncthreads();
    if (c + STAGES - 1 < KC) {
      load_w(c + STAGES - 1, nxt_stage);
      load_a(c + STAGES - 1, nxt_stage);
    }
    cp_commit();

    const uint32_t st = sbase + cur_stage * kStage;
    const uint32_t b_base = st + kABytes;
    cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == STAGES) ? 0 : (nxt_stage + 1);

#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      float w_sc[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        w_sc[nt] = e8m0_to_f32(static_cast<uint8_t>((sb_w[nt] >> (grp * 8)) & 0xFFu));
      }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k16_step = grp * 2 + sub;
        uint32_t b0_reg[NT], b1_reg[NT];
        const uint32_t b_col_off = static_cast<uint32_t>((k16_step ^ b_swiz) << 4);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t row_addr = b_base + (b_row_base + nt * 8) * kStagedBK + b_col_off;
          b0_reg[nt] = fp8x2_to_bf16x2_scaled(lds16(row_addr + b_byte0), w_sc[nt]);
          b1_reg[nt] = fp8x2_to_bf16x2_scaled(lds16(row_addr + b_byte1), w_sc[nt]);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t a_frag[4];
          const int a_k16_idx = k16_step * 2 + a_k16_half;
          ldmatrix_x4_u32(a_frag, st + (a_row_local + mt * 16) * kBf16ARowBytes + ((a_k16_idx ^ a_swiz) << 4));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k16_bf16(
                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                a_frag[0], a_frag[1], a_frag[2], a_frag[3], b0_reg[nt], b1_reg[nt],
                acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
          }
        }
      }
    }
  }
  cp_wait<0>();

  const int n_warp0 = n_blk0 + wn * NT * 8, m_warp0 = wm * MT * 16;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int m = m_warp0 + mt * 16 + g + half * 8;
      if (m < M) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = n_warp0 + nt * 8 + 2 * t;
          float v0 = acc[mt][nt][2 * half], v1 = acc[mt][nt][2 * half + 1];
          if constexpr (ACT_RELU2) {
            v0 = clamped_relu2(v0, clamp_scale, inv_clamp_scale);
            v1 = clamped_relu2(v1, clamp_scale, inv_clamp_scale);
          }
          if (((N & 1) == 0) && (n + 1 < N)) {
            if constexpr (OUT_FP32) {
              *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + static_cast<int64_t>(m) * N + n) = make_float2(v0, v1);
            } else {
              *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_ptr) + static_cast<int64_t>(m) * N + n) =
                  __floats2bfloat162_rn(v0, v1);
            }
          } else {
            if (n < N) store_elem<OUT_FP32>(out_ptr, static_cast<int64_t>(m) * N + n, v0);
            if (n + 1 < N) store_elem<OUT_FP32>(out_ptr, static_cast<int64_t>(m) * N + n + 1, v1);
          }
        }
      }
    }
}

template <int MT, int WM, int NT, int WN, int STAGES>
void dispatch_bf16_staged(
    const __nv_bfloat16* x, const uint8_t* w, const uint8_t* ws, void* out,
    int M, int N, int K, int64_t sx, int64_t sw, int64_t sws,
    bool act_relu2, float cs, bool out_fp32, cudaStream_t stream) {
  constexpr int BM = WM * MT * 16, BN = WN * NT * 8;
  constexpr int smem = STAGES * bf16_stage_bytes<BM, BN>();
  const int blocks = (N + BN - 1) / BN;
  const float inv_cs = act_relu2 ? (1.0f / cs) : 0.0f;
  auto launch = [&](auto act, auto fp32) {
    auto k = mxfp8_bf16_staged_kernel<MT, WM, NT, WN, STAGES, decltype(act)::value, decltype(fp32)::value>;
    ensure_max_dynamic_smem(k, smem);
    k<<<blocks, WM * WN * 32, smem, stream>>>(out, x, w, ws, M, N, K, sx, sw, sws, cs, inv_cs);
  };
  if (act_relu2) { out_fp32 ? launch(std::true_type{}, std::true_type{}) : launch(std::true_type{}, std::false_type{}); }
  else { out_fp32 ? launch(std::false_type{}, std::true_type{}) : launch(std::false_type{}, std::false_type{}); }
}

// ---------------------------------------------------------------------------
// Native SM120/121 block-32 MXFP8 x MXFP8 staged kernel (M = 1..64, K % 128 == 0, N % 32 == 0):
//   - Linear 2D E8M0 scales [M, K/32] & [N, K/32] (no 128-row swizzle padding)
//   - Zero scale SMEM (2-4 CTAs/SM occupancy!) + cp.async.cg.L2::256B + PDL
//   - OUT_MODE: 0=BF16, 1=FP32, 2=clamped_relu2->BF16, 3=fused clamped_relu2->MXFP8 (linear)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) quant_mxfp8_linear_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs,
    int M, int K, int64_t stride_x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int64_t G = K >> 5;
  const int64_t total_grps = static_cast<int64_t>(M) * G;
  const int64_t grp_global = static_cast<int64_t>(blockIdx.x) * 32 + (threadIdx.x >> 2);
  if (grp_global < total_grps) {
    const int64_t row = grp_global / G;
    const int64_t grp = grp_global - row * G;
    const int sub = threadIdx.x & 3;
    const int64_t col = grp * 32 + sub * 8;
    const uint4 ld = *reinterpret_cast<const uint4*>(x + row * stride_x + col);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
    float vals[8];
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b2[i]);
      vals[2 * i] = f.x;
      vals[2 * i + 1] = f.y;
      mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    const uint32_t mask = 0xfu << ((threadIdx.x & 31) & ~3);
    mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(mask, mx, 2));
    float inv;
    const int e8m0 = e8m0_from_amax(mx, inv);
    uint16_t fp8x2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      fp8x2[i] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
          make_float2(fminf(fmaxf(vals[2 * i] * inv, -448.0f), 448.0f),
                      fminf(fmaxf(vals[2 * i + 1] * inv, -448.0f), 448.0f)),
          __NV_SATFINITE, __NV_E4M3));
    }
    uint2 st;
    st.x = static_cast<uint32_t>(fp8x2[0]) | (static_cast<uint32_t>(fp8x2[1]) << 16);
    st.y = static_cast<uint32_t>(fp8x2[2]) | (static_cast<uint32_t>(fp8x2[3]) << 16);
    *reinterpret_cast<uint2*>(xq + row * K + col) = st;
    if (sub == 0) xs[row * G + grp] = static_cast<uint8_t>(e8m0);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <int BM, int BN>
constexpr int sm121_stage_bytes() {
  return (BM + BN) * kStagedBK;
}

template <int MT, int WM, int NT, int WN, int STAGES, int OUT_MODE>
__global__ void __launch_bounds__(WM * WN * 32, (STAGES * sm121_stage_bytes<WM * MT * 16, WN * NT * 8>() <= 33000) ? 3 : 2)
mxfp8_sm121_staged_kernel(
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_s,
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    int M, int N, int K,
    int64_t stride_xq, int64_t stride_xs, int64_t stride_w, int64_t stride_ws,
    float clamp_scale, float inv_clamp_scale) {
  static_assert(NT % 2 == 0, "NT must be even for ldmatrix_x4 on B");
  static_assert(OUT_MODE != 3 || NT == 4, "OUT_MODE == 3 requires NT == 4 (32 cols per warp)");
  constexpr int kThreads = WM * WN * 32;
  constexpr int BM = WM * MT * 16;
  constexpr int BN = WN * NT * 8;
  constexpr int kABytes = BM * kStagedBK;
  constexpr int kStage = sm121_stage_bytes<BM, BN>();
  constexpr int kRowsPerStep = kThreads / 8;
  static_assert(kRowsPerStep % 8 == 0 && BM % kRowsPerStep == 0, "BM must be multiple of kRowsPerStep");

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, wm = warp / WN, wn = warp % WN;
  const int KC = K / kStagedBK;
  const int n_blk0 = blockIdx.x * BN;

  const int ld_r0 = tid >> 3, ld_k16 = tid & 7;
  const uint32_t ld_off0 = ld_r0 * kStagedBK + ((ld_k16 ^ (ld_r0 & 7)) << 4);

  auto load_w = [&](int c, int stage) {
    const uint32_t b_dst0 = sbase + stage * kStage + kABytes + ld_off0;
    const int k0 = c * kStagedBK + (ld_k16 << 4);
    if constexpr (BN < kRowsPerStep) {
      if (ld_r0 < BN) {
        cp_async16_w256(b_dst0, w + static_cast<int64_t>(n_blk0 + ld_r0) * stride_w + k0);
      }
    } else {
#pragma unroll
      for (int i = 0; i < BN / kRowsPerStep; ++i) {
        cp_async16_w256(b_dst0 + i * (kRowsPerStep * kStagedBK),
                        w + static_cast<int64_t>(n_blk0 + ld_r0 + i * kRowsPerStep) * stride_w + k0);
      }
    }
  };

  auto load_a = [&](int c, int stage) {
    const uint32_t a_dst0 = sbase + stage * kStage + ld_off0;
    const int k0 = c * kStagedBK + (ld_k16 << 4);
#pragma unroll
    for (int i = 0; i < BM / kRowsPerStep; ++i) {
      const int r = ld_r0 + i * kRowsPerStep;
      const bool ok = r < M;
      cp_async16_pred(a_dst0 + i * (kRowsPerStep * kStagedBK),
                      xq + static_cast<int64_t>(ok ? r : 0) * stride_xq + k0, ok);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

  // PDL: prefetch stage 0 weights BEFORE waiting on producer of xq/xs!
  if (0 < KC) load_w(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  if (0 < KC) load_a(0, 0);
  cp_commit();
#pragma unroll
  for (int s = 1; s < STAGES - 1; ++s) {
    if (s < KC) {
      load_w(s, s);
      load_a(s, s);
    }
    cp_commit();
  }

  const int a_row_local = wm * MT * 16 + (lane & 7) + (((lane >> 3) & 1) * 8);
  const int a_k16_half = lane >> 4, a_swiz = a_row_local & 7;
  const int b_row_local = wn * NT * 8 + (lane & 7) + ((lane >> 4) * 8);
  const int b_k16_half = (lane >> 3) & 1, b_swiz = b_row_local & 7;
  const int sa_row_off = wm * MT * 16 + g + 8 * (t & 1);
  const int sb_row_off = n_blk0 + wn * NT * 8 + g;
  int cur_stage = 0, nxt_stage = STAGES - 1;

  for (int c = 0; c < KC; ++c) {
    uint32_t sa_w[MT], sb_w[NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int mr = sa_row_off + mt * 16;
      // Coherent load on activation scales xs (produced by preceding PDL kernel at static CUDA-graph addresses).
      sa_w[mt] = (mr < M) ? *reinterpret_cast<const uint32_t*>(xs + static_cast<int64_t>(mr) * stride_xs + c * 4) : 0x7f7f7f7fu;
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      sb_w[nt] = __ldg(reinterpret_cast<const uint32_t*>(ws + static_cast<int64_t>(sb_row_off + nt * 8) * stride_ws + c * 4));
    }
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (c + STAGES - 1 < KC) {
      load_w(c + STAGES - 1, nxt_stage);
      load_a(c + STAGES - 1, nxt_stage);
    }
    cp_commit();

    const uint32_t st = sbase + cur_stage * kStage;
    const uint32_t b_base = st + kABytes;
    cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == STAGES) ? 0 : (nxt_stage + 1);

#pragma unroll
    for (int step = 0; step < 4; ++step) {
      uint32_t b_frag[NT / 2][4];
#pragma unroll
      for (int np = 0; np < NT / 2; ++np) {
        const int r = b_row_local + np * 16;
        const int k16 = 2 * step + b_k16_half;
        ldmatrix_x4_u32(b_frag[np], b_base + r * kStagedBK + ((k16 ^ b_swiz) << 4));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t a_frag[4];
        const int r = a_row_local + mt * 16;
        const int k16 = 2 * step + a_k16_half;
        ldmatrix_x4_u32(a_frag, st + r * kStagedBK + ((k16 ^ a_swiz) << 4));
        const uint8_t sfa = static_cast<uint8_t>((sa_w[mt] >> (step * 8)) & 0xFFu);
#pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
          const uint8_t sfb0 = static_cast<uint8_t>((sb_w[2 * np] >> (step * 8)) & 0xFFu);
          const uint8_t sfb1 = static_cast<uint8_t>((sb_w[2 * np + 1] >> (step * 8)) & 0xFFu);
          mma_mxfp8_m16n8k32(acc[mt][2 * np], a_frag[0], a_frag[1], a_frag[2], a_frag[3], b_frag[np][0], b_frag[np][1], sfa, sfb0);
          mma_mxfp8_m16n8k32(acc[mt][2 * np + 1], a_frag[0], a_frag[1], a_frag[2], a_frag[3], b_frag[np][2], b_frag[np][3], sfa, sfb1);
        }
      }
    }
  }
  cp_wait<0>();

  const int n_warp0 = n_blk0 + wn * NT * 8, m_warp0 = wm * MT * 16;
  if constexpr (OUT_MODE == 3) {
    const int n_out_groups = N >> 5;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int m = m_warp0 + mt * 16 + g + half * 8;
        float h[4][2], amax = 0.0f;
        if (m < M) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            h[nt][0] = clamped_relu2_bf16_round(acc[mt][nt][2 * half], clamp_scale, inv_clamp_scale);
            h[nt][1] = clamped_relu2_bf16_round(acc[mt][nt][2 * half + 1], clamp_scale, inv_clamp_scale);
            amax = fmaxf(amax, fmaxf(h[nt][0], h[nt][1]));
          }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        if (m < M) {
          float inv;
          const int e8m0 = e8m0_from_amax(amax, inv);
          if (t == 0) out_s[static_cast<int64_t>(m) * n_out_groups + (n_warp0 >> 5)] = static_cast<uint8_t>(e8m0);
          uint8_t* dst = static_cast<uint8_t*>(out_ptr) + static_cast<int64_t>(m) * N + n_warp0 + 2 * t;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            *reinterpret_cast<__nv_fp8x2_storage_t*>(dst + nt * 8) =
                __nv_cvt_float2_to_fp8x2(make_float2(fminf(h[nt][0] * inv, 448.0f), fminf(h[nt][1] * inv, 448.0f)),
                                         __NV_SATFINITE, __NV_E4M3);
          }
        }
      }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int m = m_warp0 + mt * 16 + g + half * 8;
        if (m < M) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int n = n_warp0 + nt * 8 + 2 * t;
            float v0 = acc[mt][nt][2 * half], v1 = acc[mt][nt][2 * half + 1];
            if constexpr (OUT_MODE == 2) {
              v0 = clamped_relu2(v0, clamp_scale, inv_clamp_scale);
              v1 = clamped_relu2(v1, clamp_scale, inv_clamp_scale);
            }
            if constexpr (OUT_MODE == 1) {
              *reinterpret_cast<float2*>(static_cast<float*>(out_ptr) + static_cast<int64_t>(m) * N + n) = make_float2(v0, v1);
            } else {
              *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out_ptr) + static_cast<int64_t>(m) * N + n) =
                  __floats2bfloat162_rn(v0, v1);
            }
          }
        }
      }
  }
}

template <int MT, int WM, int NT, int WN, int STAGES, int OUT_MODE>
void launch_sm121(
    void* out_ptr, uint8_t* out_s,
    const uint8_t* xq, const uint8_t* xs, const uint8_t* w, const uint8_t* ws,
    int M, int N, int K,
    int64_t sxq, int64_t sxs, int64_t sw, int64_t sws,
    float cs, cudaStream_t stream) {
  constexpr int BM = WM * MT * 16, BN = WN * NT * 8;
  static_assert(BN == 16 || BN == 32, "BN must divide 32 (enforced by N % 32 == 0)");
  constexpr int smem = STAGES * sm121_stage_bytes<BM, BN>();
  auto k = mxfp8_sm121_staged_kernel<MT, WM, NT, WN, STAGES, OUT_MODE>;
  ensure_max_dynamic_smem(k, smem);
  const float inv_cs = (OUT_MODE >= 2) ? (1.0f / cs) : 0.0f;
  C10_CUDA_CHECK(launch_pdl(
      k, dim3(N / BN), dim3(WM * WN * 32), smem, stream,
      out_ptr, out_s, xq, xs, w, ws, M, N, K, sxq, sxs, sw, sws, cs, inv_cs));
}

template <int MT, int WM, int NT, int WN, int STAGES>
void dispatch_sm121_mode(
    void* out_ptr, uint8_t* out_s,
    const uint8_t* xq, const uint8_t* xs, const uint8_t* w, const uint8_t* ws,
    int M, int N, int K,
    int64_t sxq, int64_t sxs, int64_t sw, int64_t sws,
    int out_mode, float cs, cudaStream_t stream) {
  if (out_mode == 0) launch_sm121<MT, WM, NT, WN, STAGES, 0>(out_ptr, out_s, xq, xs, w, ws, M, N, K, sxq, sxs, sw, sws, cs, stream);
  else if (out_mode == 1) launch_sm121<MT, WM, NT, WN, STAGES, 1>(out_ptr, out_s, xq, xs, w, ws, M, N, K, sxq, sxs, sw, sws, cs, stream);
  else if (out_mode == 2) launch_sm121<MT, WM, NT, WN, STAGES, 2>(out_ptr, out_s, xq, xs, w, ws, M, N, K, sxq, sxs, sw, sws, cs, stream);
  else if constexpr (NT == 4) launch_sm121<MT, WM, NT, WN, STAGES, 3>(out_ptr, out_s, xq, xs, w, ws, M, N, K, sxq, sxs, sw, sws, cs, stream);
}

}  // namespace

torch::Tensor mxfp8_small_m(
    torch::Tensor x, torch::Tensor w, torch::Tensor ws, bool act_relu2, double clamp_scale, bool out_fp32) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && ws.is_cuda() &&
              w.device() == x.device() && ws.device() == x.device());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kFloat8_e4m3fn && ws.dtype() == torch::kUInt8);
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && ws.dim() == 2 && x.stride(1) == 1 && w.stride(1) == 1 && ws.stride(1) == 1);
  const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1)), N = static_cast<int>(w.size(0));
  TORCH_CHECK(w.size(1) == K && ws.size(0) == N && ws.size(1) == K / 32 && K % 32 == 0 && M >= 0 && M <= kMaxM);
  TORCH_CHECK(!act_relu2 || clamp_scale > 0.0, "mxfp8_small_m: clamp_scale must be positive when act_relu2 is enabled");
  auto out = torch::empty({M, N}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
  if (M == 0 || N == 0) return out;
  if (K == 0) {
    out.zero_();
    return out;
  }

  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (x.stride(0) & 7) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0 && (w.stride(0) & 15) == 0);

  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* ws_ptr = ws.data_ptr<uint8_t>();
  void* out_ptr = out.data_ptr();
  const int64_t sx = x.stride(0), sw = w.stride(0), sws = ws.stride(0);
  const float cs = static_cast<float>(clamp_scale);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  const bool can_bf16_staged =
      device_cc_major() >= 8 && ((K & 127) == 0) && ((sws & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(ws_ptr) & 3) == 0);

  if (can_bf16_staged && M >= 5) {
    if (M <= 16) {
      if (N <= 1024)       dispatch_bf16_staged<1, 1, 1, 2, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else if (K <= 1024 || N >= 8192)
                           dispatch_bf16_staged<1, 1, 2, 4, 3>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                 dispatch_bf16_staged<1, 1, 1, 4, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    } else {
      if (K <= 1024 || N <= 1024)
                           dispatch_bf16_staged<1, 2, 2, 2, 3>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                 dispatch_bf16_staged<1, 2, 2, 2, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    }
  } else if (M >= 9 && (K & 63) == 0) {
    if (M <= 16) {
      if (N <= 1536)      dispatch_tc<4, 1, 1, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else if (N < 16384) dispatch_tc<4, 1, 1, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                dispatch_tc<8, 2, 1, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    } else {
      if (N <= 1536)      dispatch_tc<4, 1, 2, 4>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else if (N < 16384) dispatch_tc<4, 1, 2, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
      else                dispatch_tc<8, 2, 2, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
    }
  } else if (N <= 1536) {
    dispatch_m<4, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  } else if (N >= 8192 && M <= 16) {
    dispatch_m<8, 2>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  } else {
    dispatch_m<8, 1>(x_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, sx, sw, sws, act_relu2, cs, out_fp32, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::vector<torch::Tensor> quant_mxfp8_linear(torch::Tensor x) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1));
  TORCH_CHECK(K % 32 == 0);
  auto xq = torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
  auto xs = torch::empty({M, K / 32}, x.options().dtype(torch::kUInt8));
  if (M == 0 || K == 0) return {xq, xs};
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (x.stride(0) & 7) == 0);
  const int64_t total_grps = static_cast<int64_t>(M) * (K / 32);
  const int64_t blocks = (total_grps + 31) / 32;
  TORCH_CHECK(blocks <= std::numeric_limits<unsigned int>::max(), "quant_mxfp8_linear: grid overflow");
  C10_CUDA_CHECK(launch_pdl(
      quant_mxfp8_linear_kernel, dim3(static_cast<unsigned int>(blocks)), dim3(128), 0, c10::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<uint8_t*>(xq.data_ptr()), static_cast<uint8_t*>(xs.data_ptr()), M, K, x.stride(0)));
  return {xq, xs};
}

std::vector<torch::Tensor> mxfp8_sm121_gemm(
    torch::Tensor xq, torch::Tensor xs, torch::Tensor w, torch::Tensor ws,
    int64_t out_mode, double clamp_scale) {
  const c10::cuda::CUDAGuard guard(xq.device());
  TORCH_CHECK(device_cc_major() >= 12, "mxfp8_sm121_gemm requires SM120/SM121");
  TORCH_CHECK(xq.is_cuda() && xs.is_cuda() && w.is_cuda() && ws.is_cuda() &&
              xs.device() == xq.device() && w.device() == xq.device() && ws.device() == xq.device());
  TORCH_CHECK(xq.dtype() == torch::kFloat8_e4m3fn && xs.dtype() == torch::kUInt8 &&
              w.dtype() == torch::kFloat8_e4m3fn && ws.dtype() == torch::kUInt8);
  TORCH_CHECK(xq.dim() == 2 && xs.dim() == 2 && w.dim() == 2 && ws.dim() == 2);
  TORCH_CHECK(xq.stride(1) == 1 && xs.stride(1) == 1 && w.stride(1) == 1 && ws.stride(1) == 1);
  const int M = static_cast<int>(xq.size(0)), K = static_cast<int>(xq.size(1)), N = static_cast<int>(w.size(0));
  TORCH_CHECK(M >= 0 && M <= 64 && K > 0 && (K & 127) == 0 && (N & 31) == 0 && w.size(1) == K);
  TORCH_CHECK(xs.size(0) == M && xs.size(1) == K / 32 && ws.size(0) == N && ws.size(1) == K / 32);
  TORCH_CHECK(out_mode >= 0 && out_mode <= 3);
  TORCH_CHECK(out_mode < 2 || clamp_scale > 0.0, "mxfp8_sm121_gemm: clamp_scale must be positive when clamped_relu2 is enabled");

  torch::Tensor out, out_s;
  if (out_mode == 3) {
    out = torch::empty({M, N}, xq.options().dtype(torch::kFloat8_e4m3fn));
    out_s = torch::empty({M, N / 32}, xq.options().dtype(torch::kUInt8));
  } else {
    out = torch::empty({M, N}, xq.options().dtype(out_mode == 1 ? torch::kFloat32 : torch::kBFloat16));
    out_s = torch::empty({0}, xq.options().dtype(torch::kUInt8));
  }
  if (M == 0 || N == 0) return {out, out_s};

  TORCH_CHECK((reinterpret_cast<uintptr_t>(xq.data_ptr()) & 15) == 0 && (xq.stride(0) & 15) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0 && (w.stride(0) & 15) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(xs.data_ptr()) & 3) == 0 && (xs.stride(0) & 3) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(ws.data_ptr()) & 3) == 0 && (ws.stride(0) & 3) == 0);

  void* op = out.data_ptr();
  uint8_t* os = out_s.numel() ? static_cast<uint8_t*>(out_s.data_ptr()) : nullptr;
  const auto* xqp = static_cast<const uint8_t*>(xq.data_ptr());
  const auto* xsp = xs.data_ptr<uint8_t>();
  const auto* wp = static_cast<const uint8_t*>(w.data_ptr());
  const auto* wsp = ws.data_ptr<uint8_t>();
  const int64_t sxq = xq.stride(0), sxs = xs.stride(0), sw = w.stride(0), sws = ws.stride(0);
  const float cs = static_cast<float>(clamp_scale);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int om = static_cast<int>(out_mode);

  if (M <= 16 && om != 3) {
    dispatch_sm121_mode<1, 1, 2, 2, 4>(op, os, xqp, xsp, wp, wsp, M, N, K, sxq, sxs, sw, sws, om, cs, stream);
  } else if (M <= 32) {
    if (N <= 1024 && om != 3) {
      dispatch_sm121_mode<1, 2, 2, 1, 4>(op, os, xqp, xsp, wp, wsp, M, N, K, sxq, sxs, sw, sws, om, cs, stream);
    } else {
      dispatch_sm121_mode<1, 2, 4, 1, 4>(op, os, xqp, xsp, wp, wsp, M, N, K, sxq, sxs, sw, sws, om, cs, stream);
    }
  } else {
    if (N <= 1024 && om != 3) {
      dispatch_sm121_mode<1, 4, 2, 1, 4>(op, os, xqp, xsp, wp, wsp, M, N, K, sxq, sxs, sw, sws, om, cs, stream);
    } else {
      dispatch_sm121_mode<1, 4, 4, 1, 4>(op, os, xqp, xsp, wp, wsp, M, N, K, sxq, sxs, sw, sws, om, cs, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, out_s};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp8_small_m", &mxfp8_small_m, "Small-M BF16-act MXFP8 GEMV/GEMM with optional clamped_relu2");
  m.def("quant_mxfp8_linear", &quant_mxfp8_linear, "Vectorized BF16 -> MXFP8 quantization with linear 2D E8M0 scales");
  m.def("mxfp8_sm121_gemm", &mxfp8_sm121_gemm, "SM120/121 block-32 MXFP8 GEMM (M<=64) with optional fused clamped_relu2 -> MXFP8");
}
