// Flash-Next's HyperConnection.mix for 5-16 rows on BF16 tensor cores (mma m16n8k16), the same two stages as
// hyper_mix_cuda.cu: each warp computes 16 output rows as two MMAs that share one A fragment, and 16-byte streaming
// weight loads are double-buffered under the MMAs. Activations stay BF16 (no FP8 activation rounding).

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <cstdlib>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

constexpr int kSplitK = 8;

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(const uint16_t raw2) {
  const __nv_fp8x2_e4m3 w2 = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&raw2);
  const float2 f = static_cast<float2>(w2);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ void unpack_b_step(
    const uint4 wv, const int g, const int t, const int step, uint32_t& b0, uint32_t& b1) {
  const int src = g * 4 + step;
  const uint32_t sx = __shfl_sync(0xffffffff, wv.x, src);
  const uint32_t sy = __shfl_sync(0xffffffff, wv.y, src);
  const uint32_t sz = __shfl_sync(0xffffffff, wv.z, src);
  const uint32_t sw = __shfl_sync(0xffffffff, wv.w, src);
  const uint32_t p0 = (t < 2) ? sx : sy;
  const uint32_t p1 = (t < 2) ? sz : sw;
  const uint16_t wb0 = (t & 1) ? static_cast<uint16_t>(p0 >> 16) : static_cast<uint16_t>(p0 & 0xFFFFu);
  const uint16_t wb1 = (t & 1) ? static_cast<uint16_t>(p1 >> 16) : static_cast<uint16_t>(p1 & 0xFFFFu);
  b0 = fp8x2_to_bf16x2_u32(wb0);
  b1 = fp8x2_to_bf16x2_u32(wb1);
}

// Kernel 1: [M, K] BF16 x [N_down, K]^T FP8 -> [kSplitK, M, N_down] FP32
// 2x N-tiling: each block owns 16 output rows (n0..n0+15), Grid = (N_down / 16 = 20, kSplitK = 8) = 160 blocks, 4 warps per block.
__global__ void __launch_bounds__(128) hyper_down_tc_kernel(
    float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const int M,
    const int N_down,
    const int K) {
  const int n0 = blockIdx.x * 16;
  const int sk = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int k_per_split = K / kSplitK;  // 1280 for K=10240, kSplitK=8
  const int k_begin = sk * k_per_split + warp * 64;
  const int k_end = (sk + 1) * k_per_split;

  const uint8_t* w_row0 = w + static_cast<size_t>(n0 + g) * K;
  const uint8_t* w_row1 = w + static_cast<size_t>(n0 + 8 + g) * K;
  const bool ok0 = g < M;
  const bool ok1 = (g + 8) < M;
  const __nv_bfloat16* x_r0 = x + static_cast<size_t>(ok0 ? g : 0) * K;
  const __nv_bfloat16* x_r1 = x + static_cast<size_t>(ok1 ? (g + 8) : 0) * K;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  // Prefetch first weight chunk before the main loop
  uint4 wv0_cur = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k_begin + t * 16));
  uint4 wv1_cur = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k_begin + t * 16));

  for (int k = k_begin; k < k_end; k += 256) {
    uint4 wv0_nxt, wv1_nxt;
    if (k + 256 < k_end) {
      wv0_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k + 256 + t * 16));
      wv1_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k + 256 + t * 16));
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ks = k + step * 16;
      uint32_t a[4];
      a[0] = ok0 ? *reinterpret_cast<const uint32_t*>(x_r0 + ks + 2 * t) : 0u;
      a[1] = ok1 ? *reinterpret_cast<const uint32_t*>(x_r1 + ks + 2 * t) : 0u;
      a[2] = ok0 ? *reinterpret_cast<const uint32_t*>(x_r0 + ks + 8 + 2 * t) : 0u;
      a[3] = ok1 ? *reinterpret_cast<const uint32_t*>(x_r1 + ks + 8 + 2 * t) : 0u;

      uint32_t b0, b1;
      unpack_b_step(wv0_cur, g, t, step, b0, b1);
      mma_bf16(acc0, a, b0, b1);
      unpack_b_step(wv1_cur, g, t, step, b0, b1);
      mma_bf16(acc1, a, b0, b1);
    }
    wv0_cur = wv0_nxt;
    wv1_cur = wv1_nxt;
  }

  __shared__ float smem[4][16][16];  // 4 KB
  smem[warp][g][2 * t] = acc0[0];
  smem[warp][g][2 * t + 1] = acc0[1];
  smem[warp][g + 8][2 * t] = acc0[2];
  smem[warp][g + 8][2 * t + 1] = acc0[3];
  smem[warp][g][8 + 2 * t] = acc1[0];
  smem[warp][g][8 + 2 * t + 1] = acc1[1];
  smem[warp][g + 8][8 + 2 * t] = acc1[2];
  smem[warp][g + 8][8 + 2 * t + 1] = acc1[3];
  __syncthreads();

  for (int idx = threadIdx.x; idx < M * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const float sum = smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c];
    partials[(static_cast<size_t>(sk) * M + r) * N_down + n0 + c] = sum;
  }
}

// Kernel 2: 2x N-tiling per block (16 columns c0..c0+15), 4 warps = 4 streams s=0..3, double-buffered uint4 __ldcs.
// Grid: H / 16 = 160 blocks (3.33 waves on 48 SMs), 4 warps (128 threads) per block.
template <int K_RANK>
__global__ void __launch_bounds__(128) hyper_up_gate_mean_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ partials,
    const float* __restrict__ s_down,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ s_up,
    const __nv_bfloat16* __restrict__ normed,
    const int M,
    const int H) {
  __shared__ __align__(16) __nv_bfloat16 sd[16 * K_RANK];  // 10 KB

  const int c0 = blockIdx.x * 16;
  const int s = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint8_t* w_row0 = w_up + static_cast<size_t>(s * H + c0 + g) * K_RANK;
  const uint8_t* w_row1 = w_up + static_cast<size_t>(s * H + c0 + 8 + g) * K_RANK;

  // Prefetch first weight chunk before consuming Kernel 1 partials.
  uint4 wv0_cur = __ldcs(reinterpret_cast<const uint4*>(w_row0 + t * 16));
  uint4 wv1_cur = __ldcs(reinterpret_cast<const uint4*>(w_row1 + t * 16));
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  const int tid = threadIdx.x;
  const float sd_sc = *s_down;
  const int total_elems = M * K_RANK;
  const size_t split_stride = static_cast<size_t>(M) * K_RANK;
  for (int i = tid; i < total_elems; i += 128) {
    float v = 0.0f;
#pragma unroll
    for (int sk = 0; sk < kSplitK; ++sk) v += partials[sk * split_stride + i];
    v *= sd_sc;
    sd[i] = __float2bfloat16(v / (1.0f + __expf(-v)));
  }
  __syncthreads();

  const bool ok0 = g < M;
  const bool ok1 = (g + 8) < M;
  const __nv_bfloat16* a_r0 = sd + static_cast<size_t>(ok0 ? g : 0) * K_RANK;
  const __nv_bfloat16* a_r1 = sd + static_cast<size_t>(ok1 ? (g + 8) : 0) * K_RANK;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int k = 0; k < K_RANK; k += 64) {
    uint4 wv0_nxt, wv1_nxt;
    if (k + 64 < K_RANK) {
      wv0_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k + 64 + t * 16));
      wv1_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k + 64 + t * 16));
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ks = k + step * 16;
      uint32_t a[4];
      a[0] = ok0 ? *reinterpret_cast<const uint32_t*>(a_r0 + ks + 2 * t) : 0u;
      a[1] = ok1 ? *reinterpret_cast<const uint32_t*>(a_r1 + ks + 2 * t) : 0u;
      a[2] = ok0 ? *reinterpret_cast<const uint32_t*>(a_r0 + ks + 8 + 2 * t) : 0u;
      a[3] = ok1 ? *reinterpret_cast<const uint32_t*>(a_r1 + ks + 8 + 2 * t) : 0u;

      uint32_t b0, b1;
      unpack_b_step(wv0_cur, g, t, step, b0, b1);
      mma_bf16(acc0, a, b0, b1);
      unpack_b_step(wv1_cur, g, t, step, b0, b1);
      mma_bf16(acc1, a, b0, b1);
    }
    wv0_cur = wv0_nxt;
    wv1_cur = wv1_nxt;
  }

  const float su_sc = *s_up;
  __shared__ float smem[4][16][16];  // 4 KB
  const int col0 = 2 * t;
  const int col1 = 2 * t + 1;
  if (ok0) {
    const size_t base0 = static_cast<size_t>(g) * (4 * H) + static_cast<size_t>(s) * H + c0;
    smem[s][g][col0] = (1.0f / (1.0f + __expf(-(acc0[0] * su_sc)))) * __bfloat162float(normed[base0 + col0]);
    smem[s][g][col1] = (1.0f / (1.0f + __expf(-(acc0[1] * su_sc)))) * __bfloat162float(normed[base0 + col1]);
    smem[s][g][8 + col0] = (1.0f / (1.0f + __expf(-(acc1[0] * su_sc)))) * __bfloat162float(normed[base0 + 8 + col0]);
    smem[s][g][8 + col1] = (1.0f / (1.0f + __expf(-(acc1[1] * su_sc)))) * __bfloat162float(normed[base0 + 8 + col1]);
  }
  if (ok1) {
    const size_t base1 = static_cast<size_t>(g + 8) * (4 * H) + static_cast<size_t>(s) * H + c0;
    smem[s][g + 8][col0] = (1.0f / (1.0f + __expf(-(acc0[2] * su_sc)))) * __bfloat162float(normed[base1 + col0]);
    smem[s][g + 8][col1] = (1.0f / (1.0f + __expf(-(acc0[3] * su_sc)))) * __bfloat162float(normed[base1 + col1]);
    smem[s][g + 8][8 + col0] = (1.0f / (1.0f + __expf(-(acc1[2] * su_sc)))) * __bfloat162float(normed[base1 + 8 + col0]);
    smem[s][g + 8][8 + col1] = (1.0f / (1.0f + __expf(-(acc1[3] * su_sc)))) * __bfloat162float(normed[base1 + 8 + col1]);
  }
  __syncthreads();

  for (int idx = tid; idx < M * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const float avg = 0.25f * (smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c]);
    out[static_cast<size_t>(r) * H + c0 + c] = __float2bfloat16(avg);
  }
}


// mma helper with scalar args matching nvfp4_tc's operand order (a0..a3 weights, b0/b1 activations).
__device__ __forceinline__ void mma_bf16w(float d[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
                                          const uint32_t b0, const uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// NVFP4 weight versions of the two stages: weights are pre-packed with nvfp4_tc.quantize_and_pack
// (w_pack uint8 [N/16, K/64, 32, 16], sf_pack uint32 [N/16, K/64, 16]) and the MMA A operand is the
// weight tile, exactly as nvfp4_tc.cu. Activations stay BF16.

__device__ __forceinline__ float e2m1_f32(uint32_t nib) {
  const uint32_t sign = (nib & 8u) << 28;
  const uint32_t mag = nib & 7u;
  const uint32_t bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3f000000u : (0x3f000000u + (mag << 22)));
  return __uint_as_float(sign | bits);
}

__device__ __forceinline__ uint32_t nv4_pair_bf16x2(uint32_t byte, float sf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte & 0xFFu), __NV_E2M1);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * sf, f.y * sf);
#else
  const __nv_bfloat162 v = __floats2bfloat162_rn(
      e2m1_f32(byte & 0xFu) * sf,
      e2m1_f32((byte >> 4) & 0xFu) * sf);
#endif
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fp8e4m3_f32(uint32_t raw) {
  const uint8_t b = static_cast<uint8_t>(raw & 0xFFu);
  const __nv_fp8_e4m3 v = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
  return static_cast<float>(v);
}

// Kernel 1: [M, K] BF16 x [N_down, K]^T NVFP4 -> [2 * kSplitKNv4, M, N_down] FP32 partials.
// Grid = (N_down / 16, 4), 8 warps per block (64 blocks on SM121: 1.316ms/81 cold vs 2.037ms for 4-warp).
constexpr int kSplitKNv4 = 4;

template <int NT, int PFA = 0>
__global__ void __launch_bounds__(256) hyper_down_nvfp4_tc_kernel(
    float* __restrict__ partials,
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_pack,
    const uint32_t* __restrict__ sf_pack,
    int M, int N_down, int K) {
  const int tile_n = blockIdx.x;
  const int sk = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int steps_total = K >> 6;
  const int steps_per_split = steps_total / kSplitKNv4;
  const int steps_per_warp = steps_per_split >> 3;
  const int s0 = sk * steps_per_split + warp * steps_per_warp;
  const int s1 = s0 + steps_per_warp;

  const size_t tile_base = static_cast<size_t>(tile_n) * steps_total;
  const uint4* wp = w_pack + (tile_base + s0) * 32 + lane;
  const uint32_t* sfp = sf_pack + (tile_base + s0) * 16 + (lane & 15);

  // PFA > 0 (HIBANA_HYPER_PF=1): all PFA k-steps of the warp's weights in flight before the dependency wait, the same
  // MMAs in the same order (bitwise the PFA = 0 kernel's).
  uint4 w_cur;
  uint32_t sf_cur = 0u;
  uint4 wa[PFA > 0 ? PFA : 1];
  uint32_t sfa[PFA > 0 ? PFA : 1];
  if constexpr (PFA > 0) {
#pragma unroll
    for (int i = 0; i < PFA; ++i) {
      wa[i] = __ldcs(wp + 32 * i);
      sfa[i] = (lane < 16) ? __ldcs(sfp + 16 * i) : 0u;
    }
  } else {
    w_cur = __ldcs(wp);
    sf_cur = (lane < 16) ? __ldcs(sfp) : 0u;
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  const uint16_t* x_row[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    x_row[nt] = (m < M) ? (x + static_cast<size_t>(m) * K) : nullptr;
  }

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
  }

#pragma unroll
  for (int si = 0; si < (PFA > 0 ? PFA : s1 - s0); ++si) {
    const int st = s0 + si;
    uint4 w_next;
    uint32_t sf_next = 0u;
    if constexpr (PFA > 0) {
      w_cur = wa[si];
      sf_cur = sfa[si];
    } else if (st + 1 < s1) {
      w_next = __ldcs(wp + 32);
      if (lane < 16) sf_next = __ldcs(sfp + 16);
    }
    const uint32_t sf0_word = __shfl_sync(0xffffffffu, sf_cur, g);
    const uint32_t sf1_word = __shfl_sync(0xffffffffu, sf_cur, g + 8);
    const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    const int k_base = (st << 6) + (t << 1);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const float sc0 = fp8e4m3_f32(sf0_word >> (sub * 8));
      const float sc1 = fp8e4m3_f32(sf1_word >> (sub * 8));
      const uint32_t packed = words[sub];
      const uint32_t a0 = nv4_pair_bf16x2(packed, sc0);
      const uint32_t a1 = nv4_pair_bf16x2(packed >> 8, sc1);
      const uint32_t a2 = nv4_pair_bf16x2(packed >> 16, sc0);
      const uint32_t a3 = nv4_pair_bf16x2(packed >> 24, sc1);
      const int k_off = k_base + (sub << 4);

#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t b0 = 0u, b1 = 0u;
        if (x_row[nt] != nullptr) {
          b0 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off);
          b1 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8);
        }
        mma_bf16w(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    if constexpr (PFA == 0) {
      w_cur = w_next;
      sf_cur = sf_next;
      wp += 32;
      sfp += 16;
    }
  }

  __shared__ float red[8][16][16];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c0 = nt * 8 + (t << 1);
    red[warp][g][c0] = acc[nt][0];
    red[warp][g][c0 + 1] = acc[nt][1];
    red[warp][g + 8][c0] = acc[nt][2];
    red[warp][g + 8][c0 + 1] = acc[nt][3];
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  const int row0 = tile_n * 16;
  for (int idx = threadIdx.x; idx < 16 * M; idx += 256) {
    const int r = idx & 15;
    const int m = idx >> 4;
    const float sum0 = red[0][r][m] + red[1][r][m] + red[2][r][m] + red[3][r][m];
    const float sum1 = red[4][r][m] + red[5][r][m] + red[6][r][m] + red[7][r][m];
    partials[(static_cast<size_t>(2 * sk) * M + m) * N_down + row0 + r] = sum0;
    partials[(static_cast<size_t>(2 * sk + 1) * M + m) * N_down + row0 + r] = sum1;
  }
}

// Stage 1b: reduce the 8 down partials once and apply SiLU -> [M, rank] BF16 (5 KB).
template <int K_RANK>
__global__ void __launch_bounds__(128) hyper_reduce_silu_kernel(
    __nv_bfloat16* __restrict__ sd_out,
    const float* __restrict__ partials,
    const float* __restrict__ inv_gs_down,
    int M) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int m = blockIdx.x;
  const float dsc = *inv_gs_down;
  const size_t split_stride = (static_cast<size_t>(M) * K_RANK) >> 2;
  const size_t row_off = (static_cast<size_t>(m) * K_RANK) >> 2;
  const float4* p4 = reinterpret_cast<const float4*>(partials);
  uint2* out4 = reinterpret_cast<uint2*>(sd_out);
  const int c4 = threadIdx.x;
  if (c4 < (K_RANK >> 2)) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sk = 0; sk < 2 * kSplitKNv4; ++sk) {
      const float4 v = p4[sk * split_stride + row_off + c4];
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc.x *= dsc; acc.y *= dsc; acc.z *= dsc; acc.w *= dsc;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x / (1.0f + __expf(-acc.x)), acc.y / (1.0f + __expf(-acc.y)));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z / (1.0f + __expf(-acc.z)), acc.w / (1.0f + __expf(-acc.w)));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&b0);
    packed.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4[row_off + c4] = packed;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Kernel 2: load pre-reduced sd [M, K_RANK] BF16 (5 KB, L2 hit), then [M, K_RANK] x up [4H, K_RANK]^T NVFP4 per stream,
// sigmoid gate by normed and average over the 4 streams. Grid = H / 16 (128 blocks -> no 48+16 tail wave), 4 warps = 4 streams, PDL.
template <int K_RANK, int NT, int PFA = 0>
__global__ void __launch_bounds__(128) hyper_up_gate_mean_nvfp4_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ sd_in,
    const uint4* __restrict__ w_pack,
    const uint32_t* __restrict__ sf_pack,
    const float* __restrict__ inv_gs_up,
    const uint16_t* __restrict__ normed,
    int M, int H) {
  __shared__ __align__(16) __nv_bfloat16 sd[16 * K_RANK];

  const int s = threadIdx.x >> 5;
  const int c0 = blockIdx.x * 16;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile_n = (s * H + c0) >> 4;
  const int steps_total = K_RANK >> 6;
  const size_t tile_base = static_cast<size_t>(tile_n) * steps_total;
  const uint4* wp = w_pack + tile_base * 32 + lane;
  const uint32_t* sfp = sf_pack + tile_base * 16 + (lane & 15);

  // PFA > 0 (HIBANA_HYPER_PF=1): all PFA k-steps of the warp's weights in flight before the dependency wait, the same
  // MMAs in the same order (bitwise the PFA = 0 kernel's).
  uint4 w_cur;
  uint32_t sf_cur = 0u;
  uint4 wa[PFA > 0 ? PFA : 1];
  uint32_t sfa[PFA > 0 ? PFA : 1];
  if constexpr (PFA > 0) {
#pragma unroll
    for (int i = 0; i < PFA; ++i) {
      wa[i] = __ldcs(wp + 32 * i);
      sfa[i] = (lane < 16) ? __ldcs(sfp + 16 * i) : 0u;
    }
  } else {
    w_cur = __ldcs(wp);
    sf_cur = (lane < 16) ? __ldcs(sfp) : 0u;
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  const int tid = threadIdx.x;
  const int n_vec = (M * K_RANK) >> 3;  // 8 bf16 = 1 uint4 (K_RANK is 256 or 320, multiple of 8)
  const uint4* sd_src = reinterpret_cast<const uint4*>(sd_in);
  uint4* sd_dst = reinterpret_cast<uint4*>(sd);
  for (int i = tid; i < n_vec; i += 128) sd_dst[i] = sd_src[i];
  __syncthreads();

  const uint16_t* x_row[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    x_row[nt] = (m < M) ? reinterpret_cast<const uint16_t*>(sd + static_cast<size_t>(m) * K_RANK) : nullptr;
  }

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
  }

#pragma unroll
  for (int st = 0; st < steps_total; ++st) {
    uint4 w_next;
    uint32_t sf_next = 0u;
    if constexpr (PFA > 0) {
      w_cur = wa[st];
      sf_cur = sfa[st];
    } else if (st + 1 < steps_total) {
      w_next = __ldcs(wp + 32);
      if (lane < 16) sf_next = __ldcs(sfp + 16);
    }
    const uint32_t sf0_word = __shfl_sync(0xffffffffu, sf_cur, g);
    const uint32_t sf1_word = __shfl_sync(0xffffffffu, sf_cur, g + 8);
    const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    const int k_base = (st << 6) + (t << 1);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const float sc0 = fp8e4m3_f32(sf0_word >> (sub * 8));
      const float sc1 = fp8e4m3_f32(sf1_word >> (sub * 8));
      const uint32_t packed = words[sub];
      const uint32_t a0 = nv4_pair_bf16x2(packed, sc0);
      const uint32_t a1 = nv4_pair_bf16x2(packed >> 8, sc1);
      const uint32_t a2 = nv4_pair_bf16x2(packed >> 16, sc0);
      const uint32_t a3 = nv4_pair_bf16x2(packed >> 24, sc1);
      const int k_off = k_base + (sub << 4);

#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t b0 = 0u, b1 = 0u;
        if (x_row[nt] != nullptr) {
          b0 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off);
          b1 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8);
        }
        mma_bf16w(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    if constexpr (PFA == 0) {
      w_cur = w_next;
      sf_cur = sf_next;
      wp += 32;
      sfp += 16;
    }
  }

  const float su = *inv_gs_up;
  __shared__ float smem[4][16][16];
  const size_t ncol = static_cast<size_t>(4) * H;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m0 = nt * 8 + (t << 1);
    const int m1 = m0 + 1;
    if (m0 < M) {
      const size_t base = static_cast<size_t>(m0) * ncol + static_cast<size_t>(s) * H + c0;
      smem[s][m0][g] = (1.0f / (1.0f + __expf(-(acc[nt][0] * su)))) * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(normed + base + g));
      smem[s][m0][g + 8] = (1.0f / (1.0f + __expf(-(acc[nt][2] * su)))) * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(normed + base + g + 8));
    }
    if (m1 < M) {
      const size_t base = static_cast<size_t>(m1) * ncol + static_cast<size_t>(s) * H + c0;
      smem[s][m1][g] = (1.0f / (1.0f + __expf(-(acc[nt][1] * su)))) * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(normed + base + g));
      smem[s][m1][g + 8] = (1.0f / (1.0f + __expf(-(acc[nt][3] * su)))) * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(normed + base + g + 8));
    }
  }
  __syncthreads();

  for (int idx = tid; idx < M * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const float avg = 0.25f * (smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c]);
    out[static_cast<size_t>(r) * H + c0 + c] = __float2bfloat16(avg);
  }
}

torch::Tensor hyper_mix_nvfp4_tc(
    torch::Tensor normed,
    torch::Tensor w_down_pack,
    torch::Tensor sf_down_pack,
    torch::Tensor inv_gs_down,
    torch::Tensor w_up_pack,
    torch::Tensor sf_up_pack,
    torch::Tensor inv_gs_up,
    int64_t hidden) {
  const int M = static_cast<int>(normed.size(0));
  const int K = static_cast<int>(normed.size(1));
  const int H = static_cast<int>(hidden);
  TORCH_CHECK(M >= 1 && M <= 16, "hyper_mix_nvfp4_tc supports M in 1..16");
  TORCH_CHECK(K == 4 * H && (K % (kSplitKNv4 * 64 * 8) == 0) && (H % 32 == 0), "unexpected hyper_mix_nvfp4_tc shape");
  // w_down_pack: N_down * K / 2 bytes with N_down in {256, 320}
  const size_t down_bytes = w_down_pack.nbytes();
  const int rank = static_cast<int>(down_bytes / (K / 2));
  TORCH_CHECK(rank == 256 || rank == 320, "down rank must be 256 or 320");
  TORCH_CHECK(w_up_pack.nbytes() == static_cast<size_t>(4) * H * rank / 2, "up pack byte size mismatch");

  auto stream = c10::cuda::getCurrentCUDAStream();
  auto partials = torch::empty({2 * kSplitKNv4, M, rank}, normed.options().dtype(at::kFloat));
  auto sd_buf = torch::empty({M, rank}, normed.options().dtype(at::kBFloat16));
  auto out = torch::empty({M, H}, normed.options().dtype(at::kBFloat16));

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t cfg_down = {};
  cfg_down.gridDim = dim3(rank / 16, kSplitKNv4);
  cfg_down.blockDim = dim3(256);
  cfg_down.stream = stream;
  cfg_down.attrs = attr;
  cfg_down.numAttrs = 1;

  const auto* xp = reinterpret_cast<const uint16_t*>(normed.data_ptr());
  const auto* wdp = reinterpret_cast<const uint4*>(w_down_pack.data_ptr());
  const auto* sdfp = reinterpret_cast<const uint32_t*>(sf_down_pack.data_ptr());
  const bool small = M <= 8;
  const char* pf_env = std::getenv("HIBANA_HYPER_PF");  // read per call; graphs capture it once
  const bool pf = pf_env && pf_env[0] == '1';
  const bool pf_down = pf && (K / 64 / kSplitKNv4 / 8) == 4 && (K / 64) % (kSplitKNv4 * 8) == 0;
  if (pf_down) {
    if (small) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_down, hyper_down_nvfp4_tc_kernel<1, 4>, partials.data_ptr<float>(), xp, wdp, sdfp, M, rank, K));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_down, hyper_down_nvfp4_tc_kernel<2, 4>, partials.data_ptr<float>(), xp, wdp, sdfp, M, rank, K));
  } else if (small) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_down, hyper_down_nvfp4_tc_kernel<1>, partials.data_ptr<float>(), xp, wdp, sdfp, M, rank, K));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_down, hyper_down_nvfp4_tc_kernel<2>, partials.data_ptr<float>(), xp, wdp, sdfp, M, rank, K));
  }

  cudaLaunchConfig_t cfg_red = {};
  cfg_red.gridDim = dim3(M);
  cfg_red.blockDim = dim3(128);
  cfg_red.stream = stream;
  cfg_red.attrs = attr;
  cfg_red.numAttrs = 1;

  auto* sdp = reinterpret_cast<__nv_bfloat16*>(sd_buf.data_ptr());
  const float* dp = partials.data_ptr<float>();
  const float* gd = inv_gs_down.data_ptr<float>();
  if (rank == 256) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_red, hyper_reduce_silu_kernel<256>, sdp, dp, gd, M));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg_red, hyper_reduce_silu_kernel<320>, sdp, dp, gd, M));
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(H / 16);
  cfg.blockDim = dim3(128);
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const auto* wup = reinterpret_cast<const uint4*>(w_up_pack.data_ptr());
  const auto* sufp = reinterpret_cast<const uint32_t*>(sf_up_pack.data_ptr());
  const float* gu = inv_gs_up.data_ptr<float>();
  const auto* np16 = reinterpret_cast<const uint16_t*>(normed.data_ptr());

  if (pf && rank == 256) {
    if (small) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<256, 1, 4>, op, sdp, wup, sufp, gu, np16, M, H));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<256, 2, 4>, op, sdp, wup, sufp, gu, np16, M, H));
  } else if (pf && rank == 320) {
    if (small) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<320, 1, 5>, op, sdp, wup, sufp, gu, np16, M, H));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<320, 2, 5>, op, sdp, wup, sufp, gu, np16, M, H));
  } else if (rank == 256) {
    if (small) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<256, 1>, op, sdp, wup, sufp, gu, np16, M, H));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<256, 2>, op, sdp, wup, sufp, gu, np16, M, H));
  } else {
    if (small) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<320, 1>, op, sdp, wup, sufp, gu, np16, M, H));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_nvfp4_tc_kernel<320, 2>, op, sdp, wup, sufp, gu, np16, M, H));
  }
  return out;
}

}  // namespace

torch::Tensor hyper_mix_tc(
    torch::Tensor normed,
    torch::Tensor w_down,
    torch::Tensor s_down,
    torch::Tensor w_up,
    torch::Tensor s_up,
    int64_t hidden) {
  const int M = static_cast<int>(normed.size(0));
  const int K = static_cast<int>(normed.size(1));
  const int N_down = static_cast<int>(w_down.size(0));
  const int H = static_cast<int>(hidden);
  TORCH_CHECK(M >= 1 && M <= 16, "hyper_mix_tc supports M in 1..16");
  TORCH_CHECK((N_down == 256 || N_down == 320) && K == 4 * H && (K % (kSplitK * 256) == 0) && (H % 16 == 0), "unexpected hyper_mix_tc shape");

  auto stream = c10::cuda::getCurrentCUDAStream();
  auto partials = torch::empty({kSplitK, M, N_down}, normed.options().dtype(at::kFloat));
  auto out = torch::empty({M, H}, normed.options().dtype(at::kBFloat16));

  dim3 grid_down(N_down / 16, kSplitK);
  hyper_down_tc_kernel<<<grid_down, 128, 0, stream>>>(
      partials.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
      static_cast<const uint8_t*>(w_down.data_ptr()),
      M, N_down, K);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(H / 16);
  cfg.blockDim = dim3(128);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (N_down == 256) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_tc_kernel<256>,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        partials.data_ptr<float>(),
        s_down.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        M, H));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_tc_kernel<320>,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        partials.data_ptr<float>(),
        s_down.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        M, H));
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hyper_mix_tc", &hyper_mix_tc, "SM121 Tensor-Core v3 (2x N-tile + double-buffered uint4 + stream ordered + m16n8k16)");
  m.def("hyper_mix_nvfp4_tc", &hyper_mix_nvfp4_tc, "SM121 NVFP4-weight tensor-core HyperConnection mix (1..16 rows)");
}
