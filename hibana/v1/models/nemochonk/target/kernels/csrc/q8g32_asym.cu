// Copies of BF16 matrices with a range per group of 32: 8-bit codes, or 5- and 4-bit ones packed, and a half-precision
// scale and minimum a group. w = scale * code + minimum, so the minimum costs one sum of the inputs a group. A matrix's last
// rows may stay BF16 in the same launch.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <type_traits>

namespace {

template <int LEVELS>
__global__ __launch_bounds__(256) void pack_q8g32_asym_kernel_t(
    const __nv_bfloat16* __restrict__ w, uint8_t* __restrict__ q, __half2* __restrict__ sz, int N, int K) {
  const int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_g = N * (K >> 5);
  if (g_idx >= total_g) return;
  const float v = __bfloat162float(w[static_cast<int64_t>(g_idx) * 32 + lane]);
  float wmin = v, wmax = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  }
  const __half zp_h = __float2half(wmin);
  const float zp_f = __half2float(zp_h);
  const float span = fmaxf(wmax - zp_f, 1e-8f);
  const __half s_h = __float2half(span / static_cast<float>(LEVELS));
  const float s_f = fmaxf(__half2float(s_h), 1e-8f);
  int qi = __float2int_rn((v - zp_f) / s_f);
  qi = qi < 0 ? 0 : (qi > LEVELS ? LEVELS : qi);
  q[static_cast<int64_t>(g_idx) * 32 + lane] = static_cast<uint8_t>(qi);
  if (lane == 0) sz[g_idx] = __halves2half2(s_h, zp_h);
}

template <int M, int SPLIT, int RPB>
__global__ __launch_bounds__(SPLIT * RPB * 32) void q8g32_asym_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q,
    const __half2* __restrict__ sz,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int out_stride) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int sp = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const int n_grp = K >> 5;
  const uint4* q_row = reinterpret_cast<const uint4*>(q + static_cast<int64_t>(row) * K);
  const __half2* sz_row = sz + static_cast<int64_t>(row) * n_grp;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  auto proc = [&](int g, uint4 qa, uint4 qb, __half2 szv) {
    const float2 szf = __half22float2(szv);
    const float s = szf.x;
    const float z = szf.y;
    const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float dot[M];
    float sumx[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { dot[m] = 0.f; sumx[m] = 0.f; }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w0 = qw[2 * k];
      const uint32_t w1 = qw[2 * k + 1];
      const float wf0 = static_cast<float>(w0 & 0xFFu);
      const float wf1 = static_cast<float>((w0 >> 8) & 0xFFu);
      const float wf2 = static_cast<float>((w0 >> 16) & 0xFFu);
      const float wf3 = static_cast<float>(w0 >> 24);
      const float wf4 = static_cast<float>(w1 & 0xFFu);
      const float wf5 = static_cast<float>((w1 >> 8) & 0xFFu);
      const float wf6 = static_cast<float>((w1 >> 16) & 0xFFu);
      const float wf7 = static_cast<float>(w1 >> 24);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + (g << 2) + k);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        sumx[m] += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
        dot[m] = fmaf(f0.x, wf0, fmaf(f0.y, wf1, fmaf(f1.x, wf2, fmaf(f1.y, wf3,
                 fmaf(f2.x, wf4, fmaf(f2.y, wf5, fmaf(f3.x, wf6, fmaf(f3.y, wf7, dot[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = fmaf(dot[m], s, fmaf(sumx[m], z, acc[m]));
  };

  const int step = 32 * SPLIT;
  int g = sp * 32 + lane;
  for (; g + step < n_grp; g += 2 * step) {
    const uint4 qa0 = __ldcs(q_row + g * 2);
    const uint4 qb0 = __ldcs(q_row + g * 2 + 1);
    const __half2 sz0 = __ldg(sz_row + g);
    const uint4 qa1 = __ldcs(q_row + (g + step) * 2);
    const uint4 qb1 = __ldcs(q_row + (g + step) * 2 + 1);
    const __half2 sz1 = __ldg(sz_row + g + step);
    proc(g, qa0, qb0, sz0);
    proc(g + step, qa1, qb1, sz1);
  }
  for (; g < n_grp; g += step) {
    proc(g, __ldcs(q_row + g * 2), __ldcs(q_row + g * 2 + 1), __ldg(sz_row + g));
  }

  if constexpr (SPLIT == 1) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float val = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
      if (lane == 0) out[static_cast<int64_t>(m) * out_stride + row] = __float2bfloat16(val);
    }
  } else {
    __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float val = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
      if (lane == 0) partial[lrow][sp][m] = val;
    }
    __syncthreads();
    if (sp == 0 && lane < M) {
      float sum = 0.f;
#pragma unroll
      for (int p = 0; p < SPLIT; ++p) sum += partial[lrow][p][lane];
      out[static_cast<int64_t>(lane) * out_stride + row] = __float2bfloat16(sum);
    }
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int M_MAX>
__global__ __launch_bounds__(128) void q8g32_asym_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q,
    const __half2* __restrict__ sz,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int out_stride) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = blockIdx.x * 16;
  if (row0 >= N) return;

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int n_grp = K >> 5;

  __shared__ alignas(16) uint8_t smem_q[16][128];
  __shared__ float2 smem_sz[16][4];

  float c0[4] = {0.f, 0.f, 0.f, 0.f};
  float c1[4] = {0.f, 0.f, 0.f, 0.f};

  const int ld_r = tid >> 3;
  const int ld_c = (tid & 7) << 4;
  const int g_r = row0 + ld_r;
  const bool ld_valid = g_r < N;

  const int m0 = group_id;
  const int m1 = group_id + 8;
  const bool v_m0 = m0 < M;
  const bool v_m1 = (M_MAX > 8) && (m1 < M);

  for (int k0 = 0; k0 < K; k0 += 128) {
    if (ld_valid && (k0 + ld_c) < K) {
      *reinterpret_cast<uint4*>(&smem_q[ld_r][ld_c]) =
          __ldcs(reinterpret_cast<const uint4*>(q + static_cast<int64_t>(g_r) * K + k0 + ld_c));
    } else {
      *reinterpret_cast<uint4*>(&smem_q[ld_r][ld_c]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 64) {
      const int sr = tid >> 2;
      const int sg = tid & 3;
      const int gg = (k0 >> 5) + sg;
      smem_sz[sr][sg] = ((row0 + sr) < N && gg < n_grp)
          ? __half22float2(__ldg(sz + static_cast<int64_t>(row0 + sr) * n_grp + gg))
          : make_float2(0.f, 0.f);
    }
    __syncthreads();

    const int k_base = k0 + warp * 32;
    if (k_base < K) {
      const float2 sz0 = smem_sz[group_id][warp];
      const float2 sz1 = smem_sz[group_id + 8][warp];
      const int sm_off = warp * 32;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int sk_lo = sm_off + half * 16 + tid_in_grp * 2;
        const int sk_hi = sk_lo + 8;
        auto ld_sm = [&](int lr, int sk, float2 szv) -> uint32_t {
          const uint16_t raw = *reinterpret_cast<const uint16_t*>(&smem_q[lr][sk]);
          return pack_bf16x2(fmaf(static_cast<float>(raw & 0xFFu), szv.x, szv.y),
                             fmaf(static_cast<float>(raw >> 8), szv.x, szv.y));
        };
        const uint32_t a0 = ld_sm(group_id, sk_lo, sz0);
        const uint32_t a1 = ld_sm(group_id + 8, sk_lo, sz1);
        const uint32_t a2 = ld_sm(group_id, sk_hi, sz0);
        const uint32_t a3 = ld_sm(group_id + 8, sk_hi, sz1);

        const int64_t gk_lo = k0 + sk_lo;
        const int64_t gk_hi = k0 + sk_hi;
        const uint32_t b00 = v_m0 ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m0) * K + gk_lo)) : 0u;
        const uint32_t b01 = v_m0 ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m0) * K + gk_hi)) : 0u;
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));

        if constexpr (M_MAX > 8) {
          const uint32_t b10 = v_m1 ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m1) * K + gk_lo)) : 0u;
          const uint32_t b11 = v_m1 ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(m1) * K + gk_hi)) : 0u;
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
        }
      }
    }
    __syncthreads();
  }

  __shared__ float smem_c[4][16][M_MAX];
  smem_c[warp][group_id][tid_in_grp * 2] = c0[0];
  smem_c[warp][group_id][tid_in_grp * 2 + 1] = c0[1];
  smem_c[warp][group_id + 8][tid_in_grp * 2] = c0[2];
  smem_c[warp][group_id + 8][tid_in_grp * 2 + 1] = c0[3];
  if constexpr (M_MAX > 8) {
    smem_c[warp][group_id][8 + tid_in_grp * 2] = c1[0];
    smem_c[warp][group_id][8 + tid_in_grp * 2 + 1] = c1[1];
    smem_c[warp][group_id + 8][8 + tid_in_grp * 2] = c1[2];
    smem_c[warp][group_id + 8][8 + tid_in_grp * 2 + 1] = c1[3];
  }
  __syncthreads();
  for (int idx = tid; idx < 16 * M; idx += 128) {
    const int lr = idx / M;
    const int lm = idx % M;
    if (row0 + lr < N) {
      float sum = smem_c[0][lr][lm] + smem_c[1][lr][lm] + smem_c[2][lr][lm] + smem_c[3][lr][lm];
      out[static_cast<int64_t>(lm) * out_stride + row0 + lr] = __float2bfloat16(sum);
    }
  }
}

template <int M>
__global__ __launch_bounds__(128) void bf16_tail_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w_tail,
    __nv_bfloat16* __restrict__ out, int N_tail, int K, int out_stride, int col_offset) {
  const int row = blockIdx.x;
  if (row >= N_tail) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint4* w_row = reinterpret_cast<const uint4*>(w_tail + static_cast<int64_t>(row) * K);
  const int n_vec = K >> 3;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int v = tid; v < n_vec; v += 128) {
    const uint4 wv = __ldg(w_row + v);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + v);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 xf = __bfloat1622float2(x2[i]);
        acc[m] = fmaf(xf.x, wf[i].x, fmaf(xf.y, wf[i].y, acc[m]));
      }
    }
  }
  __shared__ float partial[4][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float val = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
    if (lane == 0) partial[warp][m] = val;
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float sum = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
    out[static_cast<int64_t>(lane) * out_stride + col_offset + row] = __float2bfloat16(sum);
  }
}

// The 8-bit product for 5 to 8 inputs of up to 1,536 columns: 2 rows a block, 2 warps a row, VEC adjacent columns a lane.
template <int M, int VEC>
__global__ __launch_bounds__(128) void q8g32_asym_rows_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ q, const __half2* __restrict__ sz,
    __nv_bfloat16* __restrict__ out, int N, int K) {
  using Code = std::conditional_t<VEC == 8, uint64_t, uint32_t>;
  using Input = std::conditional_t<VEC == 8, uint4, uint2>;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sp = warp & 1;
  const int row = blockIdx.x * 2 + (warp >> 1);
  const int64_t row_start = static_cast<int64_t>(row) * K;
  float acc[M] = {};
  if (row < N) {
    for (int k = (sp * 32 + lane) * VEC; k < K; k += 64 * VEC) {
      const float2 params = __half22float2(__ldg(sz + (row_start + k) / 32));
      const Code code = __ldcs(reinterpret_cast<const Code*>(q + row_start + k));
      float wf[VEC];
#pragma unroll
      for (int i = 0; i < VEC; ++i) wf[i] = fmaf(static_cast<float>((code >> (8 * i)) & 255u), params.x, params.y);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const Input v = __ldg(reinterpret_cast<const Input*>(x + static_cast<int64_t>(m) * K + k));
        const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < VEC / 2; ++i) {
          const float2 f = __bfloat1622float2(v2[i]);
          dot = fmaf(f.x, wf[2 * i], fmaf(f.y, wf[2 * i + 1], dot));
        }
        acc[m] += dot;
      }
    }
  }
  __shared__ float partial[4][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) partial[warp][m] = v;
  }
  __syncthreads();
  if (sp == 0 && lane < M && row < N) out[static_cast<int64_t>(lane) * N + row] = __float2bfloat16(partial[warp][lane] + partial[warp + 1][lane]);
}

void launch_q8g32_asym_dispatch(
    const __nv_bfloat16* xp, const uint8_t* qp, const __half2* szp, __nv_bfloat16* op,
    int M, int N, int K, int out_stride, cudaStream_t st) {
  const bool rows_kernel = K <= 1536 && out_stride == N;
  if (M <= 4) {
    const int split = (K >= 3072) ? 3 : ((K >= 1536) ? 2 : 1);
    constexpr int RPB = 2;
    constexpr int RPB1 = 4;
#define GO(MM, SP, RR) q8g32_asym_gemv_kernel<MM, SP, RR><<<dim3((N + RR - 1) / RR), SP * RR * 32, 0, st>>>(xp, qp, szp, op, N, K, out_stride)
    if (split == 3) {
      switch (M) { case 1: GO(1,3,RPB); break; case 2: GO(2,3,RPB); break; case 3: GO(3,3,RPB); break; case 4: GO(4,3,RPB); break; }
    } else if (split == 2) {
      switch (M) { case 1: GO(1,2,RPB); break; case 2: GO(2,2,RPB); break; case 3: GO(3,2,RPB); break; case 4: GO(4,2,RPB); break; }
    } else {
      switch (M) { case 1: GO(1,1,RPB1); break; case 2: GO(2,1,RPB1); break; case 3: GO(3,1,RPB1); break; case 4: GO(4,1,RPB1); break; }
    }
#undef GO
  } else if (rows_kernel && M == 6) {
    q8g32_asym_rows_kernel<6, 4><<<(N + 1) / 2, 128, 0, st>>>(xp, qp, szp, op, N, K);
  } else if (rows_kernel && M == 8) {
    q8g32_asym_rows_kernel<8, 8><<<(N + 1) / 2, 128, 0, st>>>(xp, qp, szp, op, N, K);
  } else if (M <= 8) {
    dim3 g((N + 15) / 16);
    q8g32_asym_tc_gemm_kernel<8><<<g, 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  } else {
    dim3 g((N + 15) / 16);
    q8g32_asym_tc_gemm_kernel<16><<<g, 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  }
}

void launch_bf16_tail(
    const __nv_bfloat16* xp, const __nv_bfloat16* wp, __nv_bfloat16* op,
    int M, int N_tail, int K, int out_stride, int col_offset, cudaStream_t st) {
  for (int m0 = 0; m0 < M; m0 += 8) {
    int dm = (M - m0) > 8 ? 8 : (M - m0);
    auto* x_c = xp + static_cast<int64_t>(m0) * K;
    auto* o_c = op + static_cast<int64_t>(m0) * out_stride;
#define GT(MM) bf16_tail_gemv_kernel<MM><<<N_tail, 128, 0, st>>>(x_c, wp, o_c, N_tail, K, out_stride, col_offset)
    switch (dm) {
      case 1: GT(1); break; case 2: GT(2); break; case 3: GT(3); break; case 4: GT(4); break;
      case 5: GT(5); break; case 6: GT(6); break; case 7: GT(7); break; case 8: GT(8); break;
    }
#undef GT
  }
}

template <int LEVELS>
std::tuple<torch::Tensor, torch::Tensor> pack_q8g32_asym_t(torch::Tensor w) {
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  const int N = w.size(0), K = w.size(1);
  TORCH_CHECK(K % 32 == 0);
  auto wc = w.contiguous();
  auto q = torch::empty({N, K}, w.options().dtype(torch::kUInt8));
  auto sz = torch::empty({N, K / 32, 2}, w.options().dtype(torch::kFloat16));
  const int total_g = N * (K / 32);
  pack_q8g32_asym_kernel_t<LEVELS><<<(total_g + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
      q.data_ptr<uint8_t>(), reinterpret_cast<__half2*>(sz.data_ptr<at::Half>()), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, sz};
}

std::tuple<torch::Tensor, torch::Tensor> pack_q8g32_asym(torch::Tensor w) {
  return pack_q8g32_asym_t<255>(w);
}

template <int BITS, int I>
__device__ __forceinline__ void exB(const uint32_t (&qw)[BITS], float (&wf)[32]) {
  constexpr int bitpos = BITS * I;
  constexpr int word = bitpos / 32;
  constexpr int off = bitpos % 32;
  constexpr uint32_t mask = (1u << BITS) - 1u;
  uint32_t code = (qw[word] >> off) & mask;
  if constexpr (off > 32 - BITS) code |= (qw[word + 1] << (32 - off)) & mask;
  wf[I] = static_cast<float>(code);
  if constexpr (I < 31) exB<BITS, I + 1>(qw, wf);
}

// The clamped squared ReLU of mxfp8_gemv.cu.
__device__ __forceinline__ __nv_bfloat16 apply_clamped_relu2_bf(float v, float clamp_scale, float inv_clamp) {
  const float v_bf = __bfloat162float(__float2bfloat16(v));
  if (v_bf <= 0.f) return __float2bfloat16(0.f);
  const float clamped_f = clamp_scale * tanhf(v_bf * inv_clamp);
  const float r = __bfloat162float(__float2bfloat16(clamped_f));
  return __float2bfloat16(r * r);
}

// 4-bit codes to FP32 without int-to-float conversions: OR the code into the mantissa of 2^23, then subtract 2^23 (exact).
__device__ __forceinline__ void exB4(const uint32_t (&qw)[4], float (&wf)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const uint32_t c = (qw[i >> 3] >> ((i & 7) * 4)) & 0xFu;
    wf[i] = __uint_as_float(0x4B000000u | c) - 8388608.0f;
  }
}

// The product from codes of B bits, 4 * B bytes a group; RELU2 applies the activation to the sum.
template <int BITS, int M, int SPLIT, int RPB, int SZSTEP = 1, bool RELU2 = false>
__global__ __launch_bounds__(SPLIT * RPB * 32) void q8g32_packedB_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q7,
    const __half2* __restrict__ sz,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int out_stride, float clamp_scale, float inv_clamp) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int sp = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const int n_grp = K >> 5;
  const uint8_t* q_row = q7 + static_cast<int64_t>(row) * (n_grp * (BITS * 4));
  const __half2* sz_row = sz + static_cast<int64_t>(row) * (n_grp / SZSTEP);

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  auto proc = [&](int g, const uint32_t (&qw)[BITS], __half2 szv) {
    const float2 szf = __half22float2(szv);
    const float s = szf.x;
    const float z = szf.y;
    float wf[32];
    if constexpr (BITS == 4) exB4(qw, wf);
    else exB<BITS, 0>(qw, wf);
    float dot[M];
    float sumx[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { dot[m] = 0.f; sumx[m] = 0.f; }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float* w8 = &wf[k * 8];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + (g << 2) + k);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        sumx[m] += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
        dot[m] = fmaf(f0.x, w8[0], fmaf(f0.y, w8[1], fmaf(f1.x, w8[2], fmaf(f1.y, w8[3],
                 fmaf(f2.x, w8[4], fmaf(f2.y, w8[5], fmaf(f3.x, w8[6], fmaf(f3.y, w8[7], dot[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = fmaf(dot[m], s, fmaf(sumx[m], z, acc[m]));
  };

  const int step = 32 * SPLIT;
  int g = sp * 32 + lane;
  for (; g + step < n_grp; g += 2 * step) {
    uint32_t qw0[BITS], qw1[BITS];
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_row + g * (BITS * 4));
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(q_row + (g + step) * (BITS * 4));
#pragma unroll
    for (int j = 0; j < BITS; ++j) { qw0[j] = __ldcs(p0 + j); qw1[j] = __ldcs(p1 + j); }
    proc(g, qw0, __ldg(sz_row + (SZSTEP == 2 ? (g >> 1) : g)));
    proc(g + step, qw1, __ldg(sz_row + (SZSTEP == 2 ? ((g + step) >> 1) : g + step)));
  }
  for (; g < n_grp; g += step) {
    uint32_t qw0[BITS];
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_row + g * (BITS * 4));
#pragma unroll
    for (int j = 0; j < BITS; ++j) qw0[j] = __ldcs(p0 + j);
    proc(g, qw0, __ldg(sz_row + (SZSTEP == 2 ? (g >> 1) : g)));
  }

  if constexpr (SPLIT == 1) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float val = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
      if (lane == 0) {
        if constexpr (RELU2) {
          out[static_cast<int64_t>(m) * out_stride + row] = apply_clamped_relu2_bf(val, clamp_scale, inv_clamp);
        } else {
          out[static_cast<int64_t>(m) * out_stride + row] = __float2bfloat16(val);
        }
      }
    }
  } else {
    __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float val = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
      if (lane == 0) partial[lrow][sp][m] = val;
    }
    __syncthreads();
    if (sp == 0 && lane < M) {
      float sum = 0.f;
#pragma unroll
      for (int p = 0; p < SPLIT; ++p) sum += partial[lrow][p][lane];
      if constexpr (RELU2) {
        out[static_cast<int64_t>(lane) * out_stride + row] = apply_clamped_relu2_bf(sum, clamp_scale, inv_clamp);
      } else {
        out[static_cast<int64_t>(lane) * out_stride + row] = __float2bfloat16(sum);
      }
    }
  }
}

// The same with the last rows in BF16.
template <int BITS, int M, int SPLIT, int RPB>
__global__ __launch_bounds__(SPLIT * RPB * 32) void q8g32_packedB_tail_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q7,
    const __half2* __restrict__ sz,
    const __nv_bfloat16* __restrict__ w_tail,
    __nv_bfloat16* __restrict__ out,
    int N, int N_tail, int K, int out_stride, int main_blocks) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int sp = warp % SPLIT;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  int out_col = -1;
  if (blockIdx.x < main_blocks) {
    const int row = blockIdx.x * RPB + lrow;
    if (row < N) {
      out_col = row;
      const int n_grp = K >> 5;
      const uint8_t* q_row = q7 + static_cast<int64_t>(row) * (n_grp * (BITS * 4));
      const __half2* sz_row = sz + static_cast<int64_t>(row) * n_grp;

      auto proc = [&](int g, const uint32_t (&qw)[BITS], __half2 szv) {
        const float2 szf = __half22float2(szv);
        const float s = szf.x;
        const float z = szf.y;
        float wf[32];
        if constexpr (BITS == 4) exB4(qw, wf);
        else exB<BITS, 0>(qw, wf);
        float dot[M];
        float sumx[M];
#pragma unroll
        for (int m = 0; m < M; ++m) { dot[m] = 0.f; sumx[m] = 0.f; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float* w8 = &wf[k * 8];
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + (g << 2) + k);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 f0 = __bfloat1622float2(x2[0]);
            const float2 f1 = __bfloat1622float2(x2[1]);
            const float2 f2 = __bfloat1622float2(x2[2]);
            const float2 f3 = __bfloat1622float2(x2[3]);
            sumx[m] += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
            dot[m] = fmaf(f0.x, w8[0], fmaf(f0.y, w8[1], fmaf(f1.x, w8[2], fmaf(f1.y, w8[3],
                     fmaf(f2.x, w8[4], fmaf(f2.y, w8[5], fmaf(f3.x, w8[6], fmaf(f3.y, w8[7], dot[m]))))))));
          }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(dot[m], s, fmaf(sumx[m], z, acc[m]));
      };

      const int step = 32 * SPLIT;
      int g = sp * 32 + lane;
      for (; g + step < n_grp; g += 2 * step) {
        uint32_t qw0[BITS], qw1[BITS];
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_row + g * (BITS * 4));
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(q_row + (g + step) * (BITS * 4));
#pragma unroll
        for (int j = 0; j < BITS; ++j) { qw0[j] = __ldcs(p0 + j); qw1[j] = __ldcs(p1 + j); }
        proc(g, qw0, __ldg(sz_row + g));
        proc(g + step, qw1, __ldg(sz_row + g + step));
      }
      for (; g < n_grp; g += step) {
        uint32_t qw0[BITS];
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(q_row + g * (BITS * 4));
#pragma unroll
        for (int j = 0; j < BITS; ++j) qw0[j] = __ldcs(p0 + j);
        proc(g, qw0, __ldg(sz_row + g));
      }
    }
  } else {
    const int trow = (blockIdx.x - main_blocks) * RPB + lrow;
    if (trow < N_tail) {
      out_col = N + trow;
      const uint4* w_row = reinterpret_cast<const uint4*>(w_tail + static_cast<int64_t>(trow) * K);
      const int n_vec = K >> 3;
      for (int v = sp * 32 + lane; v < n_vec; v += SPLIT * 32) {
        const uint4 wv = __ldcs(w_row + v);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);
        const float2 wf2 = __bfloat1622float2(w2[2]);
        const float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + v);
          const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
          const float2 xf0 = __bfloat1622float2(x2[0]);
          const float2 xf1 = __bfloat1622float2(x2[1]);
          const float2 xf2 = __bfloat1622float2(x2[2]);
          const float2 xf3 = __bfloat1622float2(x2[3]);
          acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                   fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]))))))));
        }
      }
    }
  }

  if constexpr (SPLIT == 1) {
    if (out_col >= 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float val = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
        if (lane == 0) out[static_cast<int64_t>(m) * out_stride + out_col] = __float2bfloat16(val);
      }
    }
  } else {
    __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float val = acc[m];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
      if (lane == 0) partial[lrow][sp][m] = val;
    }
    __syncthreads();
    if (sp == 0 && lane < M && out_col >= 0) {
      float sum = 0.f;
#pragma unroll
      for (int p = 0; p < SPLIT; ++p) sum += partial[lrow][p][lane];
      out[static_cast<int64_t>(lane) * out_stride + out_col] = __float2bfloat16(sum);
    }
  }
}

template <int BITS>
void launch_q8g32_packedB_tail_dispatch(
    const __nv_bfloat16* xp, const uint8_t* qp, const __half2* szp,
    const __nv_bfloat16* wt, __nv_bfloat16* op,
    int M, int N, int N_tail, int K, int out_stride, cudaStream_t st) {
#define GTB(MM, SP, RR) do { \
    const int mb = (N + (RR) - 1) / (RR); \
    const int tb = (N_tail + (RR) - 1) / (RR); \
    q8g32_packedB_tail_gemv_kernel<BITS, MM, SP, RR><<<dim3(mb + tb), (SP) * (RR) * 32, 0, st>>>( \
        xp, qp, szp, wt, op, N, N_tail, K, out_stride, mb); \
  } while (0)
  if constexpr (BITS == 4) {
    if (K >= 3072) {
      switch (M) {
        case 1: GTB(1,3,2); break; case 2: GTB(2,3,2); break; case 3: GTB(3,3,2); break; case 4: GTB(4,3,2); break;
        case 5: GTB(5,3,2); break; case 6: GTB(6,1,4); break; case 7: GTB(7,1,4); break; case 8: GTB(8,1,4); break;
      }
    } else if (K >= 1536) {
      switch (M) {
        case 1: GTB(1,2,2); break; case 2: GTB(2,2,2); break; case 3: GTB(3,2,4); break; case 4: GTB(4,2,4); break;
        case 5: GTB(5,2,4); break; case 6: GTB(6,2,4); break; case 7: GTB(7,2,4); break; case 8: GTB(8,2,4); break;
      }
    } else {
      switch (M) {
        case 1: GTB(1,1,2); break; case 2: GTB(2,1,2); break; case 3: GTB(3,1,2); break; case 4: GTB(4,1,2); break;
        case 5: GTB(5,1,2); break; case 6: GTB(6,1,2); break; case 7: GTB(7,1,2); break; case 8: GTB(8,1,2); break;
      }
    }
  } else {
    const int split = (K >= 3072) ? 3 : ((K >= 1536) ? 2 : 1);
    constexpr int RPB = 2;
    constexpr int RPB1 = 4;
    if (split == 3) {
      switch (M) { case 1: GTB(1,3,RPB); break; case 2: GTB(2,3,RPB); break; case 3: GTB(3,3,RPB); break; case 4: GTB(4,3,RPB); break; case 5: GTB(5,3,RPB); break; case 6: GTB(6,1,RPB); break; case 7: GTB(7,3,RPB); break; case 8: GTB(8,1,RPB); break; }
    } else if (split == 2) {
      switch (M) { case 1: GTB(1,2,RPB); break; case 2: GTB(2,2,RPB); break; case 3: GTB(3,2,RPB); break; case 4: GTB(4,2,RPB); break; case 5: GTB(5,2,RPB); break; case 6: GTB(6,2,RPB); break; case 7: GTB(7,2,RPB); break; case 8: GTB(8,2,RPB); break; }
    } else {
      switch (M) { case 1: GTB(1,1,RPB1); break; case 2: GTB(2,1,RPB1); break; case 3: GTB(3,1,RPB1); break; case 4: GTB(4,1,RPB1); break; case 5: GTB(5,1,RPB1); break; case 6: GTB(6,1,RPB1); break; case 7: GTB(7,1,RPB1); break; case 8: GTB(8,1,RPB1); break; }
    }
  }
#undef GTB
}

template <int CHUNK>
__device__ __forceinline__ uint32_t packed5_pair(const uint32_t (&words)[5], int pair) {
  // The pairs in a chunk begin at 0, 10, 20 and 30 bits after its start.
  constexpr int word = (CHUNK * 40) / 32, bit = (CHUNK * 40) % 32;
  const uint32_t high = word + 1 < 5 ? words[word + 1] : 0u;
  const int shift = bit + pair * 10;
  return (shift < 32 ? __funnelshift_r(words[word], high, shift) : high >> (shift - 32)) & 1023u;
}

__device__ __forceinline__ void mma_16x8x16(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void packed5_bf16_pair(
    uint32_t code, float2 sz, uint32_t& high, uint32_t& low) {
  const float w0 = fmaf(static_cast<float>(code & 31u), sz.x, sz.y);
  const float w1 = fmaf(static_cast<float>(code >> 5), sz.x, sz.y);
  const __nv_bfloat162 h = __floats2bfloat162_rn(w0, w1);
  const float2 hi = __bfloat1622float2(h);
  high = *reinterpret_cast<const uint32_t*>(&h);
  low = pack_bf16x2(w0 - hi.x, w1 - hi.y);
}

// The 5-bit product for 7 to 16 inputs on the tensor cores. A block stages 8 rows' codes in shared memory; each weight is the
// sum of two BF16 numbers, its rounding and what that leaves, so the product keeps the FP32 weight's precision. The BF16
// rows at the end take blocks of their own.
template <int MAX_M>
__global__ __launch_bounds__(256) void q8g32_packed5_tc_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ packed,
    const __half2* __restrict__ sz, const __nv_bfloat16* __restrict__ tail,
    __nv_bfloat16* __restrict__ out, int M, int N, int N_tail, int main_blocks) {
  constexpr int K = 3072, GROUPS = K / 32, Q_VECS = GROUPS * 5 / 4, ROWS = 8, WARPS = 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int group_id = lane >> 2, pair = lane & 3;
  const bool is_tail = blockIdx.x >= main_blocks;
  const int row0 = (is_tail ? blockIdx.x - main_blocks : blockIdx.x) * ROWS;
  const int row = row0 + group_id, rows = is_tail ? N_tail : N;

  // Padding separates the rows used by the eight lane groups in an MMA.
  __shared__ uint4 tile_q[ROWS][Q_VECS + 1];
  __shared__ __half2 tile_sz[ROWS][GROUPS + 1];
  if (!is_tail) {
    for (int i = tid; i < ROWS * Q_VECS; i += WARPS * 32) {
      const int r = i / Q_VECS, k = i % Q_VECS;
      if (row0 + r < N) {
        const uint4* src = packed + static_cast<int64_t>(row0 + r) * Q_VECS + k;
        const uint32_t dst = __cvta_generic_to_shared(&tile_q[r][k]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
      }
    }
    for (int i = tid; i < ROWS * GROUPS; i += WARPS * 32) {
      const int r = i / GROUPS, g = i % GROUPS;
      if (row0 + r < N) tile_sz[r][g] = __ldcs(sz + static_cast<int64_t>(row0 + r) * GROUPS + g);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  }

  float hi[4] = {}, lo[4] = {};
#pragma unroll 1
  for (int g = warp; g < GROUPS; g += WARPS) {
    uint32_t b_high[4] = {}, b_low[4] = {};
    if (row < rows) {
      if (is_tail) {
        const auto* w = reinterpret_cast<const uint32_t*>(tail + static_cast<int64_t>(row) * K) + g * 16 + pair;
#pragma unroll
        for (int i = 0; i < 4; ++i) b_high[i] = __ldg(w + i * 4);
      } else {
        const auto* w = reinterpret_cast<const uint32_t*>(tile_q[group_id]) + g * 5;
        const float2 params = __half22float2(tile_sz[group_id][g]);
        const uint32_t words[5] = {w[0], w[1], w[2], w[3], w[4]};
        packed5_bf16_pair(packed5_pair<0>(words, pair), params, b_high[0], b_low[0]);
        packed5_bf16_pair(packed5_pair<1>(words, pair), params, b_high[1], b_low[1]);
        packed5_bf16_pair(packed5_pair<2>(words, pair), params, b_high[2], b_low[2]);
        packed5_bf16_pair(packed5_pair<3>(words, pair), params, b_high[3], b_low[3]);
      }
    }
#pragma unroll
    for (int chunk = 0; chunk < 4; chunk += 2) {
      const int k_pair = g * 16 + chunk * 4 + pair;
      const auto* a = reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(group_id) * K);
      const uint32_t a0 = group_id < M ? __ldg(a + k_pair) : 0;
      const uint32_t a2 = group_id < M ? __ldg(a + k_pair + 4) : 0;
      uint32_t a1 = 0, a3 = 0;
      if constexpr (MAX_M > 8) {
        const auto* a_hi = a + 4 * K;
        if (group_id + 8 < M) {
          a1 = __ldg(a_hi + k_pair);
          a3 = __ldg(a_hi + k_pair + 4);
        }
      }
      mma_16x8x16(hi, a0, a1, a2, a3, b_high[chunk], b_high[chunk + 1]);
      if (!is_tail) mma_16x8x16(lo, a0, a1, a2, a3, b_low[chunk], b_low[chunk + 1]);
    }
  }

  __shared__ float partial[WARPS][MAX_M][ROWS];
  const int col0 = pair * 2;
  partial[warp][group_id][col0] = hi[0] + lo[0];
  partial[warp][group_id][col0 + 1] = hi[1] + lo[1];
  if constexpr (MAX_M > 8) {
    partial[warp][group_id + 8][col0] = hi[2] + lo[2];
    partial[warp][group_id + 8][col0 + 1] = hi[3] + lo[3];
  }
  __syncthreads();
  for (int i = tid; i < M * ROWS; i += WARPS * 32) {
    const int m = i / ROWS, n = i % ROWS;
    if (row0 + n < rows) {
      float sum = partial[0][m][n];
#pragma unroll
      for (int w = 1; w < WARPS; ++w) sum += partial[w][m][n];
      const int col = (is_tail ? N : 0) + row0 + n;
      out[static_cast<int64_t>(m) * (N + N_tail) + col] = __float2bfloat16(sum);
    }
  }
}

torch::Tensor q8g32_packed5_gemv_with_bf16_tail(
    torch::Tensor x, torch::Tensor q5, torch::Tensor sz, torch::Tensor w_tail) {
  const int M = x.size(0), K = x.size(1), N = q5.size(0), N_tail = w_tail.size(0);
  TORCH_CHECK(M >= 1 && (M <= 8 || (M <= 16 && K == 3072)), "packed5 gemv supports M <= 8, or 16 at K = 3072");
  const int N_tot = N + N_tail;
  auto out = torch::empty({M, N_tot}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  auto* szp = reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_tail.data_ptr<at::BFloat16>());
  if (M >= 7 && K == 3072) {
    const int main_blocks = (N + 7) / 8, blocks = main_blocks + (N_tail + 7) / 8;
#define GTC(MAX) q8g32_packed5_tc_kernel<MAX><<<blocks, 256, 0, st>>>( \
    xp, reinterpret_cast<const uint4*>(q5.data_ptr<uint8_t>()), szp, wp, op, M, N, N_tail, main_blocks)
    if (M <= 8) GTC(8);
    else GTC(16);
#undef GTC
  } else {
    launch_q8g32_packedB_tail_dispatch<5>(xp, q5.data_ptr<uint8_t>(), szp, wp, op, M, N, N_tail, K, N_tot, st);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// The fastest split and rows per block on GB10 by K and M: SPLIT=1 for K>=3072 (RPB 2 up to M=5, else 4);
// K 1536..3071 wants SPLIT=2; smaller K uses SPLIT=1, RPB=2.
template <bool RELU2>
void launch_q8g32_packed4_dispatch(
    const __nv_bfloat16* xp, const uint8_t* qp, const __half2* szp, __nv_bfloat16* op,
    int M, int N, int K, int out_stride, cudaStream_t st, float clamp_scale, float inv_clamp) {
#define G4(MM, SP, RR) q8g32_packedB_gemv_kernel<4, MM, SP, RR, 1, RELU2><<<dim3((N + RR - 1) / RR), SP * RR * 32, 0, st>>>(xp, qp, szp, op, N, K, out_stride, clamp_scale, inv_clamp)
  if (K >= 3072) {
    switch (M) {
      case 1: G4(1,3,2); break; case 2: G4(2,3,2); break; case 3: G4(3,3,2); break; case 4: G4(4,3,2); break;
      case 5: G4(5,3,2); break; case 6: G4(6,1,4); break; case 7: G4(7,1,4); break; case 8: G4(8,1,4); break;
    }
  } else if (K >= 1536) {
    switch (M) {
      case 1: G4(1,2,2); break; case 2: G4(2,2,2); break; case 3: G4(3,2,4); break; case 4: G4(4,2,4); break;
      case 5: G4(5,2,4); break; case 6: G4(6,2,4); break; case 7: G4(7,2,4); break; case 8: G4(8,2,4); break;
    }
  } else {
    switch (M) {
      case 1: G4(1,1,2); break; case 2: G4(2,1,2); break; case 3: G4(3,1,2); break; case 4: G4(4,1,2); break;
      case 5: G4(5,1,2); break; case 6: G4(6,1,2); break; case 7: G4(7,1,2); break; case 8: G4(8,1,2); break;
    }
  }
#undef G4
}

// p4 [N, K/2] bytes, sz [N, K/32, 2] half2 (scale, minimum), up to 8 rows.
torch::Tensor q8g32_packed4_gemv(torch::Tensor x, torch::Tensor p4, torch::Tensor sz) {
  const int M = x.size(0), K = x.size(1), N = p4.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "packed4 gemv supports M<=8");
  TORCH_CHECK(p4.size(1) * 2 == K, "packed4 byte width mismatch");
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  launch_q8g32_packed4_dispatch<false>(xp, p4.data_ptr<uint8_t>(),
                                reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>()), op, M, N, K, N, st, 0.f, 0.f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor q8g32_packed4_gemv_relu2(torch::Tensor x, torch::Tensor p4, torch::Tensor sz, double clamp_scale) {
  const int M = x.size(0), K = x.size(1), N = p4.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "packed4 gemv supports M<=8");
  TORCH_CHECK(p4.size(1) * 2 == K, "packed4 byte width mismatch");
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  launch_q8g32_packed4_dispatch<true>(xp, p4.data_ptr<uint8_t>(),
                                reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>()), op, M, N, K, N, st,
                                static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor q8g32_asym_gemv(torch::Tensor x, torch::Tensor q, torch::Tensor sz) {
  const int M = x.size(0), K = x.size(1), N = q.size(0);
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  auto* qp = q.data_ptr<uint8_t>();
  auto* szp = reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>());
  for (int m0 = 0; m0 < M; m0 += 16) {
    int dm = (M - m0) > 16 ? 16 : (M - m0);
    launch_q8g32_asym_dispatch(xp + static_cast<int64_t>(m0) * K, qp, szp,
                               op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor q8g32_asym_gemv_with_bf16_tail(
    torch::Tensor x, torch::Tensor q, torch::Tensor sz, torch::Tensor w_tail) {
  const int M = x.size(0), K = x.size(1), N = q.size(0), N_tail = w_tail.size(0);
  const int N_tot = N + N_tail;
  auto out = torch::empty({M, N_tot}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  auto* qp = q.data_ptr<uint8_t>();
  auto* szp = reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_tail.data_ptr<at::BFloat16>());
  for (int m0 = 0; m0 < M; m0 += 16) {
    int dm = (M - m0) > 16 ? 16 : (M - m0);
    launch_q8g32_asym_dispatch(xp + static_cast<int64_t>(m0) * K, qp, szp,
                               op + static_cast<int64_t>(m0) * N_tot, dm, N, K, N_tot, st);
  }
  launch_bf16_tail(xp, wp, op, M, N_tail, K, N_tot, N, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_q8g32_asym", &pack_q8g32_asym);
  m.def("q8g32_packed5_gemv_with_bf16_tail", &q8g32_packed5_gemv_with_bf16_tail);
  m.def("q8g32_asym_gemv", &q8g32_asym_gemv);
  m.def("q8g32_asym_gemv_with_bf16_tail", &q8g32_asym_gemv_with_bf16_tail);
  m.def("q8g32_packed4_gemv", &q8g32_packed4_gemv);
  m.def("q8g32_packed4_gemv_relu2", &q8g32_packed4_gemv_relu2);
}
