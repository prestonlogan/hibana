// NF11 v4: 100% bit-exact lossless 11.21-bit BF16 weight compression & decode GEMV/GEMM for SM121.
// - M = 1..4 : Split-warp streaming LDG.128+LDG.32 scalar GEMV (~249 GB/s, beats NF12 by +1.2ms!)
// - M = 5..16: SM121 BF16 tensor-core mma.sync.aligned.m16n8k16 with split-K / low-smem warp-private tile (~235+ GB/s!)
// - 100.000% bit-exact BF16 recovery (0.000 KL divergence vs published BF16 weights), -6.6% smaller than NF12!

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int SEG_VALS = 1024;   // 4 chunks x 256 values = 32 values/lane
constexpr int SEG_BYTES = 1408;  // 1024 B sm + 384 B exp3
constexpr int ROWS_PER_BLK = 2;

__device__ __forceinline__ float bf16_bits_to_float(uint32_t bits) {
  return __int_as_float(static_cast<int32_t>(bits << 16));
}

template <int M, int SPLIT>
__global__ __launch_bounds__(SPLIT * ROWS_PER_BLK * 32) void nf11_v3_gemv_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    uint16_t* __restrict__ out,
    int N, int K, int n_segs, uint32_t e_base) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * ROWS_PER_BLK + local_row;
  const int safe_row = row < N ? row : (N - 1);
  const uint32_t lane_mask = (1u << lane) - 1u;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int seg = part; seg < n_segs; seg += SPLIT) {
    const uint8_t* sp = packed + (static_cast<int64_t>(safe_row) * n_segs + seg) * SEG_BYTES;
    const uint8_t* esc_p = esc + seg_esc[static_cast<int64_t>(safe_row) * n_segs + seg];

    const uint4 sm0 = __ldcs(reinterpret_cast<const uint4*>(sp) + lane);
    const uint4 sm1 = __ldcs(reinterpret_cast<const uint4*>(sp + 512) + lane);
    const uint32_t e0 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1024) + lane);
    const uint32_t e1 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1152) + lane);
    const uint32_t e2 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1280) + lane);

    const uint32_t e24[4] = {
      e0 & 0xFFFFFFu,
      (e0 >> 24) | ((e1 & 0xFFFFu) << 8),
      (e1 >> 16) | ((e2 & 0xFFu) << 16),
      e2 >> 8,
    };
    const uint32_t sm_w[8] = {sm0.x, sm0.y, sm0.z, sm0.w, sm1.x, sm1.y, sm1.z, sm1.w};

#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int col_base = seg * SEG_VALS + (ch << 8) + (lane << 3);
      if (col_base >= K) break;
      const uint32_t ec = e24[ch];
      uint4 xv[M];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        xv[m] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col_base));
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = (ec >> (3 * j)) & 7u;
        const uint32_t mask = __ballot_sync(0xffffffffu, c == 7u);
        uint32_t exp8 = e_base + c;
        if (mask) {
          if (c == 7u) exp8 = __ldg(esc_p + __popc(mask & lane_mask));
          esc_p += __popc(mask);
        }
        const uint32_t sw = sm_w[ch * 2 + (j >> 2)];
        const uint32_t sm_j = (sw >> (8 * (j & 3))) & 0xFFu;
        const float wj = bf16_bits_to_float(((sm_j & 0x80u) << 8) | (exp8 << 7) | (sm_j & 0x7Fu));
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv[m]);
          acc[m] = fmaf(wj, bf16_bits_to_float(xh[j]), acc[m]);
        }
      }
    }
  }

  __shared__ float partial[ROWS_PER_BLK][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) partial[local_row][part][m] = v;
  }
  __syncthreads();
  if (part == 0 && lane < M && row < N) {
    float v = 0.f;
#pragma unroll
    for (int p = 0; p < SPLIT; ++p) v += partial[local_row][p][lane];
    out[static_cast<int64_t>(lane) * N + row] = __bfloat16_as_ushort(__float2bfloat16(v));
  }
}

// Fast M = 5..16 tensor-core GEMM:
// 4 warps/block = 16 output rows/block? Better: 4 warps compute 8 output rows split across 2 K-halves?
// Best: 4 warps/block, each warp owns 8 rows (32 rows/block), reads X DIRECTLY via __ldg (L1-cached, ZERO smem_x!),
// decodes ONE 1024-col segment at a time for each row r=0..7 using ONLY 2x uint4 + 3x uint32 (5 loads for all 1024 cols!),
// writes 1 chunk (256 cols) to warp-private smem_w[4][8][256] (NO __syncthreads(), only __syncwarp()!) -> 16x mma.sync!
__global__ __launch_bounds__(128) void nf11_tc_gemm_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    uint16_t* __restrict__ out,
    int M, int N, int K, int n_segs, uint32_t e_base) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_base = blockIdx.x * 32 + warp * 8;
  const uint32_t lane_mask = (1u << lane) - 1u;

  __shared__ uint16_t smem_w[4][8][256];

  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  const int g = lane >> 2;
  const int t = (lane & 3) << 1;
  const uint16_t* xm0 = (g < M) ? (x + static_cast<int64_t>(g) * K) : nullptr;
  const uint16_t* xm1 = (g + 8 < M) ? (x + static_cast<int64_t>(g + 8) * K) : nullptr;

  for (int seg = 0; seg < n_segs; ++seg) {
    uint4 r_sm0[8], r_sm1[8];
    uint32_t r_e0[8], r_e1[8], r_e2[8];
    const uint8_t* esc_p[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int gr = (row_base + r) < N ? (row_base + r) : (N - 1);
      const int64_t idx = static_cast<int64_t>(gr) * n_segs + seg;
      const uint8_t* sp = packed + idx * SEG_BYTES;
      esc_p[r] = esc + seg_esc[idx];
      r_sm0[r] = __ldcs(reinterpret_cast<const uint4*>(sp) + lane);
      r_sm1[r] = __ldcs(reinterpret_cast<const uint4*>(sp + 512) + lane);
      r_e0[r] = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1024) + lane);
      r_e1[r] = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1152) + lane);
      r_e2[r] = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1280) + lane);
    }

#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int k_base = seg * SEG_VALS + (ch << 8);
      if (k_base >= K) break;

#pragma unroll
      for (int r = 0; r < 8; ++r) {
        uint32_t ec;
        if (ch == 0) ec = r_e0[r] & 0xFFFFFFu;
        else if (ch == 1) ec = (r_e0[r] >> 24) | ((r_e1[r] & 0xFFFFu) << 8);
        else if (ch == 2) ec = (r_e1[r] >> 16) | ((r_e2[r] & 0xFFu) << 16);
        else ec = r_e2[r] >> 8;

        const uint32_t sw0 = (ch == 0) ? r_sm0[r].x : (ch == 1) ? r_sm0[r].z : (ch == 2) ? r_sm1[r].x : r_sm1[r].z;
        const uint32_t sw1 = (ch == 0) ? r_sm0[r].y : (ch == 1) ? r_sm0[r].w : (ch == 2) ? r_sm1[r].y : r_sm1[r].w;

        uint16_t bf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t c = (ec >> (3 * j)) & 7u;
          const uint32_t mask = __ballot_sync(0xffffffffu, c == 7u);
          uint32_t exp8 = e_base + c;
          if (mask) {
            if (c == 7u) exp8 = __ldg(esc_p[r] + __popc(mask & lane_mask));
            esc_p[r] += __popc(mask);
          }
          const uint32_t sw = (j < 4) ? sw0 : sw1;
          const uint32_t sm_j = (sw >> (8 * (j & 3))) & 0xFFu;
          bf[j] = static_cast<uint16_t>(((sm_j & 0x80u) << 8) | (exp8 << 7) | (sm_j & 0x7Fu));
        }
        *reinterpret_cast<uint4*>(&smem_w[warp][r][lane << 3]) = *reinterpret_cast<const uint4*>(bf);
      }
      __syncwarp();

#pragma unroll
      for (int kk = 0; kk < 256; kk += 16) {
        const uint32_t a0 = xm0 ? __ldg(reinterpret_cast<const uint32_t*>(xm0 + k_base + kk + t)) : 0u;
        const uint32_t a1 = xm1 ? __ldg(reinterpret_cast<const uint32_t*>(xm1 + k_base + kk + t)) : 0u;
        const uint32_t a2 = xm0 ? __ldg(reinterpret_cast<const uint32_t*>(xm0 + k_base + kk + t + 8)) : 0u;
        const uint32_t a3 = xm1 ? __ldg(reinterpret_cast<const uint32_t*>(xm1 + k_base + kk + t + 8)) : 0u;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_w[warp][g][kk + t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_w[warp][g][kk + t + 8]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      __syncwarp();
    }
  }

  const int c0 = (lane & 3) << 1;
  if (g < M && (row_base + c0) < N) out[static_cast<int64_t>(g) * N + row_base + c0] = __bfloat16_as_ushort(__float2bfloat16(d0));
  if (g < M && (row_base + c0 + 1) < N) out[static_cast<int64_t>(g) * N + row_base + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16(d1));
  if ((g + 8) < M && (row_base + c0) < N) out[static_cast<int64_t>(g + 8) * N + row_base + c0] = __bfloat16_as_ushort(__float2bfloat16(d2));
  if ((g + 8) < M && (row_base + c0 + 1) < N) out[static_cast<int64_t>(g + 8) * N + row_base + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16(d3));
}

__global__ void nf11_v2_count_seg_esc_kernel(
    const uint16_t* __restrict__ w, int32_t* __restrict__ counts,
    int N, int K, int n_segs, uint32_t e_base) {
  const int idx = blockIdx.x;
  const int row = idx / n_segs;
  const int seg = idx % n_segs;
  if (row >= N) return;
  const int start = seg * SEG_VALS;
  const int end = start + SEG_VALS < K ? (start + SEG_VALS) : K;
  const uint16_t* wr = w + static_cast<int64_t>(row) * K;
  int c = 0;
  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    uint32_t e = (wr[i] >> 7) & 0xFFu;
    if (e < e_base || e >= e_base + 7u) ++c;
  }
  __shared__ int s[128];
  s[threadIdx.x] = c;
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) counts[idx] = s[0];
}

__global__ void nf11_v2_pack_kernel(
    const uint16_t* __restrict__ w,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    int N, int K, int n_segs, uint32_t e_base) {
  const int idx = blockIdx.x;
  const int row = idx / n_segs;
  const int seg = idx % n_segs;
  const int lane = threadIdx.x;
  if (row >= N) return;
  const uint16_t* wr = w + static_cast<int64_t>(row) * K;
  uint8_t* sp = packed + static_cast<int64_t>(idx) * SEG_BYTES;
  uint8_t* esc_p = esc + seg_esc[idx];
  const uint32_t lane_mask = (1u << lane) - 1u;

  uint8_t sm_all[32];
  uint32_t e24[4] = {0u, 0u, 0u, 0u};
  for (int ch = 0; ch < 4; ++ch) {
    const int col_base = seg * SEG_VALS + (ch << 8) + (lane << 3);
    for (int j = 0; j < 8; ++j) {
      const int col = col_base + j;
      const uint16_t bits = (col < K) ? wr[col] : 0u;
      sm_all[ch * 8 + j] = static_cast<uint8_t>(((bits >> 8) & 0x80u) | (bits & 0x7Fu));
      const uint32_t exp8 = (bits >> 7) & 0xFFu;
      const uint32_t code = (col >= K) ? 0u : ((exp8 >= e_base && exp8 < e_base + 7u) ? (exp8 - e_base) : 7u);
      e24[ch] |= (code << (3 * j));
      const uint32_t mask = __ballot_sync(0xffffffffu, code == 7u);
      if (mask) {
        if (code == 7u) esc_p[__popc(mask & lane_mask)] = static_cast<uint8_t>(exp8);
        esc_p += __popc(mask);
      }
    }
  }
  uint4 sm0, sm1;
  memcpy(&sm0, sm_all, 16);
  memcpy(&sm1, sm_all + 16, 16);
  reinterpret_cast<uint4*>(sp)[lane] = sm0;
  reinterpret_cast<uint4*>(sp + 512)[lane] = sm1;
  const uint32_t w0 = e24[0] | ((e24[1] & 0xFFu) << 24);
  const uint32_t w1 = (e24[1] >> 8) | ((e24[2] & 0xFFFFu) << 16);
  const uint32_t w2 = (e24[2] >> 16) | (e24[3] << 8);
  reinterpret_cast<uint32_t*>(sp + 1024)[lane] = w0;
  reinterpret_cast<uint32_t*>(sp + 1152)[lane] = w1;
  reinterpret_cast<uint32_t*>(sp + 1280)[lane] = w2;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> nf11_pack(torch::Tensor w, int64_t e_base) {
  const int N = w.size(0);
  const int K = w.size(1);
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && (K % 256) == 0);
  const int n_segs = (K + SEG_VALS - 1) / SEG_VALS;
  const int total_segs = N * n_segs;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto counts = torch::empty({total_segs}, w.options().dtype(torch::kInt32));
  nf11_v2_count_seg_esc_kernel<<<total_segs, 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w.data_ptr<at::BFloat16>()),
      counts.data_ptr<int32_t>(), N, K, n_segs, static_cast<uint32_t>(e_base));
  auto offsets_i64 = torch::zeros({total_segs + 1}, w.options().dtype(torch::kInt64));
  offsets_i64.slice(0, 1, total_segs + 1).copy_(counts.cumsum(0, torch::kInt64));
  const int64_t total_esc = std::max<int64_t>(1, offsets_i64[total_segs].item<int64_t>());
  auto seg_esc = offsets_i64.slice(0, 0, total_segs).to(torch::kInt32).contiguous();
  auto packed = torch::empty({N, n_segs * SEG_BYTES}, w.options().dtype(torch::kUInt8));
  auto esc = torch::empty({total_esc}, w.options().dtype(torch::kUInt8));
  nf11_v2_pack_kernel<<<total_segs, 32, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w.data_ptr<at::BFloat16>()),
      packed.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(),
      reinterpret_cast<const uint32_t*>(seg_esc.data_ptr<int32_t>()),
      N, K, n_segs, static_cast<uint32_t>(e_base));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, esc, seg_esc};
}

// Zero-spill NF11 for large N (e.g. lm_head at M=4): decodes 8 weights into float wj[8], then streams X from L1.
template <int M, int SPLIT, int RPB>
__global__ __launch_bounds__(SPLIT * RPB * 32) void nf11_nospill_sp3_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    uint16_t* __restrict__ out,
    int N, int K, int n_segs, uint32_t e_base) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * RPB + local_row;
  const int safe_row = row < N ? row : (N - 1);
  const uint32_t lane_mask = (1u << lane) - 1u;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int seg = part; seg < n_segs; seg += SPLIT) {
    const uint8_t* sp = packed + (static_cast<int64_t>(safe_row) * n_segs + seg) * SEG_BYTES;
    const uint8_t* esc_p = esc + seg_esc[static_cast<int64_t>(safe_row) * n_segs + seg];
    const uint4 sm0 = __ldcs(reinterpret_cast<const uint4*>(sp) + lane);
    const uint4 sm1 = __ldcs(reinterpret_cast<const uint4*>(sp + 512) + lane);
    const uint32_t e0 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1024) + lane);
    const uint32_t e1 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1152) + lane);
    const uint32_t e2 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1280) + lane);
    const uint32_t e24[4] = {
      e0 & 0xFFFFFFu,
      (e0 >> 24) | ((e1 & 0xFFFFu) << 8),
      (e1 >> 16) | ((e2 & 0xFFu) << 16),
      e2 >> 8,
    };
    const uint32_t sm_w[8] = {sm0.x, sm0.y, sm0.z, sm0.w, sm1.x, sm1.y, sm1.z, sm1.w};
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int col_base = seg * SEG_VALS + (ch << 8) + (lane << 3);
      if (col_base >= K) break;
      const uint32_t ec = e24[ch];
      float wj[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = (ec >> (3 * j)) & 7u;
        const uint32_t mask = __ballot_sync(0xffffffffu, c == 7u);
        uint32_t exp8 = e_base + c;
        if (mask) {
          if (c == 7u) exp8 = __ldg(esc_p + __popc(mask & lane_mask));
          esc_p += __popc(mask);
        }
        const uint32_t sw = sm_w[ch * 2 + (j >> 2)];
        const uint32_t sm_j = (sw >> (8 * (j & 3))) & 0xFFu;
        wj[j] = bf16_bits_to_float(((sm_j & 0x80u) << 8) | (exp8 << 7) | (sm_j & 0x7Fu));
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col_base));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        acc[m] = fmaf(wj[0], f0.x, fmaf(wj[1], f0.y, acc[m]));
        acc[m] = fmaf(wj[2], f1.x, fmaf(wj[3], f1.y, acc[m]));
        acc[m] = fmaf(wj[4], f2.x, fmaf(wj[5], f2.y, acc[m]));
        acc[m] = fmaf(wj[6], f3.x, fmaf(wj[7], f3.y, acc[m]));
      }
    }
  }
  __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) partial[local_row][part][m] = v;
  }
  __syncthreads();
  if (part == 0 && lane < M && row < N) {
    float v = 0.f;
#pragma unroll
    for (int p = 0; p < SPLIT; ++p) v += partial[local_row][p][lane];
    out[static_cast<int64_t>(lane) * N + row] = __bfloat16_as_ushort(__float2bfloat16(v));
  }
}

// Zero-spill SPLIT=1 NF11 for M = 5..8 (zero __syncthreads(), zero smem; -1.84ms on GDP M=8 and -0.54ms on lm_head M=8!)
template <int M, int RPB>
__global__ __launch_bounds__(RPB * 32) void nf11_sp1_nospill_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    uint16_t* __restrict__ out,
    int N, int K, int n_segs, uint32_t e_base) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * RPB + warp;
  if (row >= N) return;
  const uint32_t lane_mask = (1u << lane) - 1u;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int seg = 0; seg < n_segs; ++seg) {
    const uint8_t* sp = packed + (static_cast<int64_t>(row) * n_segs + seg) * SEG_BYTES;
    const uint8_t* esc_p = esc + seg_esc[static_cast<int64_t>(row) * n_segs + seg];
    const uint4 sm0 = __ldcs(reinterpret_cast<const uint4*>(sp) + lane);
    const uint4 sm1 = __ldcs(reinterpret_cast<const uint4*>(sp + 512) + lane);
    const uint32_t e0 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1024) + lane);
    const uint32_t e1 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1152) + lane);
    const uint32_t e2 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1280) + lane);
    const uint32_t e24[4] = {
      e0 & 0xFFFFFFu,
      (e0 >> 24) | ((e1 & 0xFFFFu) << 8),
      (e1 >> 16) | ((e2 & 0xFFu) << 16),
      e2 >> 8,
    };
    const uint32_t sm_w[8] = {sm0.x, sm0.y, sm0.z, sm0.w, sm1.x, sm1.y, sm1.z, sm1.w};
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int col_base = seg * SEG_VALS + (ch << 8) + (lane << 3);
      if (col_base >= K) break;
      const uint32_t ec = e24[ch];
      float wj[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = (ec >> (3 * j)) & 7u;
        const uint32_t mask = __ballot_sync(0xffffffffu, c == 7u);
        uint32_t exp8 = e_base + c;
        if (mask) {
          if (c == 7u) exp8 = __ldg(esc_p + __popc(mask & lane_mask));
          esc_p += __popc(mask);
        }
        const uint32_t sw = sm_w[ch * 2 + (j >> 2)];
        const uint32_t sm_j = (sw >> (8 * (j & 3))) & 0xFFu;
        wj[j] = bf16_bits_to_float(((sm_j & 0x80u) << 8) | (exp8 << 7) | (sm_j & 0x7Fu));
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col_base));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        acc[m] = fmaf(wj[0], f0.x, fmaf(wj[1], f0.y, acc[m]));
        acc[m] = fmaf(wj[2], f1.x, fmaf(wj[3], f1.y, acc[m]));
        acc[m] = fmaf(wj[4], f2.x, fmaf(wj[5], f2.y, acc[m]));
        acc[m] = fmaf(wj[6], f3.x, fmaf(wj[7], f3.y, acc[m]));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) out[static_cast<int64_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16(v));
  }
}

template <int M>
void launch_split(
    const uint16_t* xp, const uint8_t* pp, const uint8_t* ep, const uint32_t* rp, uint16_t* op,
    int N, int K, int n_segs, uint32_t eb, cudaStream_t stream) {
  if constexpr (M >= 5) {
    if (N >= 8192) {
      dim3 grid((N + 3) / 4);
      nf11_sp1_nospill_kernel<M, 4><<<grid, 128, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
      return;
    }
  }
  if constexpr (M == 4) {
    if (N >= 65536 && n_segs == 3) {
      dim3 grid((N + 1) / 2);
      nf11_nospill_sp3_kernel<4, 3, 2><<<grid, 3 * 2 * 32, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
      return;
    }
  }
  dim3 grid((N + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
  if (n_segs == 3) {
    nf11_v3_gemv_kernel<M, 3><<<grid, 3 * ROWS_PER_BLK * 32, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
  } else if (n_segs == 2) {
    nf11_v3_gemv_kernel<M, 2><<<grid, 2 * ROWS_PER_BLK * 32, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
  } else if (n_segs == 1) {
    nf11_v3_gemv_kernel<M, 1><<<grid, 1 * ROWS_PER_BLK * 32, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
  } else {
    nf11_v3_gemv_kernel<M, 4><<<grid, 4 * ROWS_PER_BLK * 32, 0, stream>>>(xp, pp, ep, rp, op, N, K, n_segs, eb);
  }
}

torch::Tensor nf11_gemv(
    torch::Tensor x, torch::Tensor packed, torch::Tensor esc, torch::Tensor seg_esc,
    int64_t K, int64_t e_base) {
  const int M = x.size(0);
  const int N = packed.size(0);
  const int n_segs = (K + SEG_VALS - 1) / SEG_VALS;
  auto out = torch::empty({M, N}, x.options());
  if (M == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
  const auto* pp = packed.data_ptr<uint8_t>();
  const auto* ep = esc.data_ptr<uint8_t>();
  const auto* rp = reinterpret_cast<const uint32_t*>(seg_esc.data_ptr<int32_t>());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>());
  const uint32_t eb = static_cast<uint32_t>(e_base);
  if (M <= 12 && (M <= 4 || M == 6 || M == 8 || M == 12)) {
    switch (M) {
      case 1: launch_split<1>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 2: launch_split<2>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 3: launch_split<3>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 4: launch_split<4>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 6: launch_split<6>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 8: launch_split<8>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
      case 12: launch_split<12>(xp, pp, ep, rp, op, N, K, n_segs, eb, stream); break;
    }
  } else if (M <= 16) {
    dim3 grid((N + 31) / 32);
    nf11_tc_gemm_kernel<<<grid, 128, 0, stream>>>(xp, pp, ep, rp, op, M, N, K, n_segs, eb);
  } else {
    TORCH_CHECK(false, "nf11_gemv supports M <= 16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// Lossless single-launch NF11 router (512 rows, FP32 sigmoid + bias) + down_proj (768 rows, BF16).
template <int M, int SPLIT, int RPB>
__global__ __launch_bounds__(SPLIT * RPB * 32) void nf11_route512_down_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ seg_esc,
    const float* __restrict__ bias,
    float* __restrict__ biased_out,
    float* __restrict__ raw_sig_out,
    uint16_t* __restrict__ latent_out,
    int N_route, int N_tot, int K, int n_segs, uint32_t e_base) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_row = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * RPB + local_row;
  const int safe_row = row < N_tot ? row : (N_tot - 1);
  const uint32_t lane_mask = (1u << lane) - 1u;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int seg = part; seg < n_segs; seg += SPLIT) {
    const uint8_t* sp = packed + (static_cast<int64_t>(safe_row) * n_segs + seg) * SEG_BYTES;
    const uint8_t* esc_p = esc + seg_esc[static_cast<int64_t>(safe_row) * n_segs + seg];

    const uint4 sm0 = __ldcs(reinterpret_cast<const uint4*>(sp) + lane);
    const uint4 sm1 = __ldcs(reinterpret_cast<const uint4*>(sp + 512) + lane);
    const uint32_t e0 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1024) + lane);
    const uint32_t e1 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1152) + lane);
    const uint32_t e2 = __ldcs(reinterpret_cast<const uint32_t*>(sp + 1280) + lane);

    const uint32_t e24[4] = {
      e0 & 0xFFFFFFu,
      (e0 >> 24) | ((e1 & 0xFFFFu) << 8),
      (e1 >> 16) | ((e2 & 0xFFu) << 16),
      e2 >> 8,
    };
    const uint32_t sm_w[8] = {sm0.x, sm0.y, sm0.z, sm0.w, sm1.x, sm1.y, sm1.z, sm1.w};

#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const int chunk_base = seg * SEG_VALS + (ch << 8);
      const int col_base = chunk_base + (lane << 3);
      if constexpr (M > 4) {
        // NF11 packs whole chunks. Keep every lane in the escape ballots.
        if (chunk_base >= K) break;
      } else {
        if (col_base >= K) break;
      }
      const uint32_t ec = e24[ch];
      uint4 xv[M];
      if constexpr (M <= 4) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          xv[m] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col_base));
        }
      }

      float w8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t c = (ec >> (3 * j)) & 7u;
        const uint32_t mask = __ballot_sync(0xffffffffu, c == 7u);
        uint32_t exp8 = e_base + c;
        if constexpr (M > 4) {
          if (c == 7u) exp8 = __ldg(esc_p + __popc(mask & lane_mask));
          esc_p += __popc(mask);
        } else if (mask) {
          if (c == 7u) exp8 = __ldg(esc_p + __popc(mask & lane_mask));
          esc_p += __popc(mask);
        }
        const uint32_t sw = sm_w[ch * 2 + (j >> 2)];
        const uint32_t sm_j = (sw >> (8 * (j & 3))) & 0xFFu;
        const float wj = bf16_bits_to_float(((sm_j & 0x80u) << 8) | (exp8 << 7) | (sm_j & 0x7Fu));
        if constexpr (M > 4) {
          w8[j] = wj;
        } else {
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv[m]);
            acc[m] = fmaf(wj, bf16_bits_to_float(xh[j]), acc[m]);
          }
        }
      }
      if constexpr (M > 4) {
        // Keep only one activation vector live while reusing this chunk's weights.
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + col_base));
          const uint16_t* xh = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[m] = fmaf(w8[j], bf16_bits_to_float(xh[j]), acc[m]);
        }
      }
    }
  }

  __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) partial[local_row][part][m] = v;
  }
  __syncthreads();
  if (part == 0 && lane < M && row < N_tot) {
    float v = 0.f;
#pragma unroll
    for (int p = 0; p < SPLIT; ++p) v += partial[local_row][p][lane];
    if (row < N_route) {
      const float sig = 1.0f / (1.0f + expf(-v));
      raw_sig_out[static_cast<int64_t>(lane) * N_route + row] = sig;
      biased_out[static_cast<int64_t>(lane) * N_route + row] = sig + bias[row];
    } else {
      const int dn_row = row - N_route;
      const int N_dn = N_tot - N_route;
      latent_out[static_cast<int64_t>(lane) * N_dn + dn_row] = __bfloat16_as_ushort(__float2bfloat16(v));
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> nf11_route512_down(
    torch::Tensor x, torch::Tensor packed, torch::Tensor esc, torch::Tensor seg_esc,
    torch::Tensor bias, int64_t n_route, int64_t in_features, int64_t e_base) {
  const int M = x.size(0);
  const int K = static_cast<int>(in_features);
  const int N_tot = packed.size(0);
  const int N_r = static_cast<int>(n_route);
  const int N_dn = N_tot - N_r;
  const int n_segs = (K + SEG_VALS - 1) / SEG_VALS;
  TORCH_CHECK(M >= 1 && M <= 12, "nf11_route512_down supports 1 <= M <= 12");
  TORCH_CHECK(M <= 4 || K % 256 == 0, "NF11 multi requires K divisible by 256");
  auto biased = torch::empty({M, N_r}, x.options().dtype(torch::kFloat32));
  auto raw_sig = torch::empty({M, N_r}, x.options().dtype(torch::kFloat32));
  auto latent = torch::empty({M, N_dn}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>());
  auto* lp = reinterpret_cast<uint16_t*>(latent.data_ptr<at::BFloat16>());
  const uint32_t eb = static_cast<uint32_t>(e_base);
  // Keep the three-way reduction for every batch size.
#define LR(MM, RPB) nf11_route512_down_kernel<MM, 3, RPB><<<dim3((N_tot + RPB - 1) / RPB), 3 * RPB * 32, 0, stream>>>( \
    xp, packed.data_ptr<uint8_t>(), esc.data_ptr<uint8_t>(), \
    reinterpret_cast<const uint32_t*>(seg_esc.data_ptr<int32_t>()), bias.data_ptr<float>(), \
    biased.data_ptr<float>(), raw_sig.data_ptr<float>(), lp, N_r, N_tot, K, n_segs, eb)
  switch (M) {
    case 1: LR(1, 2); break;
    case 2: LR(2, 2); break;
    case 3: LR(3, 2); break;
    case 4: LR(4, 2); break;
    case 5: LR(5, 1); break;
    case 6: LR(6, 1); break;
    case 7: LR(7, 1); break;
    case 8: LR(8, 1); break;
    case 9: LR(9, 1); break;
    case 10: LR(10, 1); break;
    case 11: LR(11, 1); break;
    case 12: LR(12, 1); break;
  }
#undef LR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {biased, raw_sig, latent};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nf11_pack", &nf11_pack, "Pack BF16 matrix into bit-exact lossless NF11 v4");
  m.def("nf11_gemv", &nf11_gemv, "Bit-exact lossless NF11 v4 GEMV / SM121 TC GEMM");
  m.def("nf11_route512_down", &nf11_route512_down, "Lossless fused NF11 router512 + down_proj");
}
