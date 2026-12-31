// SPDX-License-Identifier: Apache-2.0
// NyoomFloat12 (NF12) decode and verification GEMM kernels (`kernels/nf12.py`): lossless 12-bit weight compression
// for bandwidth-bound BF16 projections (`M <= 4` via `gemv`, `1 <= M <= 48` via tensor-core `qkv`), bit-for-bit
// identical to BF16 FP32-accumulated projections in `csrc/inkling.cu` while reading three quarters of the bytes.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

void check(bool ok, const char* what) { TORCH_CHECK(ok, "nf12 kernels: ", what); }

__device__ __forceinline__ float bf16_to_float(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }

__device__ __forceinline__ uint16_t float_to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
}

// Programmatic dependent launch: a kernel launched with it may start while the one before it finishes, and reads what
// that one wrote only after `grid_wait`; `grid_launch` lets the next one start once all of this one's blocks run.
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Eight BF16 values of an NF12 group (`kernels/nf12.py`): `meta` holds each value's sign and E3..E1, two values a
// byte, the odd value's at their BF16 places and the even one's in the places of the dropped 0111; `lo0` and `lo1`
// hold the eight low bytes. Value 2j is the low half of word j.
__device__ __forceinline__ uint4 nf12_decode(uint32_t meta, uint32_t lo0, uint32_t lo1) {
  const uint32_t odd = (meta & 0x87878787u) | 0x38383838u;
  const uint32_t even = ((meta << 1) & 0x80808080u) | ((meta >> 3) & 0x07070707u) | 0x38383838u;
  const uint32_t h03 = __byte_perm(even, odd, 0x1504), h47 = __byte_perm(even, odd, 0x3726);  // high bytes 1 0 3 2, 5 4 7 6
  return make_uint4(__byte_perm(h03, lo0, 0x0514), __byte_perm(h03, lo0, 0x2736), __byte_perm(h47, lo1, 0x0514), __byte_perm(h47, lo1, 0x2736));
}

__device__ __forceinline__ unsigned load_pair(const uint16_t* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kGemvRows = 4;       // activation rows `gemv` stages in one launch
constexpr int kGemvChunks = 3;     // 384-byte NF12 chunks (256 BF16 values each) a warp loads up front
constexpr int kGemvPerBlock = 2;   // output rows a block
constexpr int kGemvMaxSplit = 16;  // warps a row at most: up to 16 x 3 x 256 = 12,288 columns

// y[m, n] = BF16(s * sum_k x[m, k] * w[n, k]) in FP32 for an NF12 matrix (1..4 rows, 1..3 stacked segments).
// A lane reads its group's 12 bytes of a 384-byte chunk, rebuilds the eight BF16 values (escaped groups from `escapes`),
// and scales the FP32 sums by s = 2^-shift: bit-for-bit identical to `inkling.cu`'s BF16 `gemv_kernel`.
template <int M, bool OUT_FP32 = false>
__global__ void __launch_bounds__(kGemvMaxSplit * kGemvPerBlock * 32) gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                                                  const float* __restrict__ scales, void* __restrict__ out,
                                                                                  int n, int k, int first, int second, int64_t set_stride,
                                                                                  const uint4* __restrict__ escapes) {
  constexpr int kVec = 8;  // weights an NF12 group's 12 bytes hold
  grid_launch();
  const int split = blockDim.x / (32 * kGemvPerBlock);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, part = warp % split;
  const int row = blockIdx.x * kGemvPerBlock + warp / split;
  const int c0 = part * kGemvChunks * 32 * kVec + lane * kVec;
  uint32_t meta[kGemvChunks];
  uint2 low[kGemvChunks];
#pragma unroll
  for (int i = 0; i < kGemvChunks; ++i) {
    const uint8_t* chunk = w + static_cast<int64_t>(row < n ? row : n - 1) * (k / 2 * 3) + (part * kGemvChunks + i) * 384;
    const bool in = c0 + i * 32 * kVec < k;
    meta[i] = in ? __ldcs(reinterpret_cast<const uint32_t*>(chunk) + lane) : 0x80808080u;  // past the row: no escape
    low[i] = in ? __ldcs(reinterpret_cast<const uint2*>(chunk + 128) + lane) : make_uint2(0u, 0u);
  }
  grid_wait();
  const int segment = (row >= first) + (row >= second);
  const uint16_t* xs = x + segment * set_stride + c0;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < kGemvChunks; ++i) {
    if (c0 + i * 32 * kVec < k) {
      uint4 group = nf12_decode(meta[i], low[i].x, low[i].y);
      if (__any_sync(0xffffffffu, meta[i] == 0u) && meta[i] == 0u) {
        group = __ldg(escapes + low[i].x);
      }
      const uint16_t* wh = reinterpret_cast<const uint16_t*>(&group);
      float wf[kVec];
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        wf[j] = bf16_to_float(wh[j]);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xs + m * k + i * 32 * kVec));
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xv);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
          acc[m] = fmaf(wf[j], bf16_to_float(xh[j]), acc[m]);
        }
      }
    }
  }
  __shared__ float partial[kGemvMaxSplit * kGemvPerBlock][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      partial[warp][m] = v;
    }
  }
  __syncthreads();
  if (part == 0 && lane < M && row < n) {
    float v = 0.f;
    for (int p = 0; p < split; ++p) {
      v += partial[warp + p][lane];
    }
    const float scaled = v * scales[segment];
    if constexpr (OUT_FP32) {
      static_cast<float*>(out)[static_cast<int64_t>(lane) * n + row] = scaled;
    } else {
      static_cast<uint16_t*>(out)[static_cast<int64_t>(lane) * n + row] = float_to_bf16(scaled);
    }
  }
}

constexpr int kQkvRows = 48;   // activation rows `qkv` takes (NT = 1..6 eight-row groups)
constexpr int kQkvTile = 32;   // output rows a block
constexpr int kQkvK = 256;     // columns a step
constexpr int kQkvSplit = 4;   // warp groups splitting a step's columns
constexpr int kQkvThreads = kQkvTile * 2 * kQkvSplit;

// Tensor-core NF12 projection for up to 48 rows (NT = 1..6 eight-row groups, 1..3 stacked segments, optional split-K).
// Overlaps the main-loop staging tiles (`sw`, `sx`) with the epilogue's `partial` buffer in shared memory so all
// NT = 1..6 instantiations fit within 48 KiB of static shared memory (max 42,240 bytes at NT = 6).
template <int NT, bool OUT_FP32 = false>
__global__ void __launch_bounds__(kQkvThreads) qkv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                                          const float* __restrict__ scales, void* __restrict__ y, int rows, int k,
                                                          int n, int first, int second, int64_t set_stride,
                                                          const uint4* __restrict__ escapes, float* __restrict__ ws, int* __restrict__ done) {
  grid_launch();
  int tile = blockIdx.x, seg = 0, begin = 0, end = first;
  const int tiles0 = (first + kQkvTile - 1) / kQkvTile, tiles1 = (second - first + kQkvTile - 1) / kQkvTile;
  if (tile >= tiles0) {
    tile -= tiles0;
    if (tile < tiles1) { seg = 1; begin = first; end = second; }
    else { seg = 2; tile -= tiles1; begin = second; end = n; }
  }
  const int base = begin + tile * kQkvTile;
  const int tid = threadIdx.x, warp = (tid / 32) % (kQkvTile / 16), part = tid / (kQkvTile * 2), lane = tid % 32;
  const int r = lane / 4, kp = lane % 4 * 2;
  const uint16_t* xs = x + seg * set_stride;
  union Smem {
    struct {
      uint16_t sw[kQkvTile][kQkvK + 8];
      uint16_t sx[NT * 8][kQkvK + 8];
    } tile;
    float partial[kQkvSplit][NT * 8][kQkvTile];
  };
  __shared__ Smem smem;
  auto& sw = smem.tile.sw;
  auto& sx = smem.tile.sx;
  float c[NT][4] = {};
  constexpr int WP = 2;  // 16-byte low-byte weight loads a thread a step (8 threads/row x 2 x 16B = 256B)
  constexpr int XP = (NT * 8 * kQkvK + kQkvThreads * 8 - 1) / (kQkvThreads * 8);
  uint4 wr[WP], xr[XP];
  uint2 wm[WP];  // meta words of the NF12 groups in wr
  const int own = tid / (kQkvThreads / kQkvTile), j8 = tid % (kQkvThreads / kQkvTile);
  const int steps = k / kQkvK, s0 = blockIdx.y * steps / gridDim.y, s1 = (blockIdx.y + 1) * steps / gridDim.y;
  for (int step = s0 - 1; step < s1; ++step) {
    const int kb = (step + 1) * kQkvK;
    if (step + 1 < s1) {  // prefetch next step's NF12 bytes and inputs into registers
#pragma unroll
      for (int j = 0; j < WP; ++j) {
        uint4 v = make_uint4(0, 0, 0, 0);
        uint2 u = make_uint2(0, 0);
        if (base + own < end) {
          const uint8_t* chunk = w + (static_cast<int64_t>(base + own) * k + kb) / 2 * 3;  // 384 bytes per 256-value chunk
          const uint8_t* p = chunk + 128 + 128 * j + 16 * j8;
          asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
          asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(chunk + 64 * j + 8 * j8));
        }
        wr[j] = v;
        wm[j] = u;
      }
      if (step < s0) grid_wait();  // inputs come from the previous kernel
#pragma unroll
      for (int j = 0; j < XP; ++j) {
        const int i = tid * 8 + j * kQkvThreads * 8, t = i / kQkvK, kk = i % kQkvK;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < rows) {
          const uint16_t* p = xs + static_cast<int64_t>(t) * k + kb + kk;
          asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        }
        xr[j] = v;
      }
    }
    if (step >= s0) {  // this step's products from shared memory
#pragma unroll
      for (int ki = 0; ki < kQkvK / kQkvSplit; ki += 16) {
        const int kc = part * (kQkvK / kQkvSplit) + ki;
        const unsigned a0 = load_pair(&sw[warp * 16 + r][kc + kp]), a1 = load_pair(&sw[warp * 16 + r + 8][kc + kp]);
        const unsigned a2 = load_pair(&sw[warp * 16 + r][kc + kp + 8]), a3 = load_pair(&sw[warp * 16 + r + 8][kc + kp + 8]);
#pragma unroll
        for (int t = 0; t < NT; ++t) mma_bf16(c[t], a0, a1, a2, a3, load_pair(&sx[t * 8 + r][kc + kp]), load_pair(&sx[t * 8 + r][kc + kp + 8]));
      }
      __syncthreads();
    }
    if (step + 1 < s1) {  // stage next step into shared memory, rebuilding exact BF16 from NF12
#pragma unroll
      for (int j = 0; j < WP; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t meta = h ? wm[j].y : wm[j].x, lo0 = h ? wr[j].z : wr[j].x, lo1 = h ? wr[j].w : wr[j].y;
          uint4 d = nf12_decode(meta, lo0, lo1);
          if (meta == 0u) {  // escaped group in side buffer; rows past the segment are zero
            d = base + own < end ? __ldg(escapes + lo0) : make_uint4(0, 0, 0, 0);
          }
          *reinterpret_cast<uint4*>(&sw[own][8 * (16 * j + 2 * j8 + h)]) = d;
        }
      }
#pragma unroll
      for (int j = 0; j < XP; ++j) {
        const int i = tid * 8 + j * kQkvThreads * 8, t = i / kQkvK, kk = i % kQkvK;
        if (t < NT * 8) *reinterpret_cast<uint4*>(&sx[t][kk]) = xr[j];
      }
      __syncthreads();
    }
  }
  // All threads synchronized after the last `step >= s0` MMA iteration, so `smem.tile` is dead and `smem.partial` is live.
  auto& partial = smem.partial;
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int token = t * 8 + lane % 4 * 2;
#pragma unroll
    for (int z = 0; z < 4; ++z) partial[part][token + z % 2][warp * 16 + r + (z / 2) * 8] = c[t][z];
  }
  __syncthreads();
  const float scale = scales[seg];
  const int slices = gridDim.y;
  if (part == 0) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int token = t * 8 + lane % 4 * 2;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const int row = base + warp * 16 + r + (z / 2) * 8, tt = token + z % 2;
        if (row < end && tt < rows) {
          float v = partial[0][tt][row - base];
#pragma unroll
          for (int p = 1; p < kQkvSplit; ++p) v += partial[p][tt][row - base];
          if (slices == 1) {
            const float scaled = v * scale;
            if constexpr (OUT_FP32) {
              static_cast<float*>(y)[static_cast<int64_t>(tt) * n + row] = scaled;
            } else {
              static_cast<uint16_t*>(y)[static_cast<int64_t>(tt) * n + row] = float_to_bf16(scaled);
            }
          } else {
            ws[(static_cast<int64_t>(blockIdx.y) * rows + tt) * n + row] = v;
          }
        }
      }
    }
  }
  if (slices == 1) return;
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(done + blockIdx.x, 1) == slices - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = tid; i < rows * kQkvTile; i += kQkvThreads) {  // reduce slices in deterministic order
    const int tt = i / kQkvTile, row = base + i % kQkvTile;
    if (row < end) {
      float v = __ldcg(ws + static_cast<int64_t>(tt) * n + row);
      for (int p = 1; p < slices; ++p) v += __ldcg(ws + (static_cast<int64_t>(p) * rows + tt) * n + row);
      const float scaled = v * scale;
      if constexpr (OUT_FP32) {
        static_cast<float*>(y)[static_cast<int64_t>(tt) * n + row] = scaled;
      } else {
        static_cast<uint16_t*>(y)[static_cast<int64_t>(tt) * n + row] = float_to_bf16(scaled);
      }
    }
  }
  if (tid == 0) done[blockIdx.x] = 0;
}

}  // namespace

// x [M, K] or [S, M, K] BF16 and w uint8 [N, 3K / 2] (NF12 copy of a BF16 matrix with `scales` and `escapes`),
// 1 <= M <= 4, K a multiple of 256 (2K <= GEMV_ROW_BYTES) -> [M, N] BF16.
torch::Tensor gemv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes,
                   bool out_fp32 = false, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
  check(x.is_cuda() && (x.dim() == 2 || x.dim() == 3) && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
        "x must be contiguous BF16 [(S,) M, K]");
  const int sets = x.dim() == 3 ? x.size(0) : 1, m = x.size(-2), k = x.size(-1), n = w.size(0);
  check(w.is_cuda() && w.dim() == 2 && w.is_contiguous() && w.scalar_type() == torch::kUInt8 && w.size(1) == k / 2 * 3,
        "w must be contiguous NF12 uint8 [N, 3K / 2]");
  const int segments = 1 + (first < n) + (second < n);
  check(0 < first && first <= second && second <= n && (sets == 1 || sets == segments), "x's sets do not match the segments");
  check(scales.is_cuda() && scales.scalar_type() == torch::kFloat32 && scales.is_contiguous() && scales.numel() == segments,
        "an NF12 matrix needs an FP32 scale a segment");
  check(k % 256 == 0 && escapes.is_cuda() && escapes.scalar_type() == torch::kInt16 && escapes.is_contiguous() && escapes.dim() == 2 &&
        escapes.size(0) >= 1 && escapes.size(1) == 8,
        "an NF12 matrix has whole 256-value chunks and an int16 [E, 8] side buffer");
  const int row_bytes = k * 2;  // as BF16: the same warps a row, so bit-for-bit identical sums
  check(m >= 1 && m <= kGemvRows && row_bytes <= kGemvMaxSplit * kGemvChunks * 512, "unexpected projection shape");
  const auto out_dtype = out_fp32 ? torch::kFloat32 : torch::kBFloat16;
  torch::Tensor out;
  if (out_opt.has_value()) {
    out = *out_opt;
    check(out.is_cuda() && out.device() == x.device() && out.is_contiguous() && out.scalar_type() == out_dtype &&
          out.dim() == 2 && out.size(0) == m && out.size(1) == n, "out tensor shape/dtype mismatch");
  } else {
    out = torch::empty({m, n}, x.options().dtype(out_dtype));
  }
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* sp = scales.data_ptr<float>();
  const auto* ep = reinterpret_cast<const uint4*>(escapes.data_ptr());
  void* op = out.data_ptr();
  const int split = (row_bytes + kGemvChunks * 512 - 1) / (kGemvChunks * 512);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n + kGemvPerBlock - 1) / kGemvPerBlock);
  cfg.blockDim = dim3(split * kGemvPerBlock * 32);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int ni = n, ki = k, fi = first, si = second;
  const int64_t stride = sets > 1 ? static_cast<int64_t>(m) * k : 0;
  auto launch = [&](auto fp32_tag) {
    constexpr bool kF32 = decltype(fp32_tag)::value;
    switch (m) {
      case 1: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gemv_kernel<1, kF32>, xp, wp, sp, op, ni, ki, fi, si, stride, ep)); break;
      case 2: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gemv_kernel<2, kF32>, xp, wp, sp, op, ni, ki, fi, si, stride, ep)); break;
      case 3: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gemv_kernel<3, kF32>, xp, wp, sp, op, ni, ki, fi, si, stride, ep)); break;
      default: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gemv_kernel<4, kF32>, xp, wp, sp, op, ni, ki, fi, si, stride, ep)); break;
    }
  };
  if (out_fp32) launch(std::true_type{});
  else launch(std::false_type{});
  return out;
}

// x [M, K] or [S, M, K] BF16 and w uint8 [N, 3K / 2] (NF12 copy with `scales` and `escapes`),
// 1 <= M <= 48, K a multiple of 256 -> [M, N] BF16 (or FP32), optional split-K via `workspace` and `done`.
torch::Tensor qkv(torch::Tensor x, torch::Tensor w, int64_t first, int64_t second, torch::Tensor scales, torch::Tensor escapes,
                  int64_t splits, torch::Tensor workspace, torch::Tensor done,
                  bool out_fp32 = false, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
  check(x.is_cuda() && (x.dim() == 2 || x.dim() == 3) && x.is_contiguous() && x.scalar_type() == torch::kBFloat16,
        "x must be contiguous BF16 [(S,) M, K]");
  check(w.is_cuda() && w.dim() == 2 && w.is_contiguous() && w.scalar_type() == torch::kUInt8 && w.size(1) % 3 == 0,
        "w must be contiguous NF12 uint8 [N, 3K / 2]");
  const int sets = x.dim() == 3 ? x.size(0) : 1, m = x.size(-2), k = w.size(1) / 3 * 2, n = w.size(0);
  check(x.size(-1) == k, "x does not match w's columns");
  const int segments = 1 + (first < n) + (second < n);
  check(0 < first && first <= second && second <= n && (sets == 1 || sets == segments), "the segments do not match w or x's sets");
  check(scales.is_cuda() && scales.scalar_type() == torch::kFloat32 && scales.is_contiguous() && scales.numel() == segments,
        "an NF12 matrix needs an FP32 scale a segment");
  check(escapes.is_cuda() && escapes.scalar_type() == torch::kInt16 && escapes.is_contiguous() && escapes.dim() == 2 &&
        escapes.size(0) >= 1 && escapes.size(1) == 8,
        "an NF12 matrix has an int16 [E, 8] side buffer");
  check(m >= 1 && m <= kQkvRows && k >= kQkvK && k % kQkvK == 0, "unexpected projection shape");
  const int tiles = (first + kQkvTile - 1) / kQkvTile + (second - first + kQkvTile - 1) / kQkvTile + (n - second + kQkvTile - 1) / kQkvTile;
  check(splits >= 1 && (k / kQkvK) % splits == 0, "splits must divide K's 256-column steps");
  check(splits == 1 || (segments == 1 && sets == 1 && workspace.is_cuda() && workspace.scalar_type() == torch::kFloat32 &&
                        workspace.is_contiguous() && workspace.numel() >= static_cast<int64_t>(splits) * m * n && done.is_cuda() &&
                        done.scalar_type() == torch::kInt32 && done.is_contiguous() && done.numel() >= tiles),
        "a split call takes one matrix, an FP32 workspace of splits M N and an int32 counter a tile");
  const auto out_dtype = out_fp32 ? torch::kFloat32 : torch::kBFloat16;
  torch::Tensor out;
  if (out_opt.has_value()) {
    out = *out_opt;
    check(out.is_cuda() && out.device() == x.device() && out.is_contiguous() && out.scalar_type() == out_dtype &&
          out.dim() == 2 && out.size(0) == m && out.size(1) == n, "out tensor shape/dtype mismatch");
  } else {
    out = torch::empty({m, n}, x.options().dtype(out_dtype));
  }
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const float* sp = scales.data_ptr<float>();
  const auto* ep = reinterpret_cast<const uint4*>(escapes.data_ptr());
  void* op = out.data_ptr();
  const int fi = first, si = second;
  float* wsp = splits > 1 ? workspace.data_ptr<float>() : nullptr;
  int* dp = splits > 1 ? done.data_ptr<int>() : nullptr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles, splits);
  cfg.blockDim = dim3(kQkvThreads);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int64_t stride = sets > 1 ? static_cast<int64_t>(m) * k : 0;
  auto launch = [&](auto fp32_tag) {
    constexpr bool kF32 = decltype(fp32_tag)::value;
    if (m <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<1, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
    else if (m <= 16) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<2, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
    else if (m <= 24) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<3, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
    else if (m <= 32) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<4, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
    else if (m <= 40) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<5, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qkv_kernel<6, kF32>, xp, wp, sp, op, m, k, n, fi, si, stride, ep, wsp, dp));
  };
  if (out_fp32) launch(std::true_type{});
  else launch(std::false_type{});
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &gemv, py::arg("x"), py::arg("w"), py::arg("first"), py::arg("second"),
        py::arg("scales"), py::arg("escapes"), py::arg("out_fp32") = false, py::arg("out") = c10::nullopt);
  m.def("qkv", &qkv, py::arg("x"), py::arg("w"), py::arg("first"), py::arg("second"),
        py::arg("scales"), py::arg("escapes"), py::arg("splits"), py::arg("workspace"), py::arg("done"),
        py::arg("out_fp32") = false, py::arg("out") = c10::nullopt);
  m.attr("GEMV_ROWS") = kGemvRows;
  m.attr("QKV_ROWS") = kQkvRows;
  m.attr("GEMV_ROW_BYTES") = kGemvMaxSplit * kGemvChunks * 512;
}
