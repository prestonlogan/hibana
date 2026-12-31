// Single-pass SM121 PTX sparse MLA prefill for GLM-5.4 TP4 (H=16, D_k=576, D_v=512).
// Adapted from Hibana's DSV4.1 SM121 prefill kernel (dsv41_prefill.cu):
// - 1 block per query token, 2 warps (64 threads) covering all 16 TP4 heads (8 heads/warp).
// - Computes K Q^T (D_k=576 = 18x32) and V^T P^T (D_v=512 = 32x16) using mma.sync.aligned.m16n8k16,
//   cp.async.cg.shared.global multi-stage pipelining, ldmatrix, and movmatrix.
// - Single-pass online softmax: each selected KV row enters shared memory ONCE, completely
//   eliminating the 2-pass L2 overflow cliff at 24K-32K+ context on GB10 (24 MiB L2).
// - Supports both 1-bank (2048 sparse prefix keys) and 2-bank (+128 cycle-1 current ring keys)
//   in one joint softmax with exact causal + invalid-index masking.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>

namespace {

using bf = __nv_bfloat16;
using u32 = uint32_t;

constexpr int DK = 576;
constexpr int DV = 512;
constexpr int STRIDE = DK + 8;  // 584 BF16 = 1168 B (16-byte aligned, bank-conflict-free)
constexpr int STAGE_ELEMS = 16 * STRIDE;
constexpr int NUM_STAGES = 2;   // 2 * 18.25 KiB = 36.5 KiB/block -> 2 blocks/SM on GB10 (99 KiB SMEM)
constexpr int SMEM_BYTES = NUM_STAGES * STAGE_ELEMS * sizeof(bf);
constexpr unsigned ALL = 0xffffffffu;
constexpr float SCALE = 0.0625f;  // (192 + 64)^(-0.5)

__device__ __forceinline__ void mma(float d[4], const u32 a[4], u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(bf* dst, const bf* src, bool valid) {
  const u32 p = static_cast<u32>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(p), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int n>
__device__ __forceinline__ void wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n) : "memory");
  __syncthreads();
}

template <bool transpose = false>
__device__ __forceinline__ void load4(u32 r[4], const bf* src) {
  const u32 p = static_cast<u32>(__cvta_generic_to_shared(src));
  if constexpr (transpose)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(p)
                 : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(p)
                 : "memory");
}

__device__ __forceinline__ u32 transpose8(float lo, float hi) {
  __nv_bfloat162 x = __floats2bfloat162_rn(lo, hi);
  u32 r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(*reinterpret_cast<u32*>(&x)));
  return r;
}

__device__ __forceinline__ float fast_exp(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(__fmul_rn(x, 1.4426950408889634f)));
  return y;
}

__device__ __forceinline__ float divide(float x, float y) {
  float z;
  asm("div.full.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(y));
  return z;
}

__device__ __forceinline__ int pos(int row, int col) { return row * STRIDE + col; }

__device__ __forceinline__ float max8(float v) {
  v = fmaxf(v, __shfl_xor_sync(ALL, v, 4));
  v = fmaxf(v, __shfl_xor_sync(ALL, v, 8));
  return fmaxf(v, __shfl_xor_sync(ALL, v, 16));
}

__device__ __forceinline__ float sum8(float v) {
  v += __shfl_xor_sync(ALL, v, 4);
  v += __shfl_xor_sync(ALL, v, 16);
  return v + __shfl_xor_sync(ALL, v, 8);
}

// Fetch 16 sparse prefix KV rows [16, 576] using 64 threads (8 rows x 8 threads = 128B coalesced cache lines).
// Supports both int16_t (compact <= 32768 positions) and int32_t indices natively.
template <typename IdxT>
__device__ __forceinline__ void fetch_prefix(bf* stage, const bf* prefix, const IdxT* idx, int qpos) {
  const int t = threadIdx.x;
  const int r_base = t >> 3;  // 0..7
  const int c_base = t & 7;   // 0..7 (8 consecutive 16B vectors = 128B cache line)
#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const int r = ri * 8 + r_base;
    const int id = static_cast<int>(idx[r]);
    const bool ok = (id >= 0 && id <= qpos);
    const bf* row_ptr = prefix + int64_t(ok ? id : 0) * DK;
#pragma unroll
    for (int ci = 0; ci < 9; ++ci) {
      const int c = (ci * 8 + c_base) * 8;  // 0..568 step 8
      cp16(stage + pos(r, c), row_ptr + c, ok);
    }
  }
  commit();
}

// Fetch 16 cycle-1 current ring window rows [16, 576].
__device__ __forceinline__ void fetch_current(bf* stage, const bf* current, int ring, int base_key, int qpos) {
  const int t = threadIdx.x;
  const int r_base = t >> 3;
  const int c_base = t & 7;
#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const int r = ri * 8 + r_base;
    const int key = base_key + r;
    const bool ok = (key >= 0 && key <= qpos);
    int slot = ok ? key : 0;
    if (ring > 0) slot %= ring;
    const bf* row_ptr = current + int64_t(slot) * DK;
#pragma unroll
    for (int ci = 0; ci < 9; ++ci) {
      const int c = (ci * 8 + c_base) * 8;
      cp16(stage + pos(r, c), row_ptr + c, ok);
    }
  }
  commit();
}

__device__ __forceinline__ void qk_product(float score[4], const u32 q[18][4], const bf* tile) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int k = 0; k < 18; ++k) {
    u32 a[4], b[4];
    load4(a, tile + pos(lane & 15, 32 * k + (lane >> 4) * 8));
    load4(b, tile + pos(lane & 15, 32 * k + (lane >> 4) * 8 + 16));
    mma(score, a, q[k][0], q[k][1]);
    mma(score, b, q[k][2], q[k][3]);
  }
}

__device__ __forceinline__ void online_update(float acc[32][4], float m[2], float l[2], float score[4],
                                              bool live0, bool live1, const bf* tile) {
  const int lane = threadIdx.x & 31;
  float alpha[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float s0 = live0 ? __fmul_rn(score[h], SCALE) : -CUDART_INF_F;
    float s1 = live1 ? __fmul_rn(score[2 + h], SCALE) : -CUDART_INF_F;
    float mx = fmaxf(m[h], fmaxf(s0, s1));
    mx = max8(mx);
    if (mx == -CUDART_INF_F) {
      alpha[h] = 1.f;
      score[h] = 0.f;
      score[2 + h] = 0.f;
    } else {
      alpha[h] = (m[h] == -CUDART_INF_F) ? 0.f : fast_exp(m[h] - mx);
      m[h] = mx;
      float p0 = live0 ? fast_exp(s0 - mx) : 0.f;
      float p1 = live1 ? fast_exp(s1 - mx) : 0.f;
      score[h] = p0;
      score[2 + h] = p1;
      l[h] = fmaf(l[h], alpha[h], sum8(p0) + sum8(p1));
    }
  }
  const u32 p0 = transpose8(score[0], score[1]);
  const u32 p1 = transpose8(score[2], score[3]);
  const int srcrow = (lane & 7) + (lane >> 4) * 8;
  const int srccol = ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    u32 va[4];
    load4<true>(va, tile + pos(srcrow, 16 * i + srccol));
#pragma unroll
    for (int n = 0; n < 4; ++n) acc[i][n] *= alpha[n & 1];
    mma(acc[i], va, p0, p1);
  }
}

template <bool Dual, typename IdxT>
__global__ void __launch_bounds__(64, 2) mla_prefill_kernel(
    const bf* __restrict__ q, const bf* __restrict__ prefix, const bf* __restrict__ current,
    const IdxT* __restrict__ indices, bf* __restrict__ out, int start, int ring, int n_prefix_tiles) {
  extern __shared__ __align__(16) unsigned char mem[];
  bf* stage0 = reinterpret_cast<bf*>(mem);
  bf* stage1 = stage0 + STAGE_ELEMS;

  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;  // 0 or 1
  const int g = lane >> 2;  // 0..7
  const int j = lane & 3;   // 0..3
  const int row = blockIdx.x;
  const int qpos = start + row;

  const bf* q_row = q + int64_t(row) * 16 * DK;
  const IdxT* idx_row = indices + int64_t(row) * (n_prefix_tiles * 16);

  // Stage 0 temporarily loads Q [16, 576] while Stage 1 prefetches the first 16 sparse keys!
  {
    const int r_base = t >> 3;
    const int c_base = t & 7;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int r = ri * 8 + r_base;
#pragma unroll
      for (int ci = 0; ci < 9; ++ci) {
        const int c = (ci * 8 + c_base) * 8;
        cp16(stage0 + pos(r, c), q_row + r * DK + c, true);
      }
    }
    commit();
  }
  fetch_prefix<IdxT>(stage1, prefix, idx_row, qpos);
  wait_group<1>();  // Q is ready in stage0; first KV tile is in flight into stage1.

  u32 qb[18][4];
#pragma unroll
  for (int k = 0; k < 18; ++k) {
    load4(qb[k], stage0 + pos(8 * warp + (lane & 7), 32 * k + (lane >> 3) * 8));
  }
  __syncthreads();  // Done reading Q from stage0; safe to reuse stage0 as ping-pong KV stage.

  float acc[32][4] = {};
  float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
  float l[2] = {0.f, 0.f};

  bf* cur_stage = stage1;
  bf* nxt_stage = stage0;

  // --- Bank 1: 2048 sparse prefix keys (128 tiles of 16) ---
  for (int z = 0; z < n_prefix_tiles; ++z) {
    const IdxT* ids = idx_row + z * 16;
    const int id0 = static_cast<int>(ids[g]);
    const int id1 = static_cast<int>(ids[g + 8]);
    const bool live0 = (id0 >= 0 && id0 <= qpos);
    const bool live1 = (id1 >= 0 && id1 <= qpos);

    wait_group<0>();
    // Prefetch next tile (either next prefix tile, or first cycle-1 current tile!)
    if (z + 1 < n_prefix_tiles) {
      fetch_prefix<IdxT>(nxt_stage, prefix, ids + 16, qpos);
    } else if constexpr (Dual) {
      fetch_current(nxt_stage, current, ring, qpos - 127, qpos);
    }

    float score[4] = {};
    qk_product(score, qb, cur_stage);
    online_update(acc, m, l, score, live0, live1, cur_stage);

    bf* tmp = cur_stage;
    cur_stage = nxt_stage;
    nxt_stage = tmp;
  }

  // --- Bank 2 (optional): 128 cycle-1 current ring keys (8 tiles of 16) ---
  if constexpr (Dual) {
    for (int z = 0; z < 8; ++z) {
      const int base_key = qpos - 127 + z * 16;
      const int k0 = base_key + g;
      const int k1 = base_key + g + 8;
      const bool live0 = (k0 >= 0 && k0 <= qpos);
      const bool live1 = (k1 >= 0 && k1 <= qpos);

      wait_group<0>();
      if (z + 1 < 8) {
        fetch_current(nxt_stage, current, ring, base_key + 16, qpos);
      }

      float score[4] = {};
      qk_product(score, qb, cur_stage);
      online_update(acc, m, l, score, live0, live1, cur_stage);

      bf* tmp = cur_stage;
      cur_stage = nxt_stage;
      nxt_stage = tmp;
    }
  }

  // --- Epilogue: normalize & write [16, 512] BF16 via stage0 ---
  __syncthreads();
  const float inv0 = (l[0] > 0.f) ? divide(1.f, l[0]) : 0.f;
  const float inv1 = (l[1] > 0.f) ? divide(1.f, l[1]) : 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const u32 u = transpose8(acc[i][2 * half] * inv0, acc[i][2 * half + 1] * inv1);
      *reinterpret_cast<u32*>(stage0 + pos(warp * 8 + g, 16 * i + half * 8 + j * 2)) = u;
    }
  }
  __syncthreads();

  bf* out_row = out + int64_t(row) * 16 * DV;
  const int r_base = t >> 3;  // 0..7
  const int c_base = t & 7;   // 0..7
#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const int r = ri * 8 + r_base;
#pragma unroll
    for (int ci = 0; ci < 8; ++ci) {  // 8 * 8 * 8 = 512 cols
      const int c = (ci * 8 + c_base) * 8;
      *reinterpret_cast<uint4*>(out_row + r * DV + c) = *reinterpret_cast<const uint4*>(stage0 + pos(r, c));
    }
  }
}

template <bool Dual, typename IdxT>
auto get_kernel(int device) {
  static int configured_dev = -1;
  if (configured_dev != device) {
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(mla_prefill_kernel<Dual, IdxT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    configured_dev = device;
  }
  return mla_prefill_kernel<Dual, IdxT>;
}

}  // namespace

torch::Tensor mla_prefill_sm121(torch::Tensor q, torch::Tensor prefix, c10::optional<torch::Tensor> current,
                                torch::Tensor indices, int64_t start) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == at::kBFloat16, "BF16 CUDA q");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == DK, "q must be [rows, 16, 576]");
  TORCH_CHECK(prefix.is_cuda() && prefix.is_contiguous() && prefix.scalar_type() == at::kBFloat16 &&
                  prefix.dim() == 2 && prefix.size(1) == DK,
              "prefix must be BF16 [cap, 576]");
  const int64_t rows = q.size(0);
  const int64_t topk = indices.size(1);
  const auto idx_dt = indices.scalar_type();
  TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && (idx_dt == at::kInt || idx_dt == at::kShort) &&
                  indices.dim() == 2 && indices.size(0) == rows && (topk % 16) == 0 && topk > 0,
              "indices must be int16 or int32 [rows, 16*k]");
  TORCH_CHECK(start >= 0 && start + rows <= prefix.size(0),
              "start + rows exceeds prefix capacity");
  if (idx_dt == at::kShort) {
    TORCH_CHECK(start + rows <= 32768, "int16 indices require start + rows <= 32768");
  }
  if (rows == 0) {
    return torch::empty({0, 16, DV}, q.options());
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(prefix.data_ptr())) % 16 == 0,
              "16-byte alignment required");

  const c10::cuda::CUDAGuard guard(q.device());
  auto out = torch::empty({rows, 16, DV}, q.options());
  auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
  const int n_prefix_tiles = static_cast<int>(topk / 16);

  const bf* cur_ptr = nullptr;
  int ring = 0;
  if (current.has_value()) {
    const auto& cur = *current;
    TORCH_CHECK(cur.is_cuda() && cur.is_contiguous() && cur.scalar_type() == at::kBFloat16 &&
                    cur.dim() == 2 && cur.size(1) == DK && (reinterpret_cast<uintptr_t>(cur.data_ptr()) % 16) == 0,
                "current must be aligned BF16 [ring, 576]");
    cur_ptr = reinterpret_cast<const bf*>(cur.data_ptr());
    ring = (cur.size(0) < prefix.size(0)) ? static_cast<int>(cur.size(0)) : 0;
    if (ring > 0) {
      TORCH_CHECK(ring >= rows + 127, "current ring must hold at least rows + 127 slots");
    }
  }

  auto launch = [&](auto tag_dual, auto tag_idx) {
    constexpr bool kDual = decltype(tag_dual)::value;
    using IdxT = typename decltype(tag_idx)::type;
    auto k = get_kernel<kDual, IdxT>(q.get_device());
    k<<<static_cast<int>(rows), 64, SMEM_BYTES, stream>>>(
        reinterpret_cast<const bf*>(q.data_ptr()), reinterpret_cast<const bf*>(prefix.data_ptr()),
        cur_ptr, indices.data_ptr<IdxT>(), reinterpret_cast<bf*>(out.data_ptr()),
        static_cast<int>(start), ring, n_prefix_tiles);
  };

  if (current.has_value()) {
    if (idx_dt == at::kShort) launch(std::true_type{}, std::type_identity<int16_t>{});
    else launch(std::true_type{}, std::type_identity<int32_t>{});
  } else {
    if (idx_dt == at::kShort) launch(std::false_type{}, std::type_identity<int16_t>{});
    else launch(std::false_type{}, std::type_identity<int32_t>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mla_prefill_sm121", &mla_prefill_sm121, py::arg("q"), py::arg("prefix"), py::arg("current") = c10::nullopt,
        py::arg("indices"), py::arg("start"));
}
