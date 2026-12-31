// Fused relaxed-acceptance match kernel for speculative decoding (`hibana/engine/accept.py`).
//
// Evaluates `match[r, j] = (y[r, j] == z[r, j]) || (rank(logits[r, j], y[r, j]) < relax[0, r] &&
// (logits[r, j, z[r, j]] - logits[r, j, y[r, j]]) <= relax[1, r])` bit-identically to PyTorch
// (requires `z[r, j] == argmax(logits[r, j])` so `logits[r, j, z[r, j]] == max(logits[r, j])`),
// short-circuiting exact matches, exact-mode rows (relax[0, r] <= 0), and margin failures without
// scanning the vocabulary or materializing a `[b, k, V]` boolean tensor.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__device__ __forceinline__ float ld_f32(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(__ldg(p));
  else return __ldg(p);
}

template <typename T>
__global__ void __launch_bounds__(256) relaxed_accept_match_kernel(
    const int64_t* __restrict__ y,
    const int64_t* __restrict__ z,
    const T* __restrict__ logits,
    const float* __restrict__ relax,
    bool* __restrict__ match_out,
    int b, int k, int V,
    int64_t y_s0, int64_t y_s1,
    int64_t z_s0, int64_t z_s1,
    int64_t l_s0, int64_t l_s1,
    int64_t r_s0, int64_t r_s1) {
  const int row_idx = static_cast<int>(blockIdx.x);
  const int r = row_idx / k;
  const int j = row_idx - r * k;
  const int tid = static_cast<int>(threadIdx.x);

  const int64_t yi = y[static_cast<int64_t>(r) * y_s0 + static_cast<int64_t>(j) * y_s1];
  const int64_t zi = z[static_cast<int64_t>(r) * z_s0 + static_cast<int64_t>(j) * z_s1];
  if (yi == zi) {
    if (tid == 0) match_out[row_idx] = true;
    return;
  }

  const float rk = relax[static_cast<int64_t>(r) * r_s1];
  if (!(rk > 0.0f) || yi < 0 || yi >= V || zi < 0 || zi >= V) {
    if (tid == 0) match_out[row_idx] = false;
    return;
  }

  const T* row_ptr = logits + static_cast<int64_t>(r) * l_s0 + static_cast<int64_t>(j) * l_s1;
  const float ly = ld_f32(row_ptr + yi);
  const float lmax = ld_f32(row_ptr + zi);
  const float rm = relax[r_s0 + static_cast<int64_t>(r) * r_s1];
  if (!((lmax - ly) <= rm)) {
    if (tid == 0) match_out[row_idx] = false;
    return;
  }
  if (lmax > ly && rk <= 1.0f) {
    if (tid == 0) match_out[row_idx] = false;
    return;
  }

  int cnt = 0;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (aligned16) {
      const int v8 = V >> 3;
      const uint4* ptr4 = reinterpret_cast<const uint4*>(row_ptr);
      for (int i = tid; i < v8; i += 256) {
        const uint4 raw = __ldcs(ptr4 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 f = __bfloat1622float2(b2[u]);
          cnt += (f.x > ly) ? 1 : 0;
          cnt += (f.y > ly) ? 1 : 0;
        }
      }
      for (int c = (v8 << 3) + tid; c < V; c += 256) {
        cnt += (__bfloat162float(row_ptr[c]) > ly) ? 1 : 0;
      }
    } else {
      for (int c = tid; c < V; c += 256) {
        cnt += (__bfloat162float(row_ptr[c]) > ly) ? 1 : 0;
      }
    }
  } else {
    if (aligned16) {
      const int v4 = V >> 2;
      const float4* ptr4 = reinterpret_cast<const float4*>(row_ptr);
      for (int i = tid; i < v4; i += 256) {
        const float4 f = __ldcs(ptr4 + i);
        cnt += (f.x > ly) ? 1 : 0;
        cnt += (f.y > ly) ? 1 : 0;
        cnt += (f.z > ly) ? 1 : 0;
        cnt += (f.w > ly) ? 1 : 0;
      }
      for (int c = (v4 << 2) + tid; c < V; c += 256) {
        cnt += (row_ptr[c] > ly) ? 1 : 0;
      }
    } else {
      for (int c = tid; c < V; c += 256) {
        cnt += (row_ptr[c] > ly) ? 1 : 0;
      }
    }
  }

  __shared__ int smem[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
  if (lane == 0) smem[warp] = cnt;
  __syncthreads();
  if (warp == 0) {
    int total = (lane < 8) ? smem[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
    if (lane == 0) match_out[row_idx] = (static_cast<float>(total) < rk);
  }
}

}  // namespace

torch::Tensor relaxed_accept_match(
    torch::Tensor y,
    torch::Tensor z,
    torch::Tensor logits,
    torch::Tensor relax) {
  const c10::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(y.is_cuda() && z.is_cuda() && logits.is_cuda() && relax.is_cuda(),
              "relaxed_accept_match: all inputs must be CUDA tensors");
  TORCH_CHECK(y.dim() == 2 && z.dim() == 2 && logits.dim() == 3 && relax.dim() == 2,
              "relaxed_accept_match: expected y[b,k], z[b,s], logits[b,k,V], relax[2,b]");
  const int b = static_cast<int>(y.size(0));
  const int k = static_cast<int>(y.size(1));
  const int V = static_cast<int>(logits.size(2));
  TORCH_CHECK(z.size(0) == b && z.size(1) >= k && logits.size(0) == b && logits.size(1) == k &&
              relax.size(0) >= 2 && relax.size(1) == b && logits.stride(2) == 1,
              "relaxed_accept_match: incompatible shapes or non-contiguous vocab stride");
  TORCH_CHECK(y.dtype() == torch::kInt64 && z.dtype() == torch::kInt64 && relax.dtype() == torch::kFloat32,
              "relaxed_accept_match: expected int64 y/z and float32 relax");
  TORCH_CHECK(logits.dtype() == torch::kBFloat16 || logits.dtype() == torch::kFloat32,
              "relaxed_accept_match: logits must be bfloat16 or float32");

  auto out = torch::empty({b, k}, y.options().dtype(torch::kBool));
  if (b == 0 || k == 0) return out;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned grid = static_cast<unsigned>(b * k);
  if (logits.dtype() == torch::kBFloat16) {
    relaxed_accept_match_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        y.data_ptr<int64_t>(), z.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        relax.data_ptr<float>(), out.data_ptr<bool>(),
        b, k, V,
        y.stride(0), y.stride(1), z.stride(0), z.stride(1),
        logits.stride(0), logits.stride(1), relax.stride(0), relax.stride(1));
  } else {
    relaxed_accept_match_kernel<float><<<grid, 256, 0, stream>>>(
        y.data_ptr<int64_t>(), z.data_ptr<int64_t>(),
        logits.data_ptr<float>(),
        relax.data_ptr<float>(), out.data_ptr<bool>(),
        b, k, V,
        y.stride(0), y.stride(1), z.stride(0), z.stride(1),
        logits.stride(0), logits.stride(1), relax.stride(0), relax.stride(1));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("relaxed_accept_match", &relaxed_accept_match,
        "Fused bit-exact relaxed-acceptance match kernel");
}
