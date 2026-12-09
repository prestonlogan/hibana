// Promotion of an accepted sibling leaf into verify row 1 (hibana/kernels/leaf_alts.py, HIBANA_LEAF_ALTS).
//
// A table of entries, one per tensor: base address, the byte stride of its row dim, the contiguous bytes after it
// (`run`), the row kind (0: a verify row, s + l -> 1; 1: that row's KV page, pages[s + l] -> pages[1]) and up to three
// outer dims (count, byte stride), then the byte pitch of a two-half ring's halves (0: none). Block (e, y) copies entry e's slices for outer indices y, y + gridDim.y, ...
// The accepted leaf is read on the device: without one (-1) every block returns at once.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

namespace {

constexpr int FIELDS = 11;

__global__ void promote_kernel(const int64_t* __restrict__ table, const int64_t* __restrict__ leaf, int s,
                               const int32_t* __restrict__ pages, const int32_t* __restrict__ epoch, int leaves1) {
  const int64_t l = *leaf;
  if (l < 0) return;
  const int64_t* r = table + static_cast<int64_t>(blockIdx.x) * FIELDS;
  // a two-half ring (HIBANA_GDN_FUSED_COMMIT): the verify wrote half (epoch + 1) & 1 (kernels/csrc/gdn_verify.cu)
  char* const base = reinterpret_cast<char*>(r[0]) + (epoch != nullptr && r[10] ? ((*epoch + 1) & 1) * r[10] : 0);
  const int64_t rs = r[1], run = r[2];
  const int kind = static_cast<int>(r[3]);
  const int64_t n0 = r[4], s0 = r[5], n1 = r[6], s1 = r[7], n2 = r[8], s2 = r[9];
  int64_t src = s + l, dst = (l < leaves1) ? 1 : 2;
  if (kind == 1) {
    src = pages[src];
    dst = pages[dst];
  }
  const int64_t outer = n0 * n1 * n2;
  const bool v16 = ((run | rs | s0 | s1 | s2 | reinterpret_cast<int64_t>(base)) & 15) == 0;
  const bool v4 = ((run | rs | s0 | s1 | s2 | reinterpret_cast<int64_t>(base)) & 3) == 0;
  for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
    const int64_t i0 = o / (n1 * n2), rem = o % (n1 * n2), i1 = rem / n2, i2 = rem % n2;
    char* const p = base + i0 * s0 + i1 * s1 + i2 * s2;
    const char* sp = p + src * rs;
    char* dp = p + dst * rs;
    if (v16) {
      for (int64_t b = threadIdx.x * 16; b < run; b += blockDim.x * 16)
        *reinterpret_cast<int4*>(dp + b) = *reinterpret_cast<const int4*>(sp + b);
    } else if (v4) {
      for (int64_t b = threadIdx.x * 4; b < run; b += blockDim.x * 4)
        *reinterpret_cast<int32_t*>(dp + b) = *reinterpret_cast<const int32_t*>(sp + b);
    } else {
      for (int64_t b = threadIdx.x; b < run; b += blockDim.x) dp[b] = sp[b];
    }
  }
}

}  // namespace

void leaf_promote(torch::Tensor table, torch::Tensor leaf, int64_t s, torch::Tensor pages,
                  c10::optional<torch::Tensor> epoch, int64_t leaves1) {
  TORCH_CHECK(table.is_cuda() && table.dtype() == torch::kLong && table.dim() == 2 && table.size(1) == FIELDS &&
              table.is_contiguous(), "leaf_promote: int64 [entries, 11] table");
  TORCH_CHECK(leaf.dtype() == torch::kLong && pages.dtype() == torch::kInt, "leaf_promote: int64 leaf, int32 pages");
  const int entries = static_cast<int>(table.size(0));
  if (entries == 0) return;
  dim3 grid(entries, 32);
  promote_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      table.data_ptr<int64_t>(), leaf.data_ptr<int64_t>(), static_cast<int>(s), pages.data_ptr<int32_t>(),
      epoch ? epoch->data_ptr<int32_t>() : nullptr, static_cast<int>(leaves1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("leaf_promote", &leaf_promote, "copy an accepted sibling leaf's rows into verify row 1");
}
