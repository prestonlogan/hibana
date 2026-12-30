// Prompt-side routed experts for NemoChonk-Nano: MXFP4 weights times MXFP8 activations on SM121 tensor cores.
//
//   grouped_up:   h = clamped_relu2(x[tok] @ W1^T), quantized to MXFP8 on the way out (rows in expert-sorted order)
//   grouped_down: y = h @ W2^T, read straight from the neuron-major W2 that decode uses (no second copy of W2)
//   combine:      weighted sum of each token's top-k rows, in a fixed order, so results repeat bit for bit
//
// The instruction wrappers, the cached TMA descriptors and the idea of reading neuron-major W2 through a transposing
// ldmatrix with bank-conflict-free row order are adapted from spark.cu (https://github.com/andginja/spark.cu,
// src/kernels_prefill_v8.cuh, MIT License, Copyright (c) 2026 André Ginja). The MIT notice is in THIRD_PARTY_NOTICES.md.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace {

constexpr int BM = 128;      // rows per tile
constexpr int BN = 256;      // output columns per block
constexpr int THREADS = 512; // 16 warps: 2 row warps (64 rows each) x 8 column warps (32 columns each)

// ---- TMA descriptors --------------------------------------------------------------------------------------------
CUtensorMap tma_2d(const void* ptr, uint64_t width, uint64_t rows, uint32_t box_w, uint32_t box_h, CUtensorMapSwizzle swizzle) {
  using Key = std::tuple<const void*, uint64_t, uint64_t, uint32_t, uint32_t, int>;
  static std::mutex mu;
  static std::map<Key, CUtensorMap> cache;
  static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult res = cudaDriverEntryPointSymbolNotFound;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &res));
    TORCH_CHECK(res == cudaDriverEntryPointSuccess && fn, "cuTensorMapEncodeTiled is not available");
    encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }
  const Key key{ptr, width, rows, box_w, box_h, static_cast<int>(swizzle)};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const cuuint64_t dim[2] = {width, rows}, stride[1] = {width};
  const cuuint32_t box[2] = {box_w, box_h}, step[2] = {1u, 1u};
  CUtensorMap map{};
  const CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr), dim, stride, box, step,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  if (cache.size() >= 4096) cache.clear();
  cache.emplace(key, map);
  return map;
}

// ---- instructions -----------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sptr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sptr(p)));
}
__device__ __forceinline__ void ldmatrix_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sptr(p)));
}
__device__ __forceinline__ uint32_t widen_e2m1(uint32_t v) {  // 4 packed E2M1 values -> the middle bits of 4 bytes
  v = (v | (v << 8)) & 0x00FF00FFu;
  return ((v | (v << 4)) & 0x0F0F0F0Fu) << 2;
}
__device__ __forceinline__ void cp16(void* d, const void* s, bool on) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(sptr(d)), "l"(s), "r"(on ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp4(void* d, const void* s, bool on) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(sptr(d)), "l"(s), "r"(on ? 4 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait(bool last) {
  if (last) asm volatile("cp.async.wait_group 0;" ::: "memory"); else asm volatile("cp.async.wait_group 1;" ::: "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* m) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sptr(m)) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sptr(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nMOE_PF_WAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra MOE_PF_WAIT_%=;\n}\n"
               :: "r"(sptr(m)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load(void* d, const CUtensorMap* map, uint64_t* m, int32_t c0, int32_t c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sptr(d)), "l"(map), "r"(c0), "r"(c1), "r"(sptr(m)) : "memory");
}
// D[16,8] += A[16,32] (E4M3) * B[8,32] (E2M1 in the middle bits of each byte), one UE8M0 scale per 32 inputs.
template <uint16_t K32, uint16_t TILE>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  const uint16_t k = K32, zero = 0, tile = TILE;
  asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(k), "h"(zero), "r"(sfb), "h"(k), "h"(tile));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { return __byte_perm(a, b, s); }
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t pack_e4m3(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
// Smallest power of two that keeps a block's largest value within E4M3's 448; same rounding as the old Triton path.
__device__ __forceinline__ uint32_t block_scale(float amax, float& inv) {
  const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f)), exp = (bits >> 23) & 0xFFu, man = bits & 0x7FFFFFu;
  if (bits == 0u) { inv = 0.0f; return 0u; }
  const uint32_t e = min(exp + ((man != 0u && (exp != 0u || man > 0x400000u)) ? 1u : 0u), 254u);
  inv = e == 0u ? 0.0f : (e <= 253u ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f);
  return e;
}

// ---- BF16 -> MXFP8 rows -----------------------------------------------------------------------------------------
__global__ void quant_kernel(const __nv_bfloat16* x, uint8_t* q, uint8_t* s, int64_t blocks) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 4) + threadIdx.x / 4;
  if (b >= blocks) return;
  const int c = threadIdx.x & 3;
  const uint4 v = reinterpret_cast<const uint4*>(x)[b * 4 + c];
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float f[8], m = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
    f[2 * i] = __low2float(h); f[2 * i + 1] = __high2float(h);
    m = fmaxf(m, fmaxf(fabsf(f[2 * i]), fabsf(f[2 * i + 1])));
  }
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  float inv;
  const uint32_t e = block_scale(m, inv);
  reinterpret_cast<uint2*>(q)[b * 4 + c] = make_uint2(pack_e4m3(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                                                     pack_e4m3(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
  if (c == 0) s[b] = static_cast<uint8_t>(e);
}

struct Thread {  // where a thread sits inside its tile
  uint32_t warp, lane, wn, wm, gid, t4;
  __device__ __forceinline__ Thread()
      : warp(threadIdx.x >> 5), lane(threadIdx.x & 31), wn(warp & 7), wm(warp >> 3), gid(lane >> 2), t4(lane & 3) {}
  // First row of the i-th 16-row strip (0..3); strips interleave between the two row warps so short tiles stay balanced.
  __device__ __forceinline__ uint32_t strip(uint32_t i) const { return ((i >> 1) << 6) + (wm << 5) + ((i & 1) << 4); }
};

// ---- up: [rows, 768] x W1[e] -> clamped_relu2 -> MXFP8 [rows, 4096] ----------------------------------------------
struct UpShared {
  alignas(128) uint4 x[2][BM][8];    // 128 inputs per row, 16-byte chunks swizzled by row
  alignas(128) uint4 w[2][BN][4];    // 128 packed 4-bit weights per neuron (TMA, 64-byte swizzle)
  uint32_t sfa[2][BM], sfb[2][BN];
  uint32_t row[BM];
  uint64_t bar[2];
};
union UpSmem { UpShared s; uint8_t sfh[BM][8]; };

template <uint16_t K32>
__device__ __forceinline__ void up_step(const Thread& t, const UpShared& s, int st, uint32_t rows, uint32_t sfb, float (&d)[4][4][4]) {
  uint32_t b[2][4];
  // Column tile j of this warp holds neurons j, j+4, ..., j+28, so each thread ends up with 8 neighbouring neurons.
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const uint32_t n = (t.wn << 5) + (t.gid << 2) + j;
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&s.w[st][n][K32 ^ ((n >> 1) & 3)]) + t.t4;
    b[0][j] = widen_e2m1(p[0]);
    b[1][j] = widen_e2m1(p[4]);
  }
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t r0 = t.strip(i);
    if (r0 >= rows) break;
    const uint32_t r = r0 + (t.lane & 15), sfa = t.t4 < 2 ? s.sfa[st][r0 + t.gid + 8 * t.t4] : 0u;
    uint32_t a[4];
    ldmatrix(a, &s.x[st][r][(K32 * 2 + (t.lane >> 4)) ^ (r & 7)]);
    mma<K32, 0>(d[i][0], a, b[0][0], b[1][0], sfa, sfb);
    mma<K32, 1>(d[i][1], a, b[0][1], b[1][1], sfa, sfb);
    mma<K32, 2>(d[i][2], a, b[0][2], b[1][2], sfa, sfb);
    mma<K32, 3>(d[i][3], a, b[0][3], b[1][3], sfa, sfb);
  }
}

__global__ void __launch_bounds__(THREADS, 1) up_kernel(
    const __grid_constant__ CUtensorMap map_w, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ s1, const int32_t* __restrict__ tok, const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_pos, const int32_t* __restrict__ tile_len, uint8_t* __restrict__ hq, uint8_t* __restrict__ hs,
    int K, int N, float clamp) {
  extern __shared__ __align__(1024) uint8_t raw[];
  UpSmem& u = *reinterpret_cast<UpSmem*>(raw);
  UpShared& s = u.s;
  const Thread t;
  const uint32_t tid = threadIdx.x, tile = blockIdx.y, n0 = blockIdx.x * BN, steps = K / 128;
  const int64_t e = tile_e[tile], pos = tile_pos[tile];
  const uint32_t rows = tile_len[tile];
  if (tid == 0) { mbar_init(&s.bar[0]); mbar_init(&s.bar[1]); asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
  if (tid < BM) s.row[tid] = tid < rows ? tok[pos + tid] : 0;
  __syncthreads();
  auto load = [&](int st, uint32_t k128) {
    if (tid == 0) {
      mbar_expect(&s.bar[st], sizeof(s.w[0]));
      tma_load(&s.w[st][0][0], &map_w, &s.bar[st], k128 * 64, static_cast<int32_t>(e * N + n0));
    }
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
      const uint32_t r = (tid >> 3) + i * 64, c = tid & 7;
      cp16(&s.x[st][r][c ^ (r & 7)], xq + static_cast<int64_t>(s.row[r]) * K + k128 * 128 + c * 16, r < rows);
    }
    if (tid < BM) cp4(&s.sfa[st][tid], xs + static_cast<int64_t>(s.row[tid]) * (K / 32) + k128 * 4, tid < rows);
    else if (tid >= BN) cp4(&s.sfb[st][tid - BN], s1 + (e * N + n0 + tid - BN) * (K / 32) + k128 * 4, true);
    cp_commit();
  };
  float d[4][4][4];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
  load(0, 0);
  load(1, 1);
#pragma unroll 1
  for (uint32_t k = 0; k < steps; ++k) {
    const int st = k & 1;
    cp_wait(k + 1 >= steps);
    mbar_wait(&s.bar[st], (k >> 1) & 1);
    __syncthreads();
    const uint32_t sfb = s.sfb[st][(t.wn << 5) + t.lane];
    up_step<0>(t, s, st, rows, sfb, d); up_step<1>(t, s, st, rows, sfb, d);
    up_step<2>(t, s, st, rows, sfb, d); up_step<3>(t, s, st, rows, sfb, d);
    __syncthreads();
    if (k + 2 < steps) load(st, k + 2);
  }
  const float inv_clamp = 1.0f / clamp;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t r = t.strip(i) + t.gid + 8 * h;
      float v[8], m = 0.0f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float y = round_bf16(d[i][c & 3][2 * h + (c >> 2)]);
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(fmaxf(y, 0.0f) * inv_clamp));
        const float z = round_bf16(clamp * th);
        v[c] = round_bf16(z * z);
        m = fmaxf(m, v[c]);
      }
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      if (r >= rows) continue;
      float inv;
      const uint32_t e8 = block_scale(m, inv);
      *reinterpret_cast<uint2*>(hq + (pos + r) * N + n0 + (t.wn << 5) + (t.t4 << 3)) =
          make_uint2(pack_e4m3(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv));
      if (t.t4 == 0) u.sfh[r][t.wn] = static_cast<uint8_t>(e8);
    }
  }
  __syncthreads();
  if (tid < rows) *reinterpret_cast<uint2*>(hs + (pos + tid) * (N / 32) + n0 / 32) = *reinterpret_cast<const uint2*>(u.sfh[tid]);
}

// ---- down: MXFP8 [rows, 4096] x W2[e] (neuron-major) -> BF16 [rows, 768] ------------------------------------------
struct DownShared {
  alignas(128) uint4 h[2][BM][8];    // 128 neurons per row (TMA, 128-byte swizzle)
  alignas(128) uint4 w[2][128][8];   // 128 neurons x 256 packed 4-bit outputs (TMA, 128-byte swizzle)
  uint32_t sfa[2][BM];
  alignas(16) uint8_t sfb[2][4][BN];
  int32_t row[BM];
  uint64_t bar[2];
};

template <uint16_t K32>
__device__ __forceinline__ void down_step(const Thread& t, const DownShared& s, int st, uint32_t rows, uint32_t sfb, float (&d)[4][4][4]) {
  // Matrix m of the transposing load reads 8 neurons spread over a 16-neuron half so all rows sit in different banks;
  // threads 2 and 3 of each group then hold the two pairs in swapped order, which the byte selectors undo.
  const uint32_t m = t.lane >> 3, i8 = t.lane & 7, q = i8 >> 1;
  const uint32_t k = K32 * 32 + (m >> 1) * 16 + q * 4 + (((m & 1) ^ (q >> 1)) << 1) + (i8 & 1);
  uint32_t r[4], b[2][4];
  ldmatrix_trans(r, &s.w[st][k][t.wn ^ (k & 7)]);
  const uint32_t even = t.t4 < 2 ? 0x6420u : 0x2064u, odd = t.t4 < 2 ? 0x7531u : 0x3175u;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t lo = prmt(r[2 * h], r[2 * h + 1], even), hi = prmt(r[2 * h], r[2 * h + 1], odd);
    b[h][0] = (lo << 2) & 0x3C3C3C3Cu; b[h][1] = (lo >> 2) & 0x3C3C3C3Cu;
    b[h][2] = (hi << 2) & 0x3C3C3C3Cu; b[h][3] = (hi >> 2) & 0x3C3C3C3Cu;
  }
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t r0 = t.strip(i);
    if (r0 >= rows) break;
    const uint32_t rr = r0 + (t.lane & 15), sfa = t.t4 < 2 ? s.sfa[st][r0 + t.gid + 8 * t.t4] : 0u;
    uint32_t a[4];
    ldmatrix(a, &s.h[st][rr][(K32 * 2 + (t.lane >> 4)) ^ (rr & 7)]);
    mma<K32, 0>(d[i][0], a, b[0][0], b[1][0], sfa, sfb);
    mma<K32, 1>(d[i][1], a, b[0][1], b[1][1], sfa, sfb);
    mma<K32, 2>(d[i][2], a, b[0][2], b[1][2], sfa, sfb);
    mma<K32, 3>(d[i][3], a, b[0][3], b[1][3], sfa, sfb);
  }
}

__global__ void __launch_bounds__(THREADS, 1) down_kernel(
    const __grid_constant__ CUtensorMap map_w, const __grid_constant__ CUtensorMap map_h, const uint8_t* __restrict__ hs,
    const uint8_t* __restrict__ s2, const int32_t* __restrict__ dst, const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_pos, const int32_t* __restrict__ tile_len, __nv_bfloat16* __restrict__ out, int K, int N) {
  extern __shared__ __align__(1024) uint8_t raw[];
  DownShared& s = *reinterpret_cast<DownShared*>(raw);
  const Thread t;
  const uint32_t tid = threadIdx.x, tile = blockIdx.y, n0 = blockIdx.x * BN, steps = K / 128;
  const int64_t e = tile_e[tile], pos = tile_pos[tile];
  const uint32_t rows = tile_len[tile];
  if (tid == 0) { mbar_init(&s.bar[0]); mbar_init(&s.bar[1]); asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
  if (tid < BM) s.row[tid] = tid < rows ? dst[pos + tid] : 0;
  __syncthreads();
  auto load = [&](int st, uint32_t k128) {
    if (tid == 0) {
      mbar_expect(&s.bar[st], sizeof(s.w[0]) + sizeof(s.h[0]));
      tma_load(&s.w[st][0][0], &map_w, &s.bar[st], n0 / 2, static_cast<int32_t>(e * K + k128 * 128));
      tma_load(&s.h[st][0][0], &map_h, &s.bar[st], k128 * 128, static_cast<int32_t>(pos));
    }
    if (tid < BM) cp4(&s.sfa[st][tid], hs + (pos + (tid < rows ? tid : 0)) * (K / 32) + k128 * 4, tid < rows);
    else if (tid < BM + 64) {
      const uint32_t i = tid - BM, g = i >> 4;
      cp16(&s.sfb[st][g][(i & 15) * 16], s2 + (e * (K / 32) + k128 * 4 + g) * N + n0 + (i & 15) * 16, true);
    }
    cp_commit();
  };
  float d[4][4][4];
#pragma unroll
  for (int i = 0; i < 64; ++i) d[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
  load(0, 0);
  load(1, 1);
#pragma unroll 1
  for (uint32_t k = 0; k < steps; ++k) {
    const int st = k & 1;
    cp_wait(k + 1 >= steps);
    mbar_wait(&s.bar[st], (k >> 1) & 1);
    __syncthreads();
    const uint32_t c = (t.wn << 5) + t.lane;
    const uint32_t sfb = s.sfb[st][0][c] | (s.sfb[st][1][c] << 8) | (s.sfb[st][2][c] << 16) | (static_cast<uint32_t>(s.sfb[st][3][c]) << 24);
    down_step<0>(t, s, st, rows, sfb, d); down_step<1>(t, s, st, rows, sfb, d);
    down_step<2>(t, s, st, rows, sfb, d); down_step<3>(t, s, st, rows, sfb, d);
    __syncthreads();
    if (k + 2 < steps) load(st, k + 2);
  }
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t r = t.strip(i) + t.gid + 8 * h;
      if (r >= rows) continue;
      *reinterpret_cast<uint4*>(out + static_cast<int64_t>(s.row[r]) * N + n0 + (t.wn << 5) + (t.t4 << 3)) =
          make_uint4(pack_bf16(d[i][0][2 * h], d[i][1][2 * h]), pack_bf16(d[i][2][2 * h], d[i][3][2 * h]),
                     pack_bf16(d[i][0][2 * h + 1], d[i][1][2 * h + 1]), pack_bf16(d[i][2][2 * h + 1], d[i][3][2 * h + 1]));
    }
  }
}

// ---- weighted sum over each token's experts, always in top-k order -------------------------------------------------
__global__ void combine_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ w, const int32_t* __restrict__ ids,
                               __nv_bfloat16* __restrict__ out, int topk, int N) {
  const int64_t m = blockIdx.x;
  for (int c = threadIdx.x; c < N / 8; c += blockDim.x) {
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < topk; ++j) {
      if (ids[m * topk + j] < 0) continue;
      const uint4 v = reinterpret_cast<const uint4*>(y + (m * topk + j) * N)[c];
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
      const float g = w[m * topk + j];
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&u[i]);
        a[2 * i] += __low2float(p) * g; a[2 * i + 1] += __high2float(p) * g;
      }
    }
    reinterpret_cast<uint4*>(out + m * N)[c] = make_uint4(pack_bf16(a[0], a[1]), pack_bf16(a[2], a[3]), pack_bf16(a[4], a[5]), pack_bf16(a[6], a[7]));
  }
}

// x [M,K] BF16; ids/weights [M,topk]; tok/dst [P] int32 source token and pair row in expert-sorted order; tile_* [tiles] int32.
// w1 [E,N,K/2], s1 [E,N,K/32]; w2 [E,N,K/2], s2 [E,N/32,K] (both neuron-major). Returns [M,K] BF16.
torch::Tensor grouped_moe(torch::Tensor x, torch::Tensor ids, torch::Tensor weights, torch::Tensor tok, torch::Tensor dst,
                          torch::Tensor tile_e, torch::Tensor tile_pos, torch::Tensor tile_len, torch::Tensor w1, torch::Tensor s1,
                          torch::Tensor w2, torch::Tensor s2, double clamp) {
  const int64_t M = x.size(0), K = x.size(1), topk = ids.size(1), P = tok.size(0), tiles = tile_e.size(0), E = w1.size(0), N = w1.size(1);
  TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && weights.is_contiguous() && w1.is_contiguous() && s1.is_contiguous() &&
              w2.is_contiguous() && s2.is_contiguous(), "grouped_moe needs contiguous inputs");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && ids.scalar_type() == at::kInt && weights.scalar_type() == at::kFloat, "grouped_moe dtypes");
  TORCH_CHECK(K % 256 == 0 && N % 256 == 0 && w1.size(2) == K / 2 && w2.size(1) == N && w2.size(2) == K / 2 && s1.size(2) == K / 32 &&
              s2.size(1) == N / 32 && s2.size(2) == K, "grouped_moe shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto bytes = x.options().dtype(at::kByte);
  auto xq = torch::empty({M, K}, bytes), xs = torch::empty({M, K / 32}, bytes), hq = torch::empty({P, N}, bytes), hs = torch::empty({P, N / 32}, bytes);
  auto y = torch::empty({M * topk, K}, x.options()), out = torch::empty({M, K}, x.options());
  auto bf = [](torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
  static const bool ready = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(UpSmem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(DownShared)));
    return true;
  }();
  (void)ready;
  const int64_t blocks = M * K / 32;
  quant_kernel<<<(blocks + 63) / 64, 256, 0, stream>>>(bf(x), xq.data_ptr<uint8_t>(), xs.data_ptr<uint8_t>(), blocks);
  const auto te = tile_e.data_ptr<int32_t>(), tp = tile_pos.data_ptr<int32_t>(), tl = tile_len.data_ptr<int32_t>();
  const CUtensorMap map_w1 = tma_2d(w1.data_ptr(), K / 2, E * N, 64, BN, CU_TENSOR_MAP_SWIZZLE_64B);
  up_kernel<<<dim3(N / BN, tiles), THREADS, sizeof(UpSmem), stream>>>(map_w1, xq.data_ptr<uint8_t>(), xs.data_ptr<uint8_t>(), s1.data_ptr<uint8_t>(),
      tok.data_ptr<int32_t>(), te, tp, tl, hq.data_ptr<uint8_t>(), hs.data_ptr<uint8_t>(), K, N, static_cast<float>(clamp));
  const CUtensorMap map_w2 = tma_2d(w2.data_ptr(), K / 2, E * N, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap map_h = tma_2d(hq.data_ptr(), N, P, 128, BM, CU_TENSOR_MAP_SWIZZLE_128B);
  down_kernel<<<dim3(K / BN, tiles), THREADS, sizeof(DownShared), stream>>>(map_w2, map_h, hs.data_ptr<uint8_t>(), s2.data_ptr<uint8_t>(),
      dst.data_ptr<int32_t>(), te, tp, tl, bf(y), N, K);
  combine_kernel<<<M, 96, 0, stream>>>(bf(y), weights.data_ptr<float>(), ids.data_ptr<int32_t>(), bf(out), topk, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


torch::Tensor down_and_combine(torch::Tensor hq, torch::Tensor hs, torch::Tensor ids, torch::Tensor weights,
                               torch::Tensor dst, torch::Tensor tile_e, torch::Tensor tile_pos, torch::Tensor tile_len,
                               torch::Tensor w2, torch::Tensor s2) {
  const int64_t M = ids.size(0), topk = ids.size(1), P = hq.size(0), N = hq.size(1), K = w2.size(2) * 2;
  const int64_t tiles = tile_e.size(0), E = w2.size(0);
  TORCH_CHECK(hq.is_contiguous() && hs.is_contiguous() && ids.is_contiguous() && weights.is_contiguous() &&
              w2.is_contiguous() && s2.is_contiguous(), "down_and_combine needs contiguous inputs");
  TORCH_CHECK(K % 256 == 0 && N % 256 == 0 && w2.size(1) == N && s2.size(1) == N / 32 && s2.size(2) == K,
              "down_and_combine shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto y = torch::empty({M * topk, K}, weights.options().dtype(at::kBFloat16));
  auto out = torch::empty({M, K}, weights.options().dtype(at::kBFloat16));
  auto bf = [](torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); };
  static const bool ready = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(DownShared)));
    return true;
  }();
  (void)ready;
  const auto te = tile_e.data_ptr<int32_t>(), tp = tile_pos.data_ptr<int32_t>(), tl = tile_len.data_ptr<int32_t>();
  const CUtensorMap map_w2 = tma_2d(w2.data_ptr(), K / 2, E * N, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap map_h = tma_2d(hq.data_ptr(), N, P, 128, BM, CU_TENSOR_MAP_SWIZZLE_128B);
  down_kernel<<<dim3(K / BN, tiles), THREADS, sizeof(DownShared), stream>>>(map_w2, map_h, hs.data_ptr<uint8_t>(), s2.data_ptr<uint8_t>(),
      dst.data_ptr<int32_t>(), te, tp, tl, bf(y), N, K);
  combine_kernel<<<M, 96, 0, stream>>>(bf(y), weights.data_ptr<float>(), ids.data_ptr<int32_t>(), bf(out), topk, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grouped_moe", &grouped_moe); m.def("down_and_combine", &down_and_combine); }
