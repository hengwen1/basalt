// src/kernels/cuda/fp8_gemm_tcgen05.cu - sm_110a tcgen05.mma kind::f8f6f4 bulk path for fp8_a8_gemm_*.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/tcgen05.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::fp8_tcgen05 {
namespace {

using namespace basalt::kernels::tcgen05;

constexpr int kBT = 128;
constexpr int kBR = 128;
constexpr int kBK = 128;
constexpr int kST = 3;
constexpr int kThreads = 192;   // warps 0..3: epilogue (128t), warp 4: TMA producer, warp 5: UMMA issuer

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "descriptor size");

// Mode 0: plain BF16, Mode 1: plain FP32, Mode 2: shared_down FP32 (routed + beta * prod)
struct GemmParams {
    TmaDesc map_x, map_w;
    const float* x_scales;
    const __nv_bfloat16* w_scales;
    const float* beta;
    const float* routed;
    void* y;
    int rows, k, tokens, tok_tiles;
};

// SwiGLU: gate (rows/2) and up (rows/2) stacked into 2x128 = 256 weight columns per CTA
struct SwigluParams {
    TmaDesc map_x, map_w;
    const float* x_scales;
    const __nv_bfloat16* w_scales;
    __nv_bfloat16* y;
    int half_rows, k, tokens, tok_tiles;
};

struct alignas(1024) GemmShared {
    alignas(128) uint8_t act[kST * kBT * kBK];
    alignas(128) uint8_t wt[kST * kBR * kBK];
    alignas(8) uint64_t full[kST];
    alignas(8) uint64_t empty[kST];
    alignas(8) uint64_t mma_done;
    uint32_t tmem;
};

struct alignas(1024) SwigluShared {
    alignas(128) uint8_t act[kST * kBT * kBK];
    alignas(128) uint8_t wt[kST * 2 * kBR * kBK];   // gate[kBR] + up[kBR]
    alignas(8) uint64_t full[kST];
    alignas(8) uint64_t empty[kST];
    alignas(8) uint64_t mma_done;
    uint32_t tmem;
};

static_assert(sizeof(GemmShared) <= 220 * 1024, "GemmShared fits Thor opt-in smem");
static_assert(sizeof(SwigluShared) <= 220 * 1024, "SwigluShared fits Thor opt-in smem");

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }

template <int Mode>
__global__ void __launch_bounds__(kThreads, 1) fp8_a8_tcgen05_kernel(const __grid_constant__ GemmParams p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    auto& sh = *reinterpret_cast<GemmShared*>(raw);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_tile = blockIdx.x / p.tok_tiles;
    const int tok_tile = blockIdx.x - row_tile * p.tok_tiles;
    const int row0 = row_tile * kBR;
    const int tok0 = tok_tile * kBT;
    const int k_tiles = p.k / kBK;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kST; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 5) {
        tmem_alloc<128>(&sh.tmem);
        tmem_relinquish();
    }
    __syncthreads();

    if (warp == 4) {
        if (lane == 0) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int st = kt % kST;
                if (kt >= kST) mbar_wait(&sh.empty[st], ((kt - kST) / kST) & 1u);
                mbar_expect_tx(&sh.full[st], (kBT + kBR) * kBK);
                tma_load_2d(sh.act + st * kBT * kBK, &p.map_x, kt * kBK, tok0, &sh.full[st]);
                tma_load_2d(sh.wt + st * kBR * kBK, &p.map_w, kt * kBK, row0, &sh.full[st]);
            }
        }
    } else if (warp == 5) {
        if (lane == 0) {
            const uint32_t tmem = sh.tmem;
            constexpr uint32_t id = idesc_f8f6f4(kBT, kBR);
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int st = kt % kST;
                mbar_wait(&sh.full[st], (kt / kST) & 1u);
                const uint32_t a_base = smem_addr(sh.act + st * kBT * kBK);
                const uint32_t b_base = smem_addr(sh.wt + st * kBR * kBK);
#pragma unroll
                for (int ks = 0; ks < kBK / 32; ++ks) {
                    const uint64_t da = make_smem_desc(a_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    const uint64_t db = make_smem_desc(b_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    mma_f8f6f4(tmem, da, db, id, (kt > 0 || ks > 0) ? 1u : 0u);
                }
                commit(&sh.empty[st]);
            }
            commit(&sh.mma_done);
        }
    } else {
        mbar_wait(&sh.mma_done, 0);
        const int tl = warp * 32 + lane;
        const int tk = tok0 + tl;
        const bool live = tk < p.tokens;
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const float xs = live ? __ldg(p.x_scales + tk) : 0.0f;
        const float beta = (Mode == 2 && live) ? __ldg(p.beta + tk) : 1.0f;
        const int64_t base = (int64_t) tk * p.rows + row0;
#pragma unroll
        for (int c = 0; c < kBR; c += 16) {
            float v[16];
            ld_32x32b_x16(tmem_row + (uint32_t) c, v);
            wait_ld();
            if (!live) continue;
            if constexpr (Mode == 0) {
                    auto* dst = reinterpret_cast<__nv_bfloat16*>(p.y) + base + c;
                    uint4 out0{}, out1{};
                    uint32_t* p0 = reinterpret_cast<uint32_t*>(&out0);
                    uint32_t* p1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const float ws0 = __bfloat162float(__ldg(p.w_scales + row0 + c + j));
                        const float ws1 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 1));
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[j] * (xs * ws0), v[j + 1] * (xs * ws1));
                        p0[j >> 1] = *reinterpret_cast<const uint32_t*>(&b0);
                        const float ws2 = __bfloat162float(__ldg(p.w_scales + row0 + c + 8 + j));
                        const float ws3 = __bfloat162float(__ldg(p.w_scales + row0 + c + 8 + j + 1));
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[8 + j] * (xs * ws2), v[8 + j + 1] * (xs * ws3));
                        p1[j >> 1] = *reinterpret_cast<const uint32_t*>(&b1);
                    }
                    *reinterpret_cast<uint4*>(dst) = out0;
                    *reinterpret_cast<uint4*>(dst + 8) = out1;
                } else if constexpr (Mode == 1) {
                    float* dst = reinterpret_cast<float*>(p.y) + base + c;
#pragma unroll
                    for (int j = 0; j < 16; j += 4) {
                        const float w0 = __bfloat162float(__ldg(p.w_scales + row0 + c + j));
                        const float w1 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 1));
                        const float w2 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 2));
                        const float w3 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 3));
                        *reinterpret_cast<float4*>(dst + j) =
                            make_float4(v[j] * (xs * w0), v[j + 1] * (xs * w1), v[j + 2] * (xs * w2), v[j + 3] * (xs * w3));
                    }
                } else {
                    float* dst = reinterpret_cast<float*>(p.y) + base + c;
                    const float* rtd = p.routed ? p.routed + base + c : nullptr;
#pragma unroll
                    for (int j = 0; j < 16; j += 4) {
                        const float4 loc = rtd ? *reinterpret_cast<const float4*>(rtd + j) : make_float4(0.f, 0.f, 0.f, 0.f);
                        const float w0 = __bfloat162float(__ldg(p.w_scales + row0 + c + j));
                        const float w1 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 1));
                        const float w2 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 2));
                        const float w3 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 3));
                        *reinterpret_cast<float4*>(dst + j) = make_float4(
                            fmaf(beta, v[j] * (xs * w0), loc.x), fmaf(beta, v[j + 1] * (xs * w1), loc.y),
                            fmaf(beta, v[j + 2] * (xs * w2), loc.z), fmaf(beta, v[j + 3] * (xs * w3), loc.w));
                    }
                }
        }
    }

    __syncthreads();
    if (warp == 5) tmem_dealloc<128>(sh.tmem);
}

__global__ void __launch_bounds__(kThreads, 1) fp8_a8_swiglu_tcgen05_kernel(const __grid_constant__ SwigluParams p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    auto& sh = *reinterpret_cast<SwigluShared*>(raw);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_tile = blockIdx.x / p.tok_tiles;
    const int tok_tile = blockIdx.x - row_tile * p.tok_tiles;
    const int row0 = row_tile * kBR;
    const int tok0 = tok_tile * kBT;
    const int k_tiles = p.k / kBK;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kST; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 5) {
        tmem_alloc<256>(&sh.tmem);
        tmem_relinquish();
    }
    __syncthreads();

    if (warp == 4) {
        if (lane == 0) {
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int st = kt % kST;
                if (kt >= kST) mbar_wait(&sh.empty[st], ((kt - kST) / kST) & 1u);
                mbar_expect_tx(&sh.full[st], (kBT + 2 * kBR) * kBK);
                tma_load_2d(sh.act + st * kBT * kBK, &p.map_x, kt * kBK, tok0, &sh.full[st]);
                uint8_t* wdst = sh.wt + st * 2 * kBR * kBK;
                tma_load_2d(wdst, &p.map_w, kt * kBK, row0, &sh.full[st]);
                tma_load_2d(wdst + kBR * kBK, &p.map_w, kt * kBK, p.half_rows + row0, &sh.full[st]);
            }
        }
    } else if (warp == 5) {
        if (lane == 0) {
            const uint32_t tmem = sh.tmem;
            constexpr uint32_t id = idesc_f8f6f4(kBT, 2 * kBR);
            for (int kt = 0; kt < k_tiles; ++kt) {
                const int st = kt % kST;
                mbar_wait(&sh.full[st], (kt / kST) & 1u);
                const uint32_t a_base = smem_addr(sh.act + st * kBT * kBK);
                const uint32_t b_base = smem_addr(sh.wt + st * 2 * kBR * kBK);
#pragma unroll
                for (int ks = 0; ks < kBK / 32; ++ks) {
                    const uint64_t da = make_smem_desc(a_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    const uint64_t db = make_smem_desc(b_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    mma_f8f6f4(tmem, da, db, id, (kt > 0 || ks > 0) ? 1u : 0u);
                }
                commit(&sh.empty[st]);
            }
            commit(&sh.mma_done);
        }
    } else {
        mbar_wait(&sh.mma_done, 0);
        const int tl = warp * 32 + lane;
        const int tk = tok0 + tl;
        const bool live = tk < p.tokens;
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const float xs = live ? __ldg(p.x_scales + tk) : 0.0f;
        __nv_bfloat16* dst = live ? p.y + (int64_t) tk * p.half_rows + row0 : nullptr;
#pragma unroll
        for (int c = 0; c < kBR; c += 16) {
            float gv[16], uv[16];
            ld_32x32b_x16(tmem_row + (uint32_t) c, gv);
            ld_32x32b_x16(tmem_row + (uint32_t) (kBR + c), uv);
            wait_ld();
            if (!live) continue;
            uint4 out0{}, out1{};
                uint32_t* p0 = reinterpret_cast<uint32_t*>(&out0);
                uint32_t* p1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const float wg0 = __bfloat162float(__ldg(p.w_scales + row0 + c + j));
                    const float wu0 = __bfloat162float(__ldg(p.w_scales + p.half_rows + row0 + c + j));
                    const float wg1 = __bfloat162float(__ldg(p.w_scales + row0 + c + j + 1));
                    const float wu1 = __bfloat162float(__ldg(p.w_scales + p.half_rows + row0 + c + j + 1));
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                        silu_f32(gv[j] * (xs * wg0)) * (uv[j] * (xs * wu0)),
                        silu_f32(gv[j + 1] * (xs * wg1)) * (uv[j + 1] * (xs * wu1)));
                    p0[j >> 1] = *reinterpret_cast<const uint32_t*>(&b0);

                    const float wg2 = __bfloat162float(__ldg(p.w_scales + row0 + c + 8 + j));
                    const float wu2 = __bfloat162float(__ldg(p.w_scales + p.half_rows + row0 + c + 8 + j));
                    const float wg3 = __bfloat162float(__ldg(p.w_scales + row0 + c + 8 + j + 1));
                    const float wu3 = __bfloat162float(__ldg(p.w_scales + p.half_rows + row0 + c + 8 + j + 1));
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                        silu_f32(gv[8 + j] * (xs * wg2)) * (uv[8 + j] * (xs * wu2)),
                        silu_f32(gv[8 + j + 1] * (xs * wg3)) * (uv[8 + j + 1] * (xs * wu3)));
                    p1[j >> 1] = *reinterpret_cast<const uint32_t*>(&b1);
                }
                *reinterpret_cast<uint4*>(dst + c) = out0;
                *reinterpret_cast<uint4*>(dst + c + 8) = out1;
        }
    }

    __syncthreads();
    if (warp == 5) tmem_dealloc<256>(sh.tmem);
}

void ensure_smem() {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !raised[dev].load(std::memory_order_acquire)) {
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_tcgen05_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GemmShared)));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_tcgen05_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GemmShared)));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_tcgen05_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GemmShared)));
        FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(fp8_a8_swiglu_tcgen05_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SwigluShared)));
        raised[dev].store(true, std::memory_order_release);
    }
}

TmaDesc make_map(const std::uint8_t* ptr, int rows, int k, int box_rows) {
    const fp8_tma::TmaMap m = fp8_tma::fp8_tma_map(ptr, rows, k, box_rows, kBK);
    TmaDesc d{};
    std::memcpy(&d, &m, sizeof d);
    return d;
}

}  // namespace

void launch_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, cudaStream_t s) {
    ensure_smem();
    const int tok_tiles = (g.tokens + kBT - 1) / kBT;
    const int row_tiles = g.rows / kBR;
    GemmParams p{make_map(g.x, g.tokens, g.k, kBT), make_map(g.w, g.rows, g.k, kBR), g.x_scales,
                 reinterpret_cast<const __nv_bfloat16*>(g.w_scales), nullptr, nullptr, y, g.rows, g.k, g.tokens, tok_tiles};
    fp8_a8_tcgen05_kernel<0><<<(unsigned) (row_tiles * tok_tiles), kThreads, sizeof(GemmShared), s>>>(p);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_gemm_f32(const Fp8A8Gemm& g, float* y, cudaStream_t s) {
    ensure_smem();
    const int tok_tiles = (g.tokens + kBT - 1) / kBT;
    const int row_tiles = g.rows / kBR;
    GemmParams p{make_map(g.x, g.tokens, g.k, kBT), make_map(g.w, g.rows, g.k, kBR), g.x_scales,
                 reinterpret_cast<const __nv_bfloat16*>(g.w_scales), nullptr, nullptr, y, g.rows, g.k, g.tokens, tok_tiles};
    fp8_a8_tcgen05_kernel<1><<<(unsigned) (row_tiles * tok_tiles), kThreads, sizeof(GemmShared), s>>>(p);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, cudaStream_t s) {
    ensure_smem();
    const int tok_tiles = (g.tokens + kBT - 1) / kBT;
    const int row_tiles = g.rows / kBR;
    GemmParams p{make_map(g.x, g.tokens, g.k, kBT), make_map(g.w, g.rows, g.k, kBR), g.x_scales,
                 reinterpret_cast<const __nv_bfloat16*>(g.w_scales), beta, routed, y, g.rows, g.k, g.tokens, tok_tiles};
    fp8_a8_tcgen05_kernel<2><<<(unsigned) (row_tiles * tok_tiles), kThreads, sizeof(GemmShared), s>>>(p);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, cudaStream_t s) {
    ensure_smem();
    const int half = g.rows / 2;
    const int tok_tiles = (g.tokens + kBT - 1) / kBT;
    const int row_tiles = half / kBR;
    SwigluParams p{make_map(g.x, g.tokens, g.k, kBT), make_map(g.w, g.rows, g.k, kBR), g.x_scales,
                   reinterpret_cast<const __nv_bfloat16*>(g.w_scales), reinterpret_cast<__nv_bfloat16*>(y), half, g.k,
                   g.tokens, tok_tiles};
    fp8_a8_swiglu_tcgen05_kernel<<<(unsigned) (row_tiles * tok_tiles), kThreads, sizeof(SwigluShared), s>>>(p);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

}  // namespace basalt::kernels::fp8_tcgen05
