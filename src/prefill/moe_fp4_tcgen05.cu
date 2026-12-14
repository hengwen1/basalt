// src/prefill/moe_fp4_tcgen05.cu - sm_110a 5th-gen Tensor Core (tcgen05.mma kind::mxf4nvf4.block_scale + TMEM)
// path for prefill::fp4.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/kernels/tcgen05.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {

using namespace basalt::kernels::tcgen05;

constexpr int kBT = 128;          // 2 x 64-token tiles per block (M = 128)
constexpr int kBR = 128;          // weight rows per block (N = 128; SwiGLU: 64 gate + 64 up)
constexpr int kKTile = 128;       // values per K stage (2 x 64-value NVFP4 blocks)
constexpr int kST = 3;            // pipeline stages
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBlockTiles = 2;
constexpr int kThreads = 160;     // warps 0..3: stage & epilogue (128t), warp 4: UMMA issuer & TMEM owner

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int sw64(int row, int byte) {
    return row * 64 + (byte ^ (((row >> 1) & 3) << 4));
}

template <bool SWIGLU>
__device__ __forceinline__ int64_t b_row(int rb, int sr, int half) {
    if (!SWIGLU) return (int64_t) rb * kBR + sr;
    return sr < 64 ? (int64_t) rb * 64 + sr : (int64_t) half + rb * 64 + (sr - 64);
}

__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}

__device__ __forceinline__ float swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    if (!(cg > 0.0f) && !(cu > 0.0f)) return swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_cg));
        gc = cg * tg;
    }
    float uc = u;
    if (cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_cu));
        uc = cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}

__device__ __forceinline__ float gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}

template <int TM>
struct alignas(1024) Shared {
    alignas(128) uint8_t sa[kST][TM][kBT * 64];
    alignas(128) uint8_t sb[kST][kBR * 64];
    alignas(128) uint32_t sfa[kST][TM][2][128];
    alignas(128) uint32_t sfb[kST][2][128];
    alignas(16) int32_t tok_s[kBT];
    alignas(8) uint64_t full[kST];
    alignas(8) uint64_t empty[kST];
    alignas(8) uint64_t mma_done;
    uint32_t tmem;
};

static_assert(sizeof(Shared<1>) <= 220 * 1024, "Shared<1> fits Thor opt-in smem");
static_assert(sizeof(Shared<2>) <= 220 * 1024, "Shared<2> fits Thor opt-in smem");

struct GemmArgs {
    const uint8_t* blob[kMaxExperts];
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off, tail_off;
    int w_cols, half, n;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;
    const int32_t* dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    float cg, cu;
    bool gelu;
};

struct BatchGemmArgs {
    const uint8_t* blob[kMaxBatch];
    size_t w_off, tail_off;
    int w_cols, half, n;
    const uint8_t* a4;
    const uint8_t* a4s;
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;
    uint16_t* dst_bf16;
    float* dst;
    int64_t ld_dst;
};

// Shared UMMA + staging body for both Product (GemmArgs) and Batch (BatchGemmArgs).
template <bool GATHER, bool SWIGLU, int TM>
__device__ __forceinline__ void run_tcgen05_kloop(Shared<TM>& sh, int warp, int lane, int nkt, int w_cols, int half,
                                                  int rb, int valid_rows, int ntiles, const uint8_t* a4,
                                                  const uint8_t* a4s, const uint8_t* a_src, size_t tile_stride,
                                                  const uint8_t* w_src, size_t row_bytes) {
    const bool has_half_tail = (w_cols & (kKTile - 1)) != 0;

    if (warp == 4) {
        if (lane == 0) {
            const uint32_t tmem = sh.tmem;
            constexpr uint32_t id = idesc_nvf4(kBR);
            constexpr uint32_t kSfStride = (TM == 2) ? 24u : 16u;
            for (int kt = 0; kt < nkt; ++kt) {
                const int st = kt % kST;
                mbar_wait(&sh.full[st], (kt / kST) & 1u);
                const int n_sub = (kt == nkt - 1 && has_half_tail) ? 1 : 2;
                const uint32_t sf_base = tmem + 128u + (uint32_t) (kt & 1) * kSfStride;
                const uint32_t sfb_base = sf_base + (uint32_t) (TM * 8);
                const uint32_t b_base = smem_addr(sh.sb[st]);
                for (int s = 0; s < n_sub; ++s) {
                    const uint32_t sfb_t = sfb_base + (uint32_t) s * 4u;
                    cp_sf(sfb_t, make_sf_desc(smem_addr(sh.sfb[st][s])));
                    const uint64_t db = make_smem_desc(b_base + (uint32_t) s * 32u, 16u, 512u, kSwizzle64B);
#pragma unroll
                    for (int u = 0; u < TM; ++u) {
                        const uint32_t sfa_t = sf_base + (uint32_t) (u * 8 + s * 4);
                        cp_sf(sfa_t, make_sf_desc(smem_addr(sh.sfa[st][u][s])));
                        const uint64_t da =
                            make_smem_desc(smem_addr(sh.sa[st][u]) + (uint32_t) s * 32u, 16u, 512u, kSwizzle64B);
                        mma_nvf4(tmem, da, db, id, sfa_t, sfb_t, (kt > 0 || s > 0 || u > 0) ? 1u : 0u);
                    }
                }
                commit(&sh.empty[st]);
            }
            commit(&sh.mma_done);
        }
        return;
    }

    const int tid = (int) threadIdx.x;   // 0..127
    const int sf_dst = sf_tile_u32_idx(tid);
    const size_t tok_code_stride = (size_t) (TM * w_cols / 2);
    const size_t tok_scale_stride = (size_t) (TM * w_cols / 16);

    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt % kST;
        if (kt >= kST) mbar_wait(&sh.empty[st], ((kt - kST) / kST) & 1u);
        const bool half_last = (kt == nkt - 1) && has_half_tail;

        // 1. Weights B: unpack 36-byte block_nvfp4 into SWIZZLE_64B codes + sanitized 32x16B scales.
        uint8_t* sb = sh.sb[st];
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 2;
            const int q = idx & 3;
            const int s = q >> 1;
            const int c = q & 1;
            if (s == 1 && half_last) continue;
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                w_src + (size_t) b_row<SWIGLU>(rb, r, half) * row_bytes + (size_t) (kt * 2 + s) * 36);
            *reinterpret_cast<uint4*>(sb + sw64(r, q * 16)) =
                make_uint4(wp[1 + c * 4], wp[2 + c * 4], wp[3 + c * 4], wp[4 + c * 4]);
            if (c == 0) {
                const uint32_t v = wp[0] & 0x7f7f7f7fu;
                sh.sfb[st][s][sf_tile_u32_idx(r)] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
        }

        // 2. Activations A: gather from token planes or copy pre-swizzled 64-token tiles.
#pragma unroll
        for (int u = 0; u < TM; ++u) {
            const int ka = TM * kt + u;
            uint8_t* sa = sh.sa[st][u];
            if constexpr (GATHER) {
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int idx = tid + iter * 128;
                    const int r = idx >> 2;
                    const int q = idx & 3;
                    if (q >= 2 && half_last) continue;
                    *reinterpret_cast<uint4*>(sa + sw64(r, q * 16)) = *reinterpret_cast<const uint4*>(
                        a4 + (size_t) sh.tok_s[r] * tok_code_stride + (size_t) ka * 64 + q * 16);
                }
                const uint8_t* sp = a4s + (size_t) sh.tok_s[tid] * tok_scale_stride + (size_t) ka * 8;
                sh.sfa[st][u][0][sf_dst] = *reinterpret_cast<const uint32_t*>(sp);
                if (!half_last) sh.sfa[st][u][1][sf_dst] = *reinterpret_cast<const uint32_t*>(sp + 4);
            } else {
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int idx = tid + iter * 128;
                    const int r = idx >> 2;
                    const int q = idx & 3;
                    const int t = (r >= kTileTokens && ntiles > 1) ? 1 : 0;
                    const int rr = r & (kTileTokens - 1);
                    const uint8_t* tile_p = a_src + (size_t) t * tile_stride + (size_t) ka * kAStage;
                    // a4 tiles are already stored in sw64(rr, q*16) order; copying directly keeps SWIZZLE_64B.
                    *reinterpret_cast<uint4*>(sa + r * 64 + q * 16) =
                        *reinterpret_cast<const uint4*>(tile_p + rr * 64 + q * 16);
                }
                const int t = (tid >= kTileTokens && ntiles > 1) ? 1 : 0;
                const int rr = tid & (kTileTokens - 1);
                const uint8_t* sp = a_src + (size_t) t * tile_stride + (size_t) ka * kAStage + kACodeBytes + rr * 8;
                sh.sfa[st][u][0][sf_dst] = *reinterpret_cast<const uint32_t*>(sp);
                if (!half_last) sh.sfa[st][u][1][sf_dst] = *reinterpret_cast<const uint32_t*>(sp + 4);
            }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(&sh.full[st]);
    }
}

template <bool GATHER, bool SWIGLU, bool FLAT, bool TWO>
__global__ __launch_bounds__(kThreads, 1) void gemm_tcgen05_kernel(const GemmArgs a) {
    constexpr int TM = TWO ? 2 : 1;
    extern __shared__ __align__(1024) uint8_t raw[];
    auto& sh = *reinterpret_cast<Shared<TM>*>(raw);

    int j = (int) blockIdx.z, tp = (int) blockIdx.y;
    const int rb = (int) blockIdx.x;
    if constexpr (FLAT) {
        const int y = (int) blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int valid_rows = min(kBT, cnt - first);
    const int ntiles = valid_rows > kTileTokens ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) TM * nkt * kAStage;
    const uint8_t* blob = !FLAT ? a.blob[j] : a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = (int64_t) a.bounds[j] + first;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kST; ++s) {
            mbar_init(&sh.full[s], 128);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 4) {
        tmem_alloc<256>(&sh.tmem);
        tmem_relinquish();
    }
    if constexpr (GATHER) {
        if ((int) threadIdx.x < kBT) {
            const int r = (int) threadIdx.x;
            sh.tok_s[r] = a.ids[brow0 + (r < valid_rows ? r : 0)];
        }
    }
    __syncthreads();

    run_tcgen05_kloop<GATHER, SWIGLU, TM>(sh, warp, lane, nkt, a.w_cols, a.half, rb, valid_rows, ntiles, a.a4, a.a4s,
                                          a_src, tile_stride, w_src, row_bytes);

    if (warp < 4) {
        mbar_wait(&sh.mma_done, 0);
        const int tid = (int) threadIdx.x;
        const bool live = tid < valid_rows;
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const float g = live ? (GATHER ? a.gs[sh.tok_s[tid]] : a.gs[(tile0 + (tid >> 6)) * kTileTokens + (tid & 63)]) : 0.0f;
        float4 tail = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (SWIGLU) tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
        const float inv_cg = (SWIGLU && a.cg > 0.0f) ? 1.0f / a.cg : 0.0f;
        const float inv_cu = (SWIGLU && a.cu > 0.0f) ? 1.0f / a.cu : 0.0f;
        const auto gate_fn = [&](float gv, float uv) -> float {
            if constexpr (FLAT)
                return a.gelu ? gelu_gate(gv * g, uv * g, tail)
                              : swiglu_cap(gv * g, uv * g, tail, a.cg, a.cu, inv_cg, inv_cu);
            else
                return swiglu_tail(__fmul_rn(gv, g), __fmul_rn(uv, g), tail);
        };

        if constexpr (SWIGLU) {
            const int64_t out_row = brow0 + tid;
#pragma unroll
            for (int c = 0; c < 64; c += 16) {
                float gv[16], uv[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, gv);
                ld_32x32b_x16(tmem_row + (uint32_t) (64 + c), uv);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const float v0 = gate_fn(gv[k], uv[k]);
                    const float v1 = gate_fn(gv[k + 1], uv[k + 1]);
                    const int col = rb * 64 + c + k;
                    if (FLAT && a.dst_f16) {
                        const __half2 h2 = __floats2half2_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(a.dst_f16 + out_row * a.ld_dst + col) =
                            *reinterpret_cast<const uint32_t*>(&h2);
                    } else {
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                    }
                }
            }
        } else {
            const int64_t out_row = live ? ((FLAT && a.dst_ids) ? (int64_t) a.dst_ids[brow0 + tid] : (brow0 + tid)) : 0;
#pragma unroll
            for (int c = 0; c < kBR; c += 16) {
                float v[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, v);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const int col = rb * kBR + c + k;
                    if (FLAT && a.dst_f16) {
                        const __half2 h2 = __floats2half2_rn(v[k] * g, v[k + 1] * g);
                        *reinterpret_cast<uint32_t*>(a.dst_f16 + out_row * a.ld_dst + col) =
                            *reinterpret_cast<const uint32_t*>(&h2);
                    } else {
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) =
                            make_float2(v[k] * g, v[k + 1] * g);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp == 4) tmem_dealloc<256>(sh.tmem);
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void batch_gemm_tcgen05_kernel(const BatchGemmArgs a) {
    const int b0 = a.blk_off[0], b_end = a.blk_off[a.n];
    const int y = b0 + (int) blockIdx.y;
    if (y >= b_end) return;

    extern __shared__ __align__(1024) uint8_t raw[];
    auto& sh = *reinterpret_cast<Shared<1>*>(raw);

    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo, tp = y - a.blk_off[lo];
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int valid_rows = min(kBT, cnt - first);
    const int ntiles = valid_rows > kTileTokens ? 2 : 1;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const size_t tile_stride = (size_t) nkt * kAStage;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int64_t tile0 = GATHER ? 0 : (int64_t) a.tile_off[j] + kBlockTiles * tp;
    const uint8_t* a_src = GATHER ? nullptr : a.a4 + tile0 * (int64_t) tile_stride;
    const int64_t brow0 = (int64_t) a.bounds[j] + first;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kST; ++s) {
            mbar_init(&sh.full[s], 128);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 4) {
        tmem_alloc<256>(&sh.tmem);
        tmem_relinquish();
    }
    if constexpr (GATHER) {
        if ((int) threadIdx.x < kBT) {
            const int r = (int) threadIdx.x;
            sh.tok_s[r] = a.ids[brow0 + (r < valid_rows ? r : 0)];
        }
    }
    __syncthreads();

    run_tcgen05_kloop<GATHER, SWIGLU, 1>(sh, warp, lane, nkt, a.w_cols, a.half, rb, valid_rows, ntiles, a.a4, a.a4s,
                                         a_src, tile_stride, w_src, row_bytes);

    if (warp < 4) {
        mbar_wait(&sh.mma_done, 0);
        const int tid = (int) threadIdx.x;
        const bool live = tid < valid_rows;
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const float g = live ? (GATHER ? a.gs[sh.tok_s[tid]] : a.gs[(tile0 + (tid >> 6)) * kTileTokens + (tid & 63)]) : 0.0f;
        const int64_t out_row = brow0 + tid;
        if constexpr (SWIGLU) {
            const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
            for (int c = 0; c < 64; c += 16) {
                float gv[16], uv[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, gv);
                ld_32x32b_x16(tmem_row + (uint32_t) (64 + c), uv);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const float v0 = swiglu_tail(__fmul_rn(gv[k], g), __fmul_rn(uv[k], g), tail);
                    const float v1 = swiglu_tail(__fmul_rn(gv[k + 1], g), __fmul_rn(uv[k + 1], g), tail);
                    const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<uint32_t*>(a.dst_bf16 + out_row * a.ld_dst + rb * 64 + c + k) =
                        *reinterpret_cast<const uint32_t*>(&bf2);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < kBR; c += 16) {
                float v[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, v);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const int col = rb * kBR + c + k;
                    if (a.dst_bf16) {
                        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v[k] * g, v[k + 1] * g);
                        *reinterpret_cast<uint32_t*>(a.dst_bf16 + out_row * a.ld_dst + col) =
                            *reinterpret_cast<const uint32_t*>(&bf2);
                    } else {
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) =
                            make_float2(v[k] * g, v[k + 1] * g);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (warp == 4) tmem_dealloc<256>(sh.tmem);
}

template <bool GATHER, bool SWIGLU, bool FLAT, bool TWO>
void launch(const GemmArgs& a, dim3 grid, cudaStream_t s) {
    constexpr int kSmem = (int) sizeof(Shared<TWO ? 2 : 1>);
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(gemm_tcgen05_kernel<GATHER, SWIGLU, FLAT, TWO>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem),
           "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    gemm_tcgen05_kernel<GATHER, SWIGLU, FLAT, TWO><<<grid, kThreads, kSmem, s>>>(a);
    ck(cudaGetLastError(), "gemm");
}

template <bool GATHER, bool SWIGLU>
void launch_batch_impl(const BatchGemmArgs& a, dim3 grid, cudaStream_t s) {
    constexpr int kSmem = (int) sizeof(Shared<1>);
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(batch_gemm_tcgen05_kernel<GATHER, SWIGLU>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem),
           "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    batch_gemm_tcgen05_kernel<GATHER, SWIGLU><<<grid, kThreads, kSmem, s>>>(a);
    ck(cudaGetLastError(), "batch_gemm");
}

}  // namespace

void run(const Product& p, void* stream) {
    if (p.base || p.blobs) {
        if (p.n <= 0 || p.blocks <= 0) return;
        if ((p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: a layer's experts need blk_off and token rows with the gate");
            std::exit(1);
        }
        if (p.w_cols % 64) {
            basalt::log::error("basalt", "prefill fp4: %lld weight columns (whole 64-value blocks)", (long long) p.w_cols);
            std::exit(1);
        }
        GemmArgs a{};
        a.w_off = p.w_off;
        a.w_cols = (int) p.w_cols;
        a.half = (int) (p.w_rows / 2);
        a.a4 = (const uint8_t*) p.a4;
        a.gs = p.gs;
        a.bounds = p.bounds;
        a.tile_off = p.tile_off;
        a.ids = p.ids;
        a.dst = p.dst;
        a.dst_f16 = p.dst_f16;
        a.ld_dst = p.ld_dst;
        a.tail_off = p.tail_off;
        a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) ((p.two ? 2 : 1) * p.w_cols / 2) : nullptr;
        a.base = p.base;
        a.stride = p.stride;
        a.blobs = p.blobs;
        a.blk_off = p.blk_off;
        a.n = p.n;
        a.dst_ids = p.dst_ids;
        a.cg = p.gate_softcap;
        a.cu = p.up_softcap;
        a.gelu = p.gelu;
        const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks, 1);
        if (p.two) {
            if (p.swiglu) launch<true, true, true, true>(a, grid, (cudaStream_t) stream);
            else launch<false, false, true, true>(a, grid, (cudaStream_t) stream);
        } else if (p.swiglu) {
            launch<true, true, true, false>(a, grid, (cudaStream_t) stream);
        } else {
            launch<false, false, true, false>(a, grid, (cudaStream_t) stream);
        }
        return;
    }
    if (p.n <= 0 || p.max_rows <= 0) return;
    if ((p.ids != nullptr) != p.swiglu || p.gelu || p.w_cols % kKTile) {
        basalt::log::error("basalt", "prefill fp4: token rows go with the SwiGLU output only (whole k-tiles, no GELU)");
        std::exit(1);
    }
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    a.w_off = p.w_off;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.a4 = (const uint8_t*) p.a4;
    a.gs = p.gs;
    a.bounds = p.bounds;
    a.tile_off = p.tile_off;
    a.ids = p.ids;
    a.dst = p.dst;
    a.ld_dst = p.ld_dst;
    a.tail_off = p.tail_off;
    a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t) (p.w_cols / 2) : nullptr;
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) ((p.max_rows + kBT - 1) / kBT), (unsigned) p.n);
    if (p.swiglu) launch<true, true, false, false>(a, grid, (cudaStream_t) stream);
    else launch<false, false, false, false>(a, grid, (cudaStream_t) stream);
}

namespace tcgen05_batch {

void launch_gate_up(const Batch& b, int64_t blocks, cudaStream_t s) {
    BatchGemmArgs gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0;
    gu.w_cols = b.n_embd;
    gu.half = b.ff;
    gu.n = b.n;
    gu.a4 = (const uint8_t*) b.a4x;
    gu.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) (b.n_embd / 2);
    gu.gs = b.gsx;
    gu.bounds = b.bounds;
    gu.tile_off = b.tile_off;
    gu.blk_off = b.blk_off;
    gu.ids = b.ids;
    gu.dst_bf16 = b.h_bf16;
    gu.ld_dst = b.ff;
    gu.tail_off = b.tail_off;
    launch_batch_impl<true, true>(gu, dim3((unsigned) (2 * b.ff / kBR), (unsigned) blocks, 1), s);
}

void launch_down(const Batch& b, int64_t blocks, cudaStream_t s) {
    BatchGemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off;
    dn.w_cols = b.ff;
    dn.half = b.n_embd / 2;
    dn.n = b.n;
    dn.a4 = (const uint8_t*) b.a4h;
    dn.gs = b.gsh;
    dn.bounds = b.bounds;
    dn.tile_off = b.tile_off;
    dn.blk_off = b.blk_off;
    dn.dst_bf16 = b.dm16;
    dn.dst = b.dm;
    dn.ld_dst = b.n_embd;
    launch_batch_impl<false, false>(dn, dim3((unsigned) (b.n_embd / kBR), (unsigned) blocks, 1), s);
}

}  // namespace tcgen05_batch

}  // namespace basalt::prefill::fp4
