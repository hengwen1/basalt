// src/prefill/moe_mxfp8_tcgen05.cu - sm_110a 5th-gen Tensor Core (tcgen05.mma kind::mxf8f6f4.block_scale + TMEM)
// path for prefill::mxfp8.
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/kernels/tcgen05.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::mxfp8 {
namespace {

using namespace basalt::kernels::tcgen05;

constexpr int kBT = 128;
constexpr int kBR = 128;
constexpr int kBK = 128;
constexpr int kST = 3;
constexpr int kBlockBytes = 132;   // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kThreads = 160;      // warps 0..3: stage & epilogue (128t), warp 4: UMMA issuer & TMEM owner

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
};

struct alignas(1024) Shared {
    alignas(128) uint8_t sa[kST][kBT * kBK];
    alignas(128) uint8_t sb[kST][kBR * kBK];
    alignas(128) uint32_t sfa[kST][128];
    alignas(128) uint32_t sfb[kST][128];
    alignas(16) int32_t tok_s[kBT];
    alignas(8) uint64_t full[kST];
    alignas(8) uint64_t empty[kST];
    alignas(8) uint64_t mma_done;
    uint32_t tmem;
};
constexpr int kSmemBytes = (int) sizeof(Shared);
static_assert(kSmemBytes <= 220 * 1024, "fits Thor 227 KiB opt-in shared memory");

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ int sw128(int row, int byte) { return row * kBK + (byte ^ ((row & 7) << 4)); }

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_tcgen05_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t raw[];
    auto& sh = *reinterpret_cast<Shared*>(raw);

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;

    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kBlockBytes;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const int valid_rows = min(kBT, cnt - first);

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

    if (warp == 4) {
        if (lane == 0) {
            const uint32_t tmem = sh.tmem;
            for (int kt = 0; kt < nkt; ++kt) {
                const int st = kt % kST;
                mbar_wait(&sh.full[st], (kt / kST) & 1u);
                const uint32_t sf_slot = (uint32_t) (kt & 1);
                const uint32_t sfa_t = tmem + 128u + sf_slot * 16u;
                const uint32_t sfb_t = sfa_t + 4u;
                cp_sf(sfa_t, make_sf_desc(smem_addr(sh.sfa[st])));
                cp_sf(sfb_t, make_sf_desc(smem_addr(sh.sfb[st])));
                const uint32_t a_base = smem_addr(sh.sa[st]);
                const uint32_t b_base = smem_addr(sh.sb[st]);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint64_t da = make_smem_desc(a_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    const uint64_t db = make_smem_desc(b_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    mma_mxf8(tmem, da, db, idesc_mxf8(kBR, (uint32_t) ks, (uint32_t) ks), sfa_t, sfb_t,
                             (kt > 0 || ks > 0) ? 1u : 0u);
                }
                commit(&sh.empty[st]);
            }
            commit(&sh.mma_done);
        }
    } else {
        const int tid = (int) threadIdx.x;   // 0..127
        const int sf_dst = sf_tile_u32_idx(tid);
        const int a_src_row = GATHER ? sh.tok_s[tid] : (brow0 + (tid < valid_rows ? tid : 0));
        const uint8_t* w_row_sf = w_src + (size_t) b_row<SWIGLU>(rb, tid, a.half) * row_bytes;

        for (int kt = 0; kt < nkt; ++kt) {
            const int st = kt % kST;
            if (kt >= kST) mbar_wait(&sh.empty[st], ((kt - kST) / kST) & 1u);

            uint8_t* sa = sh.sa[st];
            uint8_t* sb = sh.sb[st];

#pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int idx = tid + iter * 128;
                const int r = idx >> 3;
                const int q = idx & 7;
                const int dst_off = sw128(r, q << 4);
                const int src_row = GATHER ? sh.tok_s[r] : (brow0 + (r < valid_rows ? r : 0));
                *reinterpret_cast<uint4*>(sa + dst_off) =
                    *reinterpret_cast<const uint4*>(a.a_codes + (size_t) src_row * (size_t) a.w_cols + (size_t) kt * kBK + (q << 4));
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(
                    w_src + (size_t) b_row<SWIGLU>(rb, r, a.half) * row_bytes + (size_t) kt * kBlockBytes + 4 + (q << 4));
                *reinterpret_cast<uint4*>(sb + dst_off) = make_uint4(wp[0], wp[1], wp[2], wp[3]);
            }

            sh.sfa[st][sf_dst] = *reinterpret_cast<const uint32_t*>(
                a.a_scales + (size_t) a_src_row * (size_t) (a.w_cols >> 5) + (size_t) kt * 4);
            const uint32_t wb = *reinterpret_cast<const uint32_t*>(w_row_sf + (size_t) kt * kBlockBytes);
            sh.sfb[st][sf_dst] = wb & ~__vcmpeq4(wb, 0xffffffffu);

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbar_arrive(&sh.full[st]);
        }

        mbar_wait(&sh.mma_done, 0);

        const bool live = tid < valid_rows;
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const int64_t out_row = live ? (a.dst_ids ? (int64_t) a.dst_ids[brow0 + tid] : (int64_t) (brow0 + tid)) : 0;
        if constexpr (SWIGLU) {
            const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
            const float cg = a.gate_softcap, cu = a.up_softcap;
            const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
            for (int c = 0; c < 64; c += 16) {
                float gv[16], uv[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, gv);
                ld_32x32b_x16(tmem_row + (uint32_t) (64 + c), uv);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const int col = rb * 64 + c + k;
                    const float g0 = gv[k], g1 = gv[k + 1];
                    const float u0 = uv[k], u1 = uv[k + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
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
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) =
                            __floats2half2_rn(v[k], v[k + 1]);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v[k], v[k + 1]);
                }
            }
        }
    }

    __syncthreads();
    if (warp == 4) tmem_dealloc<256>(sh.tmem);
}

}  // namespace

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_tcgen05_kernel<true, true>);
        opt(gemm_tcgen05_kernel<false, true>);
        opt(gemm_tcgen05_kernel<true, false>);
        opt(gemm_tcgen05_kernel<false, false>);
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.ids && p.swiglu)       gemm_tcgen05_kernel<true, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_tcgen05_kernel<false, true><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_tcgen05_kernel<true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_tcgen05_kernel<false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
