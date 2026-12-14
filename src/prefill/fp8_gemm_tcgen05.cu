// src/prefill/fp8_gemm_tcgen05.cu - sm_110a 5th-gen Tensor Core (tcgen05.mma kind::f8f6f4 + TMEM) path for prefill::fp8.
#include "basalt/prefill/fp8_gemm.hpp"

#include "basalt/kernels/tcgen05.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::fp8 {
namespace {

using namespace basalt::kernels::tcgen05;

constexpr int BT = 128, BR = 256, BK = 128, ST = 3;
constexpr int NT = 192;   // warps 0..3: epilogue (128t), warp 4: TMA producer, warp 5: UMMA issuer
constexpr int ACT_BYTES = ST * BT * BK;
constexpr int W_BYTES = ST * BR * BK;
constexpr int SLAB_ROWS = 64, SLABS = BR / SLAB_ROWS, SLAB_BYTES = BT * SLAB_ROWS * 2;
constexpr int OUT_BYTES = SLABS * SLAB_BYTES;
static_assert(OUT_BYTES <= W_BYTES, "BF16 output slabs fit in the weight stages");
constexpr int MAX_SEG = 3;

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "descriptor size");

struct Seg {
    const float* scale;
    void* dst;
    int64_t ld;
    int rows;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    TmaDesc tm_out[MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, k_tiles, epi;
};

struct alignas(1024) Shared {
    alignas(128) uint8_t act[ACT_BYTES];
    alignas(128) uint8_t wt[W_BYTES];
    alignas(8) uint64_t full[ST];
    alignas(8) uint64_t empty[ST];
    alignas(8) uint64_t mma_done;
    alignas(8) uint64_t tile_in;
    alignas(8) uint64_t tile_out;
    alignas(16) float scale_s[BT];
    uint32_t tmem;
};
constexpr int SMEM = (int) sizeof(Shared);
static_assert(SMEM <= 220 * 1024, "fits Thor 227 KiB opt-in shared memory");

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

template <bool BF16>
__global__ void __launch_bounds__(NT, 1) gemm_tcgen05_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    auto& sh = *reinterpret_cast<Shared*>(raw);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const auto tile = [&](int& si, int& row0, int& tok0) {
        const int row_tile = blockIdx.x / p.tok_tiles;
        const int tok_tile = blockIdx.x - row_tile * p.tok_tiles;
        si = 0;
        for (int i = 1; i < p.nseg; ++i)
            if (row_tile >= p.seg[i].tile0) si = i;
        row0 = (row_tile - p.seg[si].tile0) * BR;
        tok0 = tok_tile * BT;
    };

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        mbar_init(&sh.tile_in, 1);
        mbar_init(&sh.tile_out, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 5) {
        tmem_alloc<256>(&sh.tmem);
        tmem_relinquish();
    }
    __syncthreads();

    int si, row0, tok0;
    tile(si, row0, tok0);

    if (warp == 4) {
        // TMA producer warp
        const TmaDesc* tw = &p.tm[1 + si];
        const auto issue = [&](int kt) {
            const int st = kt % ST;
            if (kt >= ST) mbar_wait(&sh.empty[st], ((kt - ST) / ST) & 1u);
            if (lane == 0) {
                mbar_expect_tx(&sh.full[st], (BT + BR) * BK);
                tma_load_2d(sh.act + st * BT * BK, &p.tm[0], kt * BK, tok0, &sh.full[st]);
                tma_load_2d(sh.wt + st * BR * BK, tw, kt * BK, row0, &sh.full[st]);
            }
        };
        const int first = min(ST, p.k_tiles);
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (BF16) {
            const int t = tok0 + lane * 4;
            cp16z(sh.scale_s + lane * 4, p.a_scale + t, min(max(p.ntok - t, 0), 4) * 4);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        for (int kt = first; kt < p.k_tiles; ++kt) issue(kt);
        if constexpr (BF16) {
            mbar_wait(&sh.mma_done, 0);
            const bool add = p.epi == (int) Epilogue::AddBf16;
            if (lane == 0) {
                if (add) {
                    mbar_expect_tx(&sh.tile_in, OUT_BYTES);
#pragma unroll
                    for (int s = 0; s < SLABS; ++s)
                        tma_load_2d(sh.wt + s * SLAB_BYTES, &p.tm_out[si], row0 + s * SLAB_ROWS, tok0, &sh.tile_in);
                } else {
                    mbar_arrive(&sh.tile_in);
                }
            }
            mbar_wait(&sh.tile_out, 0);
            if (lane == 0) {
#pragma unroll
                for (int s = 0; s < SLABS; ++s)
                    if (row0 + s * SLAB_ROWS < p.seg[si].rows)
                        tma_store_2d(&p.tm_out[si], row0 + s * SLAB_ROWS, tok0, sh.wt + s * SLAB_BYTES);
                tma_stores_wait();
            }
        }
    } else if (warp == 5) {
        // UMMA issuer warp (single thread issues tcgen05.mma)
        if (lane == 0) {
            const uint32_t tmem = sh.tmem;
            constexpr uint32_t id = idesc_f8f6f4(BT, BR);
            for (int kt = 0; kt < p.k_tiles; ++kt) {
                const int st = kt % ST;
                mbar_wait(&sh.full[st], (kt / ST) & 1u);
                const uint32_t a_base = smem_addr(sh.act + st * BT * BK);
                const uint32_t b_base = smem_addr(sh.wt + st * BR * BK);
#pragma unroll
                for (int ks = 0; ks < BK / 32; ++ks) {
                    const uint64_t da = make_smem_desc(a_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    const uint64_t db = make_smem_desc(b_base + ks * 32u, 16u, 1024u, kSwizzle128B);
                    mma_f8f6f4(tmem, da, db, id, (kt > 0 || ks > 0) ? 1u : 0u);
                }
                commit(&sh.empty[st]);
            }
            commit(&sh.mma_done);
        }
    } else {
        // Warps 0..3 (128 threads): epilogue warpgroup, each thread owns token row tl = warp * 32 + lane
        mbar_wait(&sh.mma_done, 0);
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const int tl = warp * 32 + lane;
        const int tk = tok0 + tl;
        const Seg sg = p.seg[si];
        const float ws = sg.scale ? *sg.scale : 1.0f;
        const bool add = p.epi == (int) Epilogue::Add || p.epi == (int) Epilogue::AddBf16;

        if constexpr (BF16) {
            mbar_wait(&sh.tile_in, 0);
            const float as = sh.scale_s[tl];
#pragma unroll
            for (int s = 0; s < SLABS; ++s) {
                uint8_t* slab_row = sh.wt + s * SLAB_BYTES + tl * 128;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float v[16];
                    ld_32x32b_x16(tmem_row + (uint32_t) (s * SLAB_ROWS + g * 16), v);
                    wait_ld();
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int mr = g * 2 + h;
                        uint8_t* p16 = slab_row + ((mr ^ (tl & 7)) << 4);
                        uint4 out_u{};
                        uint32_t* out_p = reinterpret_cast<uint32_t*>(&out_u);
                        uint4 res_u{};
                        const uint32_t* res_p = reinterpret_cast<const uint32_t*>(&res_u);
                        if (add) res_u = *reinterpret_cast<const uint4*>(p16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float x0 = __fmul_rn(__fmul_rn(v[h * 8 + j * 2], as), ws);
                            float x1 = __fmul_rn(__fmul_rn(v[h * 8 + j * 2 + 1], as), ws);
                            if (add) {
                                const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res_p[j]));
                                x0 = __fadd_rn(r2.x, x0);
                                x1 = __fadd_rn(r2.y, x1);
                            }
                            const __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
                            out_p[j] = *reinterpret_cast<const uint32_t*>(&b2);
                        }
                        *reinterpret_cast<uint4*>(p16) = out_u;
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.tile_out);
        } else {
            const bool live = tk < p.ntok;
            const float as = live ? __ldg(p.a_scale + tk) : 0.0f;
            float* orow = live ? static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld : nullptr;
#pragma unroll
            for (int c = 0; c < BR; c += 16) {
                const int r0 = row0 + c;
                if (r0 >= sg.rows) break;
                float v[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, v);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    const int r = r0 + j;
                    if (r >= sg.rows) break;
                    float x0 = __fmul_rn(__fmul_rn(v[j], as), ws);
                    float x1 = __fmul_rn(__fmul_rn(v[j + 1], as), ws);
                    if (add) {
                        const float2 r2 = __ldcg(reinterpret_cast<const float2*>(orow + r));
                        x0 = __fadd_rn(r2.x, x0);
                        x1 = __fadd_rn(r2.y, x1);
                    }
                    *reinterpret_cast<float2*>(orow + r) = make_float2(x0, x1);
                }
            }
        }
    }

    __syncthreads();
    if (warp == 5) tmem_dealloc<256>(sh.tmem);
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill fp8: tensor map for a [%lld x %lld] matrix", (long long) rows, (long long) cols);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

void tmap_out(TmaDesc* out, void* dst, int64_t rows, int64_t tokens, int64_t ld) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) rows, (cuuint64_t) tokens}, str[1] = {(cuuint64_t) ld * 2};
    const cuuint32_t box[2] = {(cuuint32_t) SLAB_ROWS, (cuuint32_t) BT}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, dst, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill fp8: tensor map for [%lld x %lld] output rows", (long long) tokens, (long long) rows);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

}  // namespace

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill fp8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "prefill fp8: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_tcgen05_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_tcgen05_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "prefill fp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    const bool bf16 = epi == Epilogue::StoreBf16 || epi == Epilogue::AddBf16;
    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, BT);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & (bf16 ? 15 : 7)) != 0 ||
            s.ld_dst % (bf16 ? 8 : 2) != 0 || s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill fp8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, BR);
        if (bf16) tmap_out(&p.tm_out[i], s.dst, s.rows, rows, s.ld_dst);
        p.seg[i] = {s.w_scale, s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) ((s.rows + BR - 1) / BR);
    }
    p.a_scale = (const float*) ((const uint8_t*) act + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + BT - 1) / BT);
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.epi = (int) epi;
    if (bf16)
        gemm_tcgen05_kernel<true><<<(unsigned) (tiles * p.tok_tiles), NT, SMEM, (cudaStream_t) stream>>>(p);
    else
        gemm_tcgen05_kernel<false><<<(unsigned) (tiles * p.tok_tiles), NT, SMEM, (cudaStream_t) stream>>>(p);
    ck("gemm");
}

void gemm(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const void* act, int64_t rows, void* dst,
          int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scale, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::fp8
