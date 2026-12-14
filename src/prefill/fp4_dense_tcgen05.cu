// src/prefill/fp4_dense_tcgen05.cu - sm_110a 5th-gen Tensor Core (tcgen05.mma kind::mxf4nvf4.block_scale + TMEM)
// path for prefill::fp4_dense.
#include "basalt/prefill/fp4_dense.hpp"

#include "basalt/kernels/silu.cuh"
#include "basalt/kernels/tcgen05.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::fp4_dense {
namespace {

using namespace basalt::kernels::tcgen05;

constexpr int kBT = 128;              // tokens per block (M = 128)
constexpr int kBR = 128;              // weight rows per block per branch (N = 128 plain, 256 SwiGLU)
constexpr int kStages = 4;
constexpr int kScaleSlots = 3;        // covers 6 K-stages (> kStages = 4)
constexpr int kScaleHalfBytes = kBT * 16;   // 128 tokens x 16 groups = 2048 B (half of a 256-token scale tile)
constexpr int kSlabRows = 64;
constexpr int kSlabBytes = kBT * kSlabRows * 2;   // 128 tokens x 64 BF16 = 16 KiB
constexpr int kThreads = 192;         // warps 0..3: epilogue (128t), warp 4: TMA producer, warp 5: SF pack + UMMA issuer

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "descriptor size");

struct Params {
    TmaDesc a_codes, a_scales, b_codes[2], b_scales[2];
    TmaDesc out;
    const float* gs;
    const float* ws[2];
    float* dst;
    __nv_bfloat16* hdst;
    int64_t ld;
    int tokens, K, tok_tiles;
    float* amax;
};

template <bool SWIGLU>
struct alignas(1024) Shared {
    static constexpr int kBranches = SWIGLU ? 2 : 1;
    alignas(128) uint8_t a_codes[kStages][kBT * 64];                        // 32 KiB (also holds 2 BF16 output slabs)
    alignas(128) uint8_t b_codes[kStages][kBranches * kBR * 64];            // 32 KiB or 64 KiB
    alignas(128) uint8_t b_scales[kStages][kBranches][kBR * 2 * 4];         // 4 KiB or 8 KiB (already 32x16B layout!)
    alignas(128) uint32_t a_scales_raw[kScaleSlots][kBT * 4];               // 6 KiB (token-major 4 u32s per token)
    alignas(128) uint32_t sfa_packed[kStages][2][128];                      // 4 KiB (32x16B packed for tcgen05.cp)
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t mma_done;
    alignas(8) uint64_t tile_in;
    alignas(8) uint64_t tile_out;
    alignas(16) float gs[kBT];
    uint32_t tmem;
};

static_assert(sizeof(Shared<false>) <= 220 * 1024, "plain Shared fits Thor opt-in smem");
static_assert(sizeof(Shared<true>) <= 220 * 1024, "swiglu Shared fits Thor opt-in smem");
static_assert(kBT * kBR * 2 <= (int) sizeof(Shared<false>::a_codes), "BF16 output tile fits in a_codes");

__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

template <bool SWIGLU, bool ADD, bool BF = false>
__global__ void __launch_bounds__(kThreads, 1) fp4_dense_tcgen05_kernel(const __grid_constant__ Params p) {
    constexpr int kBranches = SWIGLU ? 2 : 1;
    constexpr int kTmemCols = SWIGLU ? 512 : 256;
    constexpr int kN = kBranches * kBR;
    constexpr bool kStaged = SWIGLU || BF;
    constexpr int kSlabs = kBR / kSlabRows;   // 2 slabs of 64 BF16 cols

    extern __shared__ __align__(1024) unsigned char raw[];
    auto& sh = *reinterpret_cast<Shared<SWIGLU>*>(raw);
    uint8_t* out_tile = raw;   // reuses sh.a_codes (32 KiB) once mma_done fires

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * kBR;
    const int token_begin = tok_tile * kBT;
    const int ktiles = p.K / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], 1);
        }
        mbar_init(&sh.mma_done, 1);
        mbar_init(&sh.tile_in, 1);
        mbar_init(&sh.tile_out, 4);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 5) {
        tmem_alloc<kTmemCols>(&sh.tmem);
        tmem_relinquish();
    }
    __syncthreads();

    if (warp == 4) {
        // TMA producer warp
        const int scale_tile_base = (tok_tile >> 1) * (p.K / 256);
        const int tok_half_row = (tok_tile & 1) * 8;
        const auto issue = [&](int kt) {
            const int st = kt % kStages;
            if (kt >= kStages) mbar_wait(&sh.empty[st], ((kt - kStages) / kStages) & 1u);
            if (lane == 0) {
                const bool load_as = (kt & 1) == 0;
                constexpr uint32_t kBaseTx = kBT * 64 + kBranches * kBR * 64 + kBranches * kBR * 2 * 4;
                mbar_expect_tx(&sh.full[st], load_as ? kBaseTx + kScaleHalfBytes : kBaseTx);
                tma_load_2d(sh.a_codes[st], &p.a_codes, kt * 64, token_begin, &sh.full[st]);
#pragma unroll
                for (int b = 0; b < kBranches; ++b) {
                    tma_load_2d(sh.b_codes[st] + b * kBR * 64, &p.b_codes[b], kt * 64, row_begin, &sh.full[st]);
                    const int srow = ((row_begin / 128) * (p.K / 64) + kt * 2) * 32;
                    tma_load_2d(sh.b_scales[st][b], &p.b_scales[b], 0, srow, &sh.full[st]);
                }
                if (load_as) {
                    const int st_idx = scale_tile_base + (kt >> 1);
                    tma_load_2d(sh.a_scales_raw[(kt >> 1) % kScaleSlots], &p.a_scales, 0, st_idx * 16 + tok_half_row,
                                &sh.full[st]);
                }
            }
        };
        const int first = min(kStages, ktiles);
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (kStaged) {
            const int t = token_begin + lane * 4;
            cp16z(sh.gs + lane * 4, p.gs + t, min(max(p.tokens - t, 0), 4) * 4);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        for (int kt = first; kt < ktiles; ++kt) issue(kt);
        if constexpr (kStaged) {
            mbar_wait(&sh.mma_done, 0);
            if (lane == 0) {
                if constexpr (ADD) {
                    mbar_expect_tx(&sh.tile_in, kSlabs * kSlabBytes);
#pragma unroll
                    for (int s = 0; s < kSlabs; ++s)
                        tma_load_2d(out_tile + s * kSlabBytes, &p.out, row_begin + s * kSlabRows, token_begin, &sh.tile_in);
                } else {
                    mbar_arrive(&sh.tile_in);
                }
            }
            mbar_wait(&sh.tile_out, 0);
            if (lane == 0) {
#pragma unroll
                for (int s = 0; s < kSlabs; ++s)
                    tma_store_2d(&p.out, row_begin + s * kSlabRows, token_begin, out_tile + s * kSlabBytes);
                tma_stores_wait();
            }
        }
    } else if (warp == 5) {
        // SF repack (all 32 lanes) + single-thread UMMA issuer
        const uint32_t tmem = sh.tmem;
        constexpr uint32_t id = idesc_nvf4(kN);
        constexpr uint32_t kSfBase = (uint32_t) kN;
        constexpr uint32_t kSfStride = SWIGLU ? 24u : 16u;
        for (int kt = 0; kt < ktiles; ++kt) {
            const int st = kt % kStages;
            mbar_wait(&sh.full[st], (kt / kStages) & 1u);

            // Pack 128 tokens x 2 k64 scale u32s from token-major a_scales_raw into 32x16B tcgen05.cp layout.
            const uint32_t* raw_as = sh.a_scales_raw[(kt >> 1) % kScaleSlots];
            const int k_off = (kt & 1) * 2;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = q * 32 + lane;
                const int dst = lane * 4 + q;   // == sf_tile_u32_idx(r)
                sh.sfa_packed[st][0][dst] = raw_as[r * 4 + k_off + 0];
                sh.sfa_packed[st][1][dst] = raw_as[r * 4 + k_off + 1];
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();

            if (lane == 0) {
                const uint32_t sf_slot = (uint32_t) (kt & 1);
                const uint32_t sfa_base = tmem + kSfBase + sf_slot * kSfStride;
                const uint32_t sfb_base = sfa_base + 8u;
                const uint32_t a_base = smem_addr(sh.a_codes[st]);
                const uint32_t b_base = smem_addr(sh.b_codes[st]);
#pragma unroll
                for (int k64 = 0; k64 < 2; ++k64) {
                    const uint32_t sfa_t = sfa_base + (uint32_t) k64 * 4u;
                    const uint32_t sfb_t = sfb_base + (uint32_t) k64 * (SWIGLU ? 8u : 4u);
                    cp_sf(sfa_t, make_sf_desc(smem_addr(sh.sfa_packed[st][k64])));
                    cp_sf(sfb_t, make_sf_desc(smem_addr(sh.b_scales[st][0] + k64 * 512)));
                    if constexpr (SWIGLU)
                        cp_sf(sfb_t + 4u, make_sf_desc(smem_addr(sh.b_scales[st][1] + k64 * 512)));
                    const uint64_t da = make_smem_desc(a_base + (uint32_t) k64 * 32u, 16u, 512u, kSwizzle64B);
                    const uint64_t db = make_smem_desc(b_base + (uint32_t) k64 * 32u, 16u, 512u, kSwizzle64B);
                    mma_nvf4(tmem, da, db, id, sfa_t, sfb_t, (kt > 0 || k64 > 0) ? 1u : 0u);
                }
                commit(&sh.empty[st]);
            }
        }
        if (lane == 0) commit(&sh.mma_done);
    } else {
        // Warps 0..3 (128 threads): epilogue warpgroup, each thread owns token tl = warp * 32 + lane
        mbar_wait(&sh.mma_done, 0);
        const uint32_t tmem_row = sh.tmem + ((uint32_t) (warp * 32) << 16);
        const int tl = warp * 32 + lane;
        const int tk = token_begin + tl;
        const float s0 = *p.ws[0];
        const float s1 = SWIGLU ? *p.ws[1] : 0.0f;

        if constexpr (kStaged) {
            mbar_wait(&sh.tile_in, 0);
            const float g = sh.gs[tl];
            float amax = 0.0f;
            const float ag = __fmul_rn(g, s0);
            const float au = SWIGLU ? __fmul_rn(g, s1) : 0.0f;
#pragma unroll
            for (int s = 0; s < kSlabs; ++s) {
                uint8_t* slab_row = out_tile + s * kSlabBytes + tl * 128;
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float v[16];
                    ld_32x32b_x16(tmem_row + (uint32_t) (s * kSlabRows + grp * 16), v);
                    float u[16];
                    if constexpr (SWIGLU) ld_32x32b_x16(tmem_row + (uint32_t) (kBR + s * kSlabRows + grp * 16), u);
                    wait_ld();
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int mr = grp * 2 + h;
                        uint8_t* p16 = slab_row + ((mr ^ (tl & 7)) << 4);
                        uint4 out_u{};
                        uint32_t* out_p = reinterpret_cast<uint32_t*>(&out_u);
                        uint4 res_u{};
                        const uint32_t* res_p = reinterpret_cast<const uint32_t*>(&res_u);
                        if constexpr (!SWIGLU && ADD) res_u = *reinterpret_cast<const uint4*>(p16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int i0 = h * 8 + j * 2;
                            float x0, x1;
                            if constexpr (SWIGLU) {
                                x0 = __fmul_rn(kernels::silu_quotient(__fmul_rn(v[i0], ag)), __fmul_rn(u[i0], au));
                                x1 = __fmul_rn(kernels::silu_quotient(__fmul_rn(v[i0 + 1], ag)), __fmul_rn(u[i0 + 1], au));
                            } else {
                                x0 = __fmul_rn(v[i0], ag);
                                x1 = __fmul_rn(v[i0 + 1], ag);
                                if constexpr (ADD) {
                                    const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res_p[j]));
                                    x0 = __fadd_rn(r2.x, x0);
                                    x1 = __fadd_rn(r2.y, x1);
                                }
                            }
                            const __nv_bfloat162 b2 = __floats2bfloat162_rn(x0, x1);
                            if constexpr (SWIGLU) {
                                amax = fmaxf(amax, fmaxf(fabsf(__low2float(b2)), fabsf(__high2float(b2))));
                            }
                            out_p[j] = *reinterpret_cast<const uint32_t*>(&b2);
                        }
                        *reinterpret_cast<uint4*>(p16) = out_u;
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.tile_out);
            if constexpr (SWIGLU) {
                if (p.amax && tk < p.tokens) atomicMax(reinterpret_cast<int*>(p.amax + tk), __float_as_int(amax));
            }
        } else {
            const bool live = tk < p.tokens;
            const float g = live ? p.gs[tk] : 0.0f;
            const float alpha = __fmul_rn(g, s0);
            float* out = live ? p.dst + (int64_t) tk * p.ld + row_begin : nullptr;
#pragma unroll
            for (int c = 0; c < kBR; c += 16) {
                float v[16];
                ld_32x32b_x16(tmem_row + (uint32_t) c, v);
                wait_ld();
                if (!live) continue;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    float x0 = __fmul_rn(v[j], alpha);
                    float x1 = __fmul_rn(v[j + 1], alpha);
                    if constexpr (ADD) {
                        const float2 r2 = __ldcg(reinterpret_cast<const float2*>(out + c + j));
                        x0 = __fadd_rn(r2.x, x0);
                        x1 = __fadd_rn(r2.y, x1);
                    }
                    *reinterpret_cast<float2*>(out + c + j) = make_float2(x0, x1);
                }
            }
        }
    }

    __syncthreads();
    if (warp == 5) tmem_dealloc<kTmemCols>(sh.tmem);
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

TmaDesc map_2d(const void* base, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r,
               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promo, const char* what,
               CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "fp4 dense: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    CUtensorMap m{};
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
    if (f(&m, type, 2, const_cast<void*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promo,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp4 dense: tensor map of %s failed", what);
        std::exit(1);
    }
    TmaDesc d{};
    std::memcpy(&d, &m, sizeof d);
    return d;
}

// Activation scale tiles are padded to 256 tokens by quantize_kernel in fp4_dense.cu.
int64_t padded256(int64_t tokens) { return (tokens + 255) / 256 * 256; }

template <bool SWIGLU, bool ADD, bool BF = false>
void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens,
            cudaStream_t s) {
    constexpr int kSmem = (int) sizeof(Shared<SWIGLU>);
    static std::atomic<bool> configured[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(fp4_dense_tcgen05_kernel<SWIGLU, ADD, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem),
           "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    const uint8_t* a = (const uint8_t*) act;
    const int64_t code_bytes = tokens * (K / 2);
    p.a_codes = map_2d(a, K / 2, tokens, K / 2, 64, kBT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                       "activation codes");
    // Each 256-token scale tile is 16 rows of 256 bytes; a 128-token CTA reads 8 rows of 256 bytes (2048 B).
    p.a_scales = map_2d(a + code_bytes, 256, padded256(tokens) / 256 * (K / 256) * 16, 256, 256, 8,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    const void* w[2] = {w0, w1};
    for (int b = 0; b < (SWIGLU ? 2 : 1); ++b) {
        const uint8_t* wb = (const uint8_t*) w[b];
        p.b_codes[b] = map_2d(wb, K / 2, rows, K / 2, 64, kBR, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                              "weight codes");
        p.b_scales[b] = map_2d(wb + rows * K / 2, 16, (uint64_t) rows * K / 256, 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    }
    if constexpr (SWIGLU || BF) {
        const void* out = SWIGLU ? (const void*) p.hdst : (const void*) p.dst;
        p.out = map_2d(out, (uint64_t) rows, (uint64_t) tokens, (uint64_t) p.ld * 2, kSlabRows, kBT,
                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "output rows",
                       CU_TENSOR_MAP_DATA_TYPE_UINT16);
    }
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kBT - 1) / kBT);
    const int64_t row_tiles = rows / kBR;
    fp4_dense_tcgen05_kernel<SWIGLU, ADD, BF><<<(unsigned) (row_tiles * p.tok_tiles), kThreads, kSmem, s>>>(p);
    ck(cudaGetLastError(), "product");
}

void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst,
           int64_t ld, const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) ||
        !al(b, 16) || !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows,
                           (long long) K, (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
