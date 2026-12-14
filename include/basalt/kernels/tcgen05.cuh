// include/basalt/kernels/tcgen05.cuh - shared 5th-generation Tensor Core (UMMA + TMEM) device primitives.
// Header-only, no __global__ kernels: included by the sm_110a prefill/GEMM translation units.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::tcgen05 {

// Shared-memory swizzle modes in a tcgen05 matrix descriptor (bits 61..63).
constexpr uint32_t kSwizzleNone = 0u;
constexpr uint32_t kSwizzle128B = 2u;
constexpr uint32_t kSwizzle64B = 4u;
constexpr uint32_t kSwizzle32B = 6u;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

// Blackwell shared-memory matrix descriptor for tcgen05.mma / tcgen05.cp:
//   bits  0..13 : start address >> 4
//   bits 16..29 : leading byte offset (LBO) >> 4
//   bits 32..45 : stride byte offset (SBO) >> 4
//   bit  46     : fixed 1
//   bits 61..63 : swizzle mode
__device__ __forceinline__ uint64_t make_smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t swizzle) {
    uint64_t d = 0;
    d |= (uint64_t) ((addr >> 4) & 0x3FFFu);
    d |= (uint64_t) ((lbo >> 4) & 0x3FFFu) << 16;
    d |= (uint64_t) ((sbo >> 4) & 0x3FFFu) << 32;
    d |= 1ull << 46;
    d |= (uint64_t) swizzle << 61;
    return d;
}

// Descriptor for a 32x16B (512B) scale-factor tile copied via tcgen05.cp.cta_group::1.32x128b.warpx4.
__device__ __forceinline__ uint64_t make_sf_desc(uint32_t addr) {
    return make_smem_desc(addr, 128u, 128u, kSwizzleNone);
}

// Instruction descriptor for tcgen05.mma.cta_group::1.kind::f8f6f4 (K-major E4M3 x E4M3 -> F32, K=32).
// M must be 64 or 128; N must be a multiple of 8 in [8, 256].
__device__ __forceinline__ constexpr uint32_t idesc_f8f6f4(int m, int n) {
    return (1u << 4) | (((uint32_t) (n >> 3) & 0x3Fu) << 17) | (((uint32_t) (m >> 4) & 0x1Fu) << 24);
}

// Instruction descriptor for tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X
// (K-major E4M3 x E4M3 -> F32, UE8M0 scales, M=128, K=32).
// N must be a multiple of 8 in [8, 256]; sfa_id and sfb_id select byte 0..3 within each 32-bit TMEM scale column.
__device__ __forceinline__ constexpr uint32_t idesc_mxf8(int n, uint32_t sfa_id, uint32_t sfb_id) {
    return ((sfb_id & 3u) << 4) | (((uint32_t) (n >> 3) & 0x3Fu) << 17) | (1u << 23) | (1u << 27) |
           ((sfa_id & 3u) << 29);
}

// Instruction descriptor for tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X
// (K-major E2M1 x E2M1 -> F32, UE4M3 scales, M=128, K=64).
// N must be a multiple of 8 in [8, 256].
__device__ __forceinline__ constexpr uint32_t idesc_nvf4(int n) {
    return (1u << 7) | (1u << 10) | (((uint32_t) (n >> 3) & 0x3Fu) << 17) | (1u << 27);
}

// Byte offset inside a 32x16B (512B) scale-factor tile for logical row r in [0, 128) and 4-byte scale slot.
// Each 32-lane slice holds 4 bytes for rows r, r+32, r+64, r+96 across its 4 consecutive 32-bit columns.
__device__ __forceinline__ constexpr int sf_tile_u32_idx(int row) {
    return (row & 31) * 4 + (row >> 5);
}

// ---- TMEM allocation & data movement --------------------------------------------------------------------------------

template <int Cols>
__device__ __forceinline__ void tmem_alloc(uint32_t* smem_tmem_addr) {
    static_assert(Cols >= 32 && Cols <= 512 && (Cols & (Cols - 1)) == 0, "TMEM alloc columns must be a power of two in [32, 512]");
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_addr(smem_tmem_addr)), "n"(Cols) : "memory");
}

__device__ __forceinline__ void tmem_relinquish() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

template <int Cols>
__device__ __forceinline__ void tmem_dealloc(uint32_t tmem_base) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_base), "n"(Cols) : "memory");
}

__device__ __forceinline__ void cp_sf(uint32_t tmem_col, uint64_t sf_smem_desc) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(tmem_col), "l"(sf_smem_desc) : "memory");
}

__device__ __forceinline__ void mma_f8f6f4(uint32_t d_tmem, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                           uint32_t accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                 :: "r"(d_tmem), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate) : "memory");
}

__device__ __forceinline__ void mma_mxf8(uint32_t d_tmem, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                         uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0; "
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X "
                 "[%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d_tmem), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
                 : "memory");
}

__device__ __forceinline__ void mma_nvf4(uint32_t d_tmem, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                         uint32_t sfa_tmem, uint32_t sfb_tmem, uint32_t accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X "
                 "[%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(d_tmem), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(sfa_tmem), "r"(sfb_tmem), "r"(accumulate)
                 : "memory");
}

__device__ __forceinline__ void commit(uint64_t* mbar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" :: "r"(smem_addr(mbar)) : "memory");
}

__device__ __forceinline__ void fence_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void fence_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void ld_32x32b_x4(uint32_t tmem_addr, float (&v)[4]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(tmem_addr));
}

__device__ __forceinline__ void ld_32x32b_x8(uint32_t tmem_addr, float (&v)[8]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                   "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                 : "r"(tmem_addr));
}

__device__ __forceinline__ void ld_32x32b_x16(uint32_t tmem_addr, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                   "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                   "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
                 : "r"(tmem_addr));
}

// ---- mbarrier & TMA helpers -----------------------------------------------------------------------------------------

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr(b)), "r"(n) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :: "r"(smem_addr(b)), "r"(phase), "r"(0x989680u) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_addr(b)) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_addr(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* dst, const void* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar)) : "memory");
}

__device__ __forceinline__ void tma_store_2d(const void* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(src)) : "memory");
}

__device__ __forceinline__ void tma_stores_wait() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

}  // namespace basalt::kernels::tcgen05
