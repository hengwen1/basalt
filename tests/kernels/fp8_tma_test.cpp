// tests/kernels/fp8_tma_test.cpp - basalt::kernels::fp8_a8_* (include/basalt/kernels/fp8_gemm.hpp): quantizers and
// row-scaled E4M3 products (FP32, BF16, SwiGLU BF16, shared-down FP32) against a double-precision CPU reference on the
// same codes, across small-window and bulk token counts, non-tile-multiple token counts, and token-count invariance.
// Exit 77 without a GPU.
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp8_tma_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return static_cast<float>(v);
}

uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, 2);
    return bits;
}

float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

uint8_t rand_e4m3(std::mt19937& rng) {
    for (;;) {
        const uint8_t b = static_cast<uint8_t>(rng() & 0xffu);
        if ((b & 0x7fu) != 0x7fu) return b;
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool all_finite = true;
};

void update_err(ErrStats& st, float got, double want, double denom_floor) {
    if (!std::isfinite(got) || !std::isfinite(want)) {
        st.all_finite = false;
        return;
    }
    const double ae = std::fabs(static_cast<double>(got) - want);
    const double re = ae / (std::fabs(want) + denom_floor);
    st.max_abs = std::max(st.max_abs, ae);
    st.max_rel = std::max(st.max_rel, re);
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 1.75f);
    int fails = 0;

    // 1. Quantizer parity (FP32 and BF16 inputs -> E4M3 codes + per-token scale).
    {
        const int T = 135, K = 512;
        std::vector<float> hx((size_t) T * K);
        std::vector<uint16_t> hxb((size_t) T * K);
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = nd(rng);
            hxb[i] = f32_to_bf16_bits(hx[i]);
            hx[i] = bf16_bits_to_f32(hxb[i]);   // exact BF16 values so f32 and bf16 quantizers match bitwise
        }
        float* dx = nullptr;
        uint16_t* dxb = nullptr;
        uint8_t *dc1 = nullptr, *dc2 = nullptr;
        float *ds1 = nullptr, *ds2 = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx");
        ck(cudaMalloc(&dxb, hxb.size() * 2), "malloc dxb");
        ck(cudaMalloc(&dc1, hx.size()), "malloc dc1");
        ck(cudaMalloc(&dc2, hx.size()), "malloc dc2");
        ck(cudaMalloc(&ds1, (size_t) T * 4), "malloc ds1");
        ck(cudaMalloc(&ds2, (size_t) T * 4), "malloc ds2");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
        ck(cudaMemcpy(dxb, hxb.data(), hxb.size() * 2, cudaMemcpyHostToDevice), "copy dxb");

        k::fp8_a8_quantize_f32(dx, K, T, dc1, ds1, nullptr);
        k::fp8_a8_quantize_bf16(dxb, K, T, dc2, ds2, nullptr);
        ck(cudaDeviceSynchronize(), "sync quantize");

        std::vector<uint8_t> c1(hx.size()), c2(hx.size());
        std::vector<float> s1(T), s2(T);
        ck(cudaMemcpy(c1.data(), dc1, c1.size(), cudaMemcpyDeviceToHost), "copy c1");
        ck(cudaMemcpy(c2.data(), dc2, c2.size(), cudaMemcpyDeviceToHost), "copy c2");
        ck(cudaMemcpy(s1.data(), ds1, s1.size() * 4, cudaMemcpyDeviceToHost), "copy s1");
        ck(cudaMemcpy(s2.data(), ds2, s2.size() * 4, cudaMemcpyDeviceToHost), "copy s2");

        double max_scale_err = 0.0;
        for (int t = 0; t < T; ++t) {
            float amax = 0.0f;
            for (int j = 0; j < K; ++j) amax = std::max(amax, std::fabs(hx[(size_t) t * K + j]));
            max_scale_err = std::max(max_scale_err, std::fabs((double) s1[t] - (double) (amax / 448.0f)));
        }
        const bool same = (c1 == c2) && (s1 == s2);
        std::printf("fp8_a8_quantize: f32/bf16 bitwise=%s, max_scale_err=%.3g\n", same ? "yes" : "NO", max_scale_err);
        if (!same || max_scale_err > 1e-6) ++fails;
        cudaFree(dx); cudaFree(dxb); cudaFree(dc1); cudaFree(dc2); cudaFree(ds1); cudaFree(ds2);
    }

    // 2. GEMM parity across small-window (T=17) and bulk (T=135, partial N=384 and SwiGLU N=512).
    const int K = 512;
    const int R_lin = 384;   // multiple of 128, not multiple of 256 (tests partial N tile)
    const int R_glu = 512;   // 2 * 256 for SwiGLU
    const int T_cases[] = {17, 135};

    std::vector<uint8_t> hw_lin((size_t) R_lin * K);
    std::vector<uint16_t> hws_lin(R_lin);
    for (auto& b : hw_lin) b = rand_e4m3(rng);
    for (auto& s : hws_lin) s = f32_to_bf16_bits(ud(rng) * 0.05f);

    std::vector<uint8_t> hw_glu((size_t) R_glu * K);
    std::vector<uint16_t> hws_glu(R_glu);
    for (auto& b : hw_glu) b = rand_e4m3(rng);
    for (auto& s : hws_glu) s = f32_to_bf16_bits(ud(rng) * 0.02f);

    uint8_t *dw_lin = nullptr, *dw_glu = nullptr;
    uint16_t *dws_lin = nullptr, *dws_glu = nullptr;
    ck(cudaMalloc(&dw_lin, hw_lin.size()), "malloc dw_lin");
    ck(cudaMalloc(&dws_lin, hws_lin.size() * 2), "malloc dws_lin");
    ck(cudaMalloc(&dw_glu, hw_glu.size()), "malloc dw_glu");
    ck(cudaMalloc(&dws_glu, hws_glu.size() * 2), "malloc dws_glu");
    ck(cudaMemcpy(dw_lin, hw_lin.data(), hw_lin.size(), cudaMemcpyHostToDevice), "copy dw_lin");
    ck(cudaMemcpy(dws_lin, hws_lin.data(), hws_lin.size() * 2, cudaMemcpyHostToDevice), "copy dws_lin");
    ck(cudaMemcpy(dw_glu, hw_glu.data(), hw_glu.size(), cudaMemcpyHostToDevice), "copy dw_glu");
    ck(cudaMemcpy(dws_glu, hws_glu.data(), hws_glu.size() * 2, cudaMemcpyHostToDevice), "copy dws_glu");

    std::vector<float> y_f32_135;
    std::vector<uint16_t> y_bf16_135, y_glu_135;
    std::vector<uint8_t> hx_135;
    std::vector<float> hxs_135;

    for (int T : T_cases) {
        std::vector<uint8_t> hx((size_t) T * K);
        std::vector<float> hxs(T), hbeta(T), hrouted((size_t) T * R_lin);
        for (auto& b : hx) b = rand_e4m3(rng);
        for (auto& s : hxs) s = ud(rng) * 0.05f;
        for (auto& b : hbeta) b = ud(rng) * 0.5f;
        for (auto& r : hrouted) r = nd(rng) * 2.0f;

        uint8_t* dx = nullptr;
        float *dxs = nullptr, *dbeta = nullptr, *drouted = nullptr;
        float *dy_f32 = nullptr, *dy_sd = nullptr, *dy_sd_null = nullptr, *dy_sd_inp = nullptr;
        uint16_t *dy_bf16 = nullptr, *dy_glu = nullptr;
        ck(cudaMalloc(&dx, hx.size()), "malloc dx");
        ck(cudaMalloc(&dxs, (size_t) T * 4), "malloc dxs");
        ck(cudaMalloc(&dbeta, (size_t) T * 4), "malloc dbeta");
        ck(cudaMalloc(&drouted, hrouted.size() * 4), "malloc drouted");
        ck(cudaMalloc(&dy_f32, (size_t) T * R_lin * 4), "malloc dy_f32");
        ck(cudaMalloc(&dy_bf16, (size_t) T * R_lin * 2), "malloc dy_bf16");
        ck(cudaMalloc(&dy_glu, (size_t) T * (R_glu / 2) * 2), "malloc dy_glu");
        ck(cudaMalloc(&dy_sd, (size_t) T * R_lin * 4), "malloc dy_sd");
        ck(cudaMalloc(&dy_sd_null, (size_t) T * R_lin * 4), "malloc dy_sd_null");
        ck(cudaMalloc(&dy_sd_inp, (size_t) T * R_lin * 4), "malloc dy_sd_inp");

        ck(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice), "copy dx");
        ck(cudaMemcpy(dxs, hxs.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "copy dxs");
        ck(cudaMemcpy(dbeta, hbeta.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "copy dbeta");
        ck(cudaMemcpy(drouted, hrouted.data(), hrouted.size() * 4, cudaMemcpyHostToDevice), "copy drouted");
        ck(cudaMemcpy(dy_sd_inp, hrouted.data(), hrouted.size() * 4, cudaMemcpyHostToDevice), "copy dy_sd_inp");

        const k::Fp8A8Gemm g_lin{dx, dxs, dw_lin, dws_lin, R_lin, K, T};
        const k::Fp8A8Gemm g_glu{dx, dxs, dw_glu, dws_glu, R_glu, K, T};
        k::fp8_a8_gemm_f32(g_lin, dy_f32, nullptr);
        k::fp8_a8_gemm_bf16(g_lin, dy_bf16, nullptr);
        k::fp8_a8_swiglu_bf16(g_glu, dy_glu, nullptr);
        k::fp8_a8_shared_down_f32(g_lin, dbeta, drouted, dy_sd, nullptr);
        k::fp8_a8_shared_down_f32(g_lin, dbeta, nullptr, dy_sd_null, nullptr);
        k::fp8_a8_shared_down_f32(g_lin, dbeta, dy_sd_inp, dy_sd_inp, nullptr);
        ck(cudaDeviceSynchronize(), "sync gemms");

        std::vector<float> y_f32((size_t) T * R_lin), y_sd((size_t) T * R_lin);
        std::vector<float> y_sd_null((size_t) T * R_lin), y_sd_inp((size_t) T * R_lin);
        std::vector<uint16_t> y_bf16((size_t) T * R_lin), y_glu((size_t) T * (R_glu / 2));
        ck(cudaMemcpy(y_f32.data(), dy_f32, y_f32.size() * 4, cudaMemcpyDeviceToHost), "copy y_f32");
        ck(cudaMemcpy(y_bf16.data(), dy_bf16, y_bf16.size() * 2, cudaMemcpyDeviceToHost), "copy y_bf16");
        ck(cudaMemcpy(y_glu.data(), dy_glu, y_glu.size() * 2, cudaMemcpyDeviceToHost), "copy y_glu");
        ck(cudaMemcpy(y_sd.data(), dy_sd, y_sd.size() * 4, cudaMemcpyDeviceToHost), "copy y_sd");
        ck(cudaMemcpy(y_sd_null.data(), dy_sd_null, y_sd_null.size() * 4, cudaMemcpyDeviceToHost), "copy y_sd_null");
        ck(cudaMemcpy(y_sd_inp.data(), dy_sd_inp, y_sd_inp.size() * 4, cudaMemcpyDeviceToHost), "copy y_sd_inp");

        ErrStats e_f32, e_bf16, e_sd, e_sd_null, e_glu;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < R_lin; ++r) {
                double acc = 0.0, mag = 0.0;
                for (int j = 0; j < K; ++j) {
                    const double a = e4m3(hx[(size_t) t * K + j]);
                    const double w = e4m3(hw_lin[(size_t) r * K + j]);
                    acc += a * w;
                    mag += std::fabs(a * w);
                }
                const double scale = (double) hxs[t] * (double) bf16_bits_to_f32(hws_lin[r]);
                const double ref = acc * scale;
                const double denom = mag * scale + 1e-6;
                const size_t idx = (size_t) t * R_lin + r;
                update_err(e_f32, y_f32[idx], ref, denom);
                update_err(e_bf16, bf16_bits_to_f32(y_bf16[idx]), ref, std::fabs(ref) + 1e-3);
                const double ref_sd = (double) hrouted[idx] + (double) hbeta[t] * ref;
                update_err(e_sd, y_sd[idx], ref_sd, std::fabs((double) hrouted[idx]) + (double) hbeta[t] * denom);
                const double ref_sd_null = (double) hbeta[t] * ref;
                update_err(e_sd_null, y_sd_null[idx], ref_sd_null, (double) hbeta[t] * denom);
            }
            const int W = R_glu / 2;
            for (int r = 0; r < W; ++r) {
                double ag = 0.0, au = 0.0;
                for (int j = 0; j < K; ++j) {
                    const double a = e4m3(hx[(size_t) t * K + j]);
                    ag += a * e4m3(hw_glu[(size_t) r * K + j]);
                    au += a * e4m3(hw_glu[(size_t) (W + r) * K + j]);
                }
                const double g = ag * (double) hxs[t] * (double) bf16_bits_to_f32(hws_glu[r]);
                const double u = au * (double) hxs[t] * (double) bf16_bits_to_f32(hws_glu[W + r]);
                const double ref = (g / (1.0 + std::exp(-g))) * u;
                update_err(e_glu, bf16_bits_to_f32(y_glu[(size_t) t * W + r]), ref, std::fabs(ref) + 1e-3);
            }
        }
        const bool inp_same = (y_sd == y_sd_inp);
        std::printf(
            "fp8_tma T=%d: f32(abs=%.3g rel=%.3g) bf16(abs=%.3g rel=%.3g) "
            "sd(abs=%.3g rel=%.3g inp=%s) sd_null(rel=%.3g) swiglu(abs=%.3g rel=%.3g)\n",
            T, e_f32.max_abs, e_f32.max_rel, e_bf16.max_abs, e_bf16.max_rel,
            e_sd.max_abs, e_sd.max_rel, inp_same ? "ok" : "DIFF", e_sd_null.max_rel,
            e_glu.max_abs, e_glu.max_rel);

        if (!e_f32.all_finite || e_f32.max_rel > 1e-2) ++fails;   // TMA warp path stages through BF16; tcgen05 stays FP32
        if (!e_bf16.all_finite || e_bf16.max_rel > 1e-2) ++fails;
        if (!e_sd.all_finite || e_sd.max_rel > 1e-5 || !inp_same) ++fails;
        if (!e_sd_null.all_finite || e_sd_null.max_rel > 1e-5) ++fails;
        if (!e_glu.all_finite || e_glu.max_rel > 1e-2) ++fails;

        if (T == 135) {
            y_f32_135 = std::move(y_f32);
            y_bf16_135 = std::move(y_bf16);
            y_glu_135 = std::move(y_glu);
            hx_135 = std::move(hx);
            hxs_135 = std::move(hxs);
        }

        cudaFree(dx); cudaFree(dxs); cudaFree(dbeta); cudaFree(drouted);
        cudaFree(dy_f32); cudaFree(dy_bf16); cudaFree(dy_glu);
        cudaFree(dy_sd); cudaFree(dy_sd_null); cudaFree(dy_sd_inp);
    }

    // 3. Token-count invariance on the bulk path: rows 0..129 at T=130 must be bitwise identical to T=135.
    {
        const int T2 = 130;
        uint8_t* dx = nullptr;
        float *dxs = nullptr, *dy_f32 = nullptr;
        uint16_t *dy_bf16 = nullptr, *dy_glu = nullptr;
        ck(cudaMalloc(&dx, (size_t) T2 * K), "malloc dx inv");
        ck(cudaMalloc(&dxs, (size_t) T2 * 4), "malloc dxs inv");
        ck(cudaMalloc(&dy_f32, (size_t) T2 * R_lin * 4), "malloc dy_f32 inv");
        ck(cudaMalloc(&dy_bf16, (size_t) T2 * R_lin * 2), "malloc dy_bf16 inv");
        ck(cudaMalloc(&dy_glu, (size_t) T2 * (R_glu / 2) * 2), "malloc dy_glu inv");
        ck(cudaMemcpy(dx, hx_135.data(), (size_t) T2 * K, cudaMemcpyHostToDevice), "copy dx inv");
        ck(cudaMemcpy(dxs, hxs_135.data(), (size_t) T2 * 4, cudaMemcpyHostToDevice), "copy dxs inv");

        k::fp8_a8_gemm_f32({dx, dxs, dw_lin, dws_lin, R_lin, K, T2}, dy_f32, nullptr);
        k::fp8_a8_gemm_bf16({dx, dxs, dw_lin, dws_lin, R_lin, K, T2}, dy_bf16, nullptr);
        k::fp8_a8_swiglu_bf16({dx, dxs, dw_glu, dws_glu, R_glu, K, T2}, dy_glu, nullptr);
        ck(cudaDeviceSynchronize(), "sync inv");

        std::vector<float> y_f32((size_t) T2 * R_lin);
        std::vector<uint16_t> y_bf16((size_t) T2 * R_lin), y_glu((size_t) T2 * (R_glu / 2));
        ck(cudaMemcpy(y_f32.data(), dy_f32, y_f32.size() * 4, cudaMemcpyDeviceToHost), "copy y_f32 inv");
        ck(cudaMemcpy(y_bf16.data(), dy_bf16, y_bf16.size() * 2, cudaMemcpyDeviceToHost), "copy y_bf16 inv");
        ck(cudaMemcpy(y_glu.data(), dy_glu, y_glu.size() * 2, cudaMemcpyDeviceToHost), "copy y_glu inv");

        const bool s_f32 = std::memcmp(y_f32.data(), y_f32_135.data(), y_f32.size() * 4) == 0;
        const bool s_bf16 = std::memcmp(y_bf16.data(), y_bf16_135.data(), y_bf16.size() * 2) == 0;
        const bool s_glu = std::memcmp(y_glu.data(), y_glu_135.data(), y_glu.size() * 2) == 0;
        std::printf("fp8_tma token-count invariance (130 vs 135): f32=%s bf16=%s swiglu=%s\n",
                    s_f32 ? "yes" : "NO", s_bf16 ? "yes" : "NO", s_glu ? "yes" : "NO");
        if (!s_f32 || !s_bf16 || !s_glu) ++fails;

        cudaFree(dx); cudaFree(dxs); cudaFree(dy_f32); cudaFree(dy_bf16); cudaFree(dy_glu);
    }

    cudaFree(dw_lin); cudaFree(dws_lin); cudaFree(dw_glu); cudaFree(dws_glu);
    if (cudaGetLastError() != cudaSuccess) ++fails;
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
