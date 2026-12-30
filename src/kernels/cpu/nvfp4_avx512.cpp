// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX-512 branch) is single-token: every token re-decodes the codes and
// rebuilds the scales.  Here a block's codes, sign mask and UE4M3 scales are decoded once and every token applies
// them with a masked subtract and one VNNI dot.  Per token and row the arithmetic is the ggml dot's: the same
// int32 sums per 4 bytes (dpbusd equals maddubs + madd at these magnitudes), the same per-lane fp32 products
// d_y * scale, the same fused accumulation across blocks and the same final reduction, so results are bitwise equal.
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <bit>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code.  Built at compile
// time: this file is compiled for AVX-512, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

// Magnitude lookup matching |kvalues_fp4[i]| so aw decodes directly from 4-bit codes without vpabsb.
static constexpr int8_t kabs_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

// Largest row the per-token activation buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-unpacked Q8_0 activation pair for one NVFP4 block (64 weights = 2 Q8_0 blocks): 64 int8 activations in a,
// and expanded Q8_0 scales (d0 on lanes 0..7, d1 on lanes 8..15) in d.
struct alignas(64) TokBlk {
    __m512i a;
    __m512 d;
};

TokBlk* tok_buf() {
    alignas(64) static thread_local TokBlk buf[kMaxT * kMaxN / 64];
    return buf;
}

// One decoded weight block: |w| bytes, the 64-lane negative-weight mask (codes 9..15, matching sign(kvalues_fp4)),
// and the 16-lane fp32 scale (sub-block s on lanes 4s..4s+3).
inline void decode(const block_nvfp4* x, const __m512i abs_vals, const __m256i m4b, const __m512i eight,
                   const __m512i lane, __m512i& aw, __mmask64& sm, __m512& ws) {
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m512i c02_13 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi64(lo, hi)),
                                              _mm256_unpackhi_epi64(lo, hi), 1);
    const __m512i codes = _mm512_shuffle_i64x2(c02_13, c02_13, _MM_SHUFFLE(3, 1, 2, 0));
    aw = _mm512_shuffle_epi8(abs_vals, codes);
    sm = _mm512_cmpgt_epu8_mask(codes, eight);
    const __m128 s = _mm_setr_ps(kLut.v[x->d[0] & 0x7F], kLut.v[x->d[1] & 0x7F], kLut.v[x->d[2] & 0x7F],
                                 kLut.v[x->d[3] & 0x7F]);
    ws = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(s));
}

// Pre-pack activations and scales per block: tb[ib * NT + t] so rows stream sequentially with aligned 512-bit loads.
// Stream each token linearly for hardware prefetch and convert both Q8_0 fp16 scales in a single vcvtph2ps.
template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int nb, TokBlk* tb) {
    const __m512i scale_idx = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    for (int t = 0; t < NT; ++t) {
        const block_q8_0* yt = y[t];
        for (int ib = 0; ib < nb; ++ib) {
            TokBlk& dst = tb[(size_t) ib * NT + t];
            const block_q8_0& b0 = yt[2 * ib];
            const block_q8_0& b1 = yt[2 * ib + 1];
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) b0.qs)),
                                       _mm256_loadu_si256((const __m256i*) b1.qs), 1);
            const uint32_t pair = (uint32_t) b0.d | ((uint32_t) b1.d << 16);
            const __m128 fs = _mm_cvtph_ps(_mm_cvtsi32_si128((int) pair));
            dst.d = _mm512_permutexvar_ps(scale_idx, _mm512_castps128_ps512(fs));
        }
    }
}

// R rows (each its own block pointer) against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM
// register (4 rows x <= 4 tokens, or 2 rows x <= 8 tokens) with bitwise-identical per-(row, token) block order.
// When PF is true, prefetches the next pass's R weight rows at the same block offset into L1.
template <int R, int NT, bool PF = false>
inline void rows_dot(const block_nvfp4* const* w, int nb, const TokBlk* tb, float (*res)[kMaxT],
                     const block_nvfp4* const* pf = nullptr) {
    static_assert(R * NT <= 16, "the accumulators fit the 32 ZMM registers with the decoded rows");
    if constexpr (!PF) (void) pf;
    const __m512i abs_vals = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kabs_fp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i lane = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        if constexpr (PF)
            for (int k = 0; k < R; ++k)
                _mm_prefetch((const char*) (pf[k] + ib) + sizeof(block_nvfp4) - 1, _MM_HINT_T0);
        __m512i aw[R];
        __mmask64 sm[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode(w[k] + ib, abs_vals, m4b, eight, lane, aw[k], sm[k], ws[k]);
        const TokBlk* tk = tb + (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = _mm512_load_si512(&tk[t].a);
            const __m512 d = _mm512_load_ps(&tk[t].d);
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, sm[k], zero, a);
                const __m512i p = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) res[k][t] = _mm512_reduce_add_ps(acc[k][t]);
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    const auto gate_row = [&](int i) { return (const block_nvfp4*) (blob + (size_t) i * gu_row); };
    const auto up_row = [&](int i) { return (const block_nvfp4*) (blob + up_off + (size_t) i * gu_row); };
    constexpr int R = NT <= 4 ? 4 : 2;
    float res[R][kMaxT];
    int r = r0;
    if constexpr (NT <= 4) {
        for (; r + 2 <= r1; r += 2) {
            const block_nvfp4* w[4] = {gate_row(r), up_row(r), gate_row(r + 1), up_row(r + 1)};
            const int p0 = r + 2 < r1 ? r + 2 : r1 - 1;
            const int p1 = r + 3 < r1 ? r + 3 : r1 - 1;
            const block_nvfp4* pf[4] = {gate_row(p0), up_row(p0), gate_row(p1), up_row(p1)};
            rows_dot<4, NT, true>(w, nb, tb, res, pf);
            for (int t = 0; t < NT; ++t) {
                ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
                ff[t][r + 1] = swiglu(glu, res[2][t] * sg, res[3][t] * su);
            }
        }
    }
    for (; r < r1; ++r) {
        const block_nvfp4* w[2] = {gate_row(r), up_row(r)};
        if constexpr (NT > 4) {
            const int p0 = r + 1 < r1 ? r + 1 : r1 - 1;
            const block_nvfp4* pf[2] = {gate_row(p0), up_row(p0)};
            rows_dot<2, NT, true>(w, nb, tb, res, pf);
        } else {
            rows_dot<2, NT>(w, nb, tb, res);
        }
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBlk* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    constexpr int R = NT <= 4 ? 4 : 2;
    const auto row = [&](int i) { return (const block_nvfp4*) (w0 + (size_t) i * row_bytes); };
    float res[R][kMaxT];
    int r = r0;
    for (; r + R <= r1; r += R) {
        const block_nvfp4* w[R];
        const block_nvfp4* pf[R];
        for (int k = 0; k < R; ++k) {
            w[k] = row(r + k);
            pf[k] = row(r + R + k < r1 ? r + R + k : r1 - 1);
        }
        rows_dot<R, NT, true>(w, nb, tb, res, pf);
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t] * sd;
    }
    for (; r + 2 <= r1; r += 2) {
        const block_nvfp4* w[2] = {row(r), row(r + 1)};
        rows_dot<2, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t] * sd;
            out[t][r + 1] = res[1][t] * sd;
        }
    }
    if (r < r1) {
        const block_nvfp4* w[1] = {row(r)};
        rows_dot<1, NT>(w, nb, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

}  // namespace

bool nvfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    if (r0 >= r1 || nt <= 0) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
