// Offline exactness and zero-allocation tests for tools/glm53/kt_trellis.h and tools/glm53/flash/f53q.cpp.
// Also provides `rowdigest <recs8.bin> <gt> <dt>` to match kt_cuda_harness.cu outputs byte for byte.
#define main f53q_driver_main
#include "f53q.cpp"
#undef main
#include "synth_rows.h"

#include <atomic>
#include <cmath>
#include <new>
#include <stdexcept>

static std::atomic<bool> counting{ false };
static std::atomic<long> allocs{ 0 };
extern "C" void * __real_malloc(size_t);
extern "C" void * __real_calloc(size_t, size_t);
extern "C" void * __real_realloc(void *, size_t);
extern "C" int __real_posix_memalign(void **, size_t, size_t);
extern "C" void * __real_aligned_alloc(size_t, size_t);
extern "C" void * __wrap_malloc(size_t n) { if (counting) allocs++; return __real_malloc(n); }
extern "C" void * __wrap_calloc(size_t a, size_t b) { if (counting) allocs++; return __real_calloc(a, b); }
extern "C" void * __wrap_realloc(void * p, size_t n) { if (counting) allocs++; return __real_realloc(p, n); }
extern "C" int __wrap_posix_memalign(void ** p, size_t a, size_t n) { if (counting) allocs++; return __real_posix_memalign(p, a, n); }
extern "C" void * __wrap_aligned_alloc(size_t a, size_t n) { if (counting) allocs++; return __real_aligned_alloc(a, n); }
void * operator new(size_t n) {
    if (counting) allocs++;
    void * p = __real_malloc(n);
    if (!p) throw std::bad_alloc();
    return p;
}
void * operator new(size_t n, std::align_val_t al) {
    if (counting) allocs++;
    const size_t a  = std::max(size_t(al), sizeof(void *));
    const size_t sz = std::max(a, ((n + a - 1) / a) * a);
    void * p = __real_aligned_alloc(a, sz);
    if (!p) throw std::bad_alloc();
    return p;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void * p) noexcept { free(p); }
void operator delete(void * p, size_t) noexcept { free(p); }
void operator delete(void * p, std::align_val_t) noexcept { free(p); }
void operator delete(void * p, size_t, std::align_val_t) noexcept { free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

static void req(bool ok, const char * msg) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

static inline uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint16_t encode_fp16_normal(int sign, int exp_unbiased, int mant10) {
    const int e = exp_unbiased + 15;
    return (uint16_t)(((sign & 1) << 15) | ((e & 31) << 10) | (mant10 & 1023));
}

static void fill_deterministic_y(int ncols, Q8 * q8, YM * ym, uint64_t seed) {
    const int nsub = ncols / 32;
    for (int s = 0; s < nsub; ++s) {
        const int e       = (s % 9) - 5; // 2^-5 .. 2^3 (exact normal FP16)
        const uint16_t hd = encode_fp16_normal(0, e, (s * 137) & 1023);
        q8[s].d           = hd;
        q8[s].s           = 0;
        ym[s].d           = kt_fp16_to_fp32(hd);
        ym[s].d8          = ym[s].d;
        int sum           = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = (i == 0 && (s % 11 == 0)) ? -128 : (int)((splitmix64(seed) % 255) - 127);
            q8[s].q[i]  = (int8_t)v;
            ym[s].q[i]  = (int8_t)v;
            sum        += v;
        }
        ym[s].s8 = half(tohalf(ym[s].d8 * float(sum)));
    }
}

static uint64_t fnv1a_bytes(uint64_t h, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) h = (h ^ (uint64_t)p[i]) * 1099511628211ULL;
    return h;
}

static void equal_bits(const float * a, const float * b, size_t n, const char * tag) {
    for (size_t i = 0; i < n; ++i) {
        if (bits(a[i]) != bits(b[i])) {
            fprintf(stderr, "FAIL %s [%zu]: got=0x%08x (%.9g) exp=0x%08x (%.9g)\n",
                    tag, i, bits(a[i]), a[i], bits(b[i]), b[i]);
            exit(2);
        }
    }
}

// Gate A: kt_trellis.h unit invariants (sizes, LCG unpack, IQ4_KT dual-bank, dequant consistency, hash sensitivity)
static void test_kt_header() {
    req(sizeof(kt_block_iq3) == 100, "kt_block_iq3 size");
    req(sizeof(kt_block_iq4) == 128, "kt_block_iq4 size");
    req(kt_block_bytes(KT_IQ3) == 100 && kt_block_bytes(KT_IQ4) == 128, "kt_block_bytes");
    req(kt_row_bytes(KT_IQ3, 4096) == 1604 && kt_row_bytes(KT_IQ3, 2048) == 804, "kt_row_bytes IQ3");
    req(kt_row_bytes(KT_IQ4, 4096) == 2052 && kt_row_bytes(KT_IQ4, 2048) == 1028, "kt_row_bytes IQ4");

    Layout l33, l34, l44;
    req(make_layout(154, 154, l33) && l33.rec == 9863168, "layout 154/154 record size");
    req(make_layout(154, 155, l34) && l34.rec == 10780672, "layout 154/155 record size");
    req(make_layout(155, 155, l44) && l44.rec == 12615680, "layout 155/155 record size");

    uint64_t seed = 0xa11ce55ULL;
    for (int ty : { KT_IQ3, KT_IQ4 }) {
        const size_t ncols = 512, rb = kt_row_bytes(ty, ncols);
        std::vector<uint8_t> row(rb);
        for (auto & b : row) b = (uint8_t)(splitmix64(seed) & 0xff);
        const float rd = 0.25f;
        memcpy(row.data(), &rd, 4);

        // Force both bank bits (0 and 1) and signed scales in IQ4_KT
        if (ty == KT_IQ4) {
            row[4 + 0] = (uint8_t)(((10 + 64) << 1) | 0u);  // positive scale, bank 0
            row[4 + 4] = (uint8_t)(((64 - 12) << 1) | 1u);  // negative scale, bank 1
        } else {
            row[4 + 0] = 0x53; // ls = 3 and ls = 5
        }

        std::vector<float> dq(ncols);
        kt_dequant_row_ref(ty, row.data(), ncols, dq.data());
        const float factor = (ty == KT_IQ3) ? (rd * KT_IQ3_FACTOR) : rd;
        for (size_t kb = 0; kb < ncols / 256; ++kb) {
            const uint8_t * blk = row.data() + 4 + kb * kt_block_bytes(ty);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                int8_t w[32];
                kt_unpack32(ty, blk, ib32, w);
                const float dl = factor * (float)kt_sub_scale(ty, blk, ib32);
                for (int i = 0; i < 32; ++i) {
                    req(bits(dq[kb * 256 + ib32 * 32 + i]) == bits(dl * (float)w[i]), "dequant consistency");
                }
            }
        }
        const uint64_t h0 = kt_fnv1a64_row(ty, row.data(), ncols);
        req(kt_fnv1a64_row_lut(&g_kt_lut, ty, row.data(), ncols) == h0, "kt_fnv1a64_row_lut match");
        std::vector<float> dq_lut(ncols);
        kt_dequant_row_lut(&g_kt_lut, ty, row.data(), ncols, dq_lut.data());
        equal_bits(dq_lut.data(), dq.data(), ncols, "kt_dequant_row_lut");
        for (size_t kb = 0; kb < ncols / 256; ++kb) {
            const uint8_t * blk = row.data() + 4 + kb * kt_block_bytes(ty);
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                int8_t w_ref[32], w_lut[32];
                kt_unpack32(ty, blk, ib32, w_ref);
                kt_unpack32_lut(&g_kt_lut, ty, blk, ib32, w_lut);
                req(memcmp(w_ref, w_lut, 32) == 0, "kt_unpack32_lut match");
            }
        }
        row[4 + 17] ^= 0x01;
        const uint64_t h1 = kt_fnv1a64_row(ty, row.data(), ncols);
        req(h0 != h1, "kt_fnv1a64_row sensitivity");
    }

    // Exhaustive verification of all 65,536 16-bit seeds in g_kt_lut and kt_iq3_sign4_swar.
    uint8_t iq3_blk[100];
    uint8_t iq4_blk[128];
    memset(iq3_blk, 0, sizeof(iq3_blk));
    memset(iq4_blk, 0, sizeof(iq4_blk));
    for (uint32_t u = 0; u < 65536u; ++u) {
        iq3_blk[4] = (uint8_t)(u & 0xffu);
        iq3_blk[5] = (uint8_t)((u >> 8) & 0xffu);
        int8_t w3[32];
        kt_iq3_unpack32(iq3_blk, 0, w3);
        uint64_t exp3 = 0;
        for (int s = 0; s < 8; ++s) {
            exp3 |= (uint64_t)(uint8_t)w3[s] << (8 * s);
        }
        req(g_kt_lut.iq3_mag[u] == exp3, "exhaustive iq3_mag LUT entry");

        const uint32_t bank = (u >> 15) & 1u;
        const uint32_t shw  = bank | ((10u + 64u) << 1) | (((u >> 12) & 7u) << 8);
        memcpy(iq4_blk, &shw, 4);
        iq4_blk[32] = (uint8_t)(u & 0xffu);
        iq4_blk[96] = (uint8_t)((u >> 8) & 0x0fu);
        int8_t w4[32];
        kt_iq4_unpack32(iq4_blk, 0, w4);
        uint32_t exp4 = 0;
        for (int k = 0; k < 4; ++k) {
            exp4 |= (uint32_t)(uint8_t)w4[k] << (8 * k);
        }
        req(g_kt_lut.iq4_s8[u] == exp4, "exhaustive iq4_s8 LUT entry");
    }
    const uint8_t mags[4] = { 0, 1, 63, 126 };
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        for (int mask = 0; mask < 16; ++mask) {
            uint8_t qhb[4] = { 0, 0, 0, 0 };
            int8_t exp[4];
            for (int i = 0; i < 4; ++i) {
                const int sbit = (mask >> i) & 1;
                qhb[i] = (uint8_t)(sbit << ib32);
                exp[i] = (int8_t)(sbit ? -(int)mags[i] : (int)mags[i]);
            }
            const uint32_t got = kt_iq3_sign4_swar(kt_ld32(mags), kt_ld32(qhb), ib32);
            req(memcmp(&got, exp, 4) == 0, "kt_iq3_sign4_swar edge cases");
        }
    }
    printf("Gate A (kt_trellis.h unit invariants): passed\n");
}

// Gate B: Row-kernel bit-exactness (0 differing bytes) across 154, 155, 12, 13, 14 at K=4096 and K=2048.
// Split cleanly into (B1) a clean 32-row matrix that must pass with ZERO redos in normal builds (verifying C=false
// unchecked SIMD kernels and SIMD mmq_piece directly against ref_row/ref_mmq_row), and (B2) isolated single-cause
// triggers for MXCSR UE (subnormal intermediate), NaN canonicalization, and raw-denormal FTZ.
static void test_row_kernels() {
    uint64_t seed = 0xdeadbeef1234ULL;
    struct Spec { bool gu; int ty; int ncols; };
    const Spec specs[] = {
        { true,  IQ3KT, 4096 },
        { true,  IQ4KT, 4096 },
        { false, IQ3KT, 2048 },
        { false, IQ4KT, 2048 },
        { true,  Q4K,   4096 },
        { true,  Q5K,   4096 },
        { false, Q5K,   2048 },
        { false, Q6K,   2048 },
        { true,  IQ2XS,  4096 },
        { true,  IQ3XXS, 4096 },
        { false, IQ3XXS, 2048 },
        { false, IQ4XS,  2048 },
    };

    long clean_redos = 0, edge_redos = 0;
    for (const auto & sp : specs) {
        const int nb      = sp.ncols / 256;
        const size_t rb   = row_bytes(sp.ty, nb);
        const int nrows   = 32;
        std::vector<uint8_t> mat((size_t)nrows * rb);
        for (auto & b : mat) b = (uint8_t)(splitmix64(seed) & 0xff);

        // B1: clean normal / zero / -0.0f scales (zero redos on normal fast path, verifying C=false and SIMD MMQ)
        for (int r = 0; r < nrows; ++r) {
            uint8_t * row = mat.data() + (size_t)r * rb;
            if (is_kt(sp.ty)) {
                float s = (r == 0) ? 0.0f : (r == 1) ? -0.0f : 0.01f * (float)((r % 9) + 1);
                memcpy(row, &s, 4);
            } else {
                const uint16_t d0 = encode_fp16_normal(0, (r % 5) - 3, 123);
                for (int b = 0; b < nb; ++b) {
                    uint8_t * blk = row + (size_t)b * kbytes(sp.ty);
                    const int d_off = (sp.ty == Q6K) ? 208 : 0;
                    const uint16_t val = (r == 0) ? 0x0000u : (r == 1) ? 0x8000u : d0;
                    memcpy(blk + d_off, &val, 2);
                    if (sp.ty != Q6K && !is_iq(sp.ty)) memcpy(blk + 2, &val, 2);   // dmin (the IQ types have only d)
                }
            }
        }

        // Build 16 tokens of Q8 + RowInput + YM (token 1 uses tiny FP16 scale 2^-14, still clean against >= 0.01)
        constexpr int NT = 16;
        std::vector<Q8> qv((size_t)NT * (sp.ncols / 32));
        std::vector<YM> ymv((size_t)NT * (sp.ncols / 32));
        std::vector<RowInput> riv(NT);
        const Q8 * qptrs[NT];
        const RowInput * rptrs[NT];
        const YM * ymptrs[NT];
        for (int t = 0; t < NT; ++t) {
            Q8 * q  = &qv[(size_t)t * (sp.ncols / 32)];
            YM * ym = &ymv[(size_t)t * (sp.ncols / 32)];
            fill_deterministic_y(sp.ncols, q, ym, seed ^ (uint64_t)(t * 313 + sp.ty));
            if (t == 1) {
                for (int s = 0; s < sp.ncols / 32; ++s) {
                    const uint16_t tiny = encode_fp16_normal(0, -14, 0);
                    q[s].d  = tiny;
                    ym[s].d = ym[s].d8 = kt_fp16_to_fp32(tiny);
                }
            }
            prepare(riv[t], q, nb);
            qptrs[t]  = q;
            rptrs[t]  = &riv[t];
            ymptrs[t] = ym;
        }

        for (bool moe : { false, true }) {
            std::vector<float> out_fast(nrows), out_clean(nrows), out_ref(nrows);
            const long rb0 = unchecked_redo.load();
            row_task(sp.gu, sp.ty, mat.data(), rb, nrows, rptrs[1], qptrs[1], moe, out_fast.data());
            const long d1 = unchecked_redo.load() - rb0;
#ifdef F53_FORCE_REDO
            req(d1 == 1, "B1 F53_FORCE_REDO must force redo in row_task");
#else
            if (!always_clean && !use_ref) req(d1 == 0, "B1 clean matrix triggered unexpected redo in row_task");
#endif
            clean_redos += d1;

            for (int i = 0; i < nrows; ++i) {
                out_clean[i] = sp.gu ? row_gu<true>(sp.ty, mat.data() + (size_t)i * rb, rptrs[1], moe)
                                     : row_dn<true>(sp.ty, mat.data() + (size_t)i * rb, rptrs[1], moe);
                out_ref[i]   = ref_row(sp.ty, mat.data() + (size_t)i * rb, nb, qptrs[1], moe ? 1 : 4);
            }
            equal_bits(out_fast.data(), out_ref.data(), nrows, "B1 row_task vs ref_row");
            equal_bits(out_clean.data(), out_ref.data(), nrows, "B1 clean vs ref_row");

            for (int nt : { 1, 2, 7, 15, 16 }) {
                std::vector<float> out_mt((size_t)nt * 32, -999.0f), out_mt_ref((size_t)nt * 32, -999.0f);
                const long rb_mt = unchecked_redo.load();
                row_task_mt(sp.gu, sp.ty, mat.data(), rb, nrows, rptrs, qptrs, nt, moe, out_mt.data());
                const long dmt = unchecked_redo.load() - rb_mt;
#ifdef F53_FORCE_REDO
                req(dmt == 1, "B1 F53_FORCE_REDO must force redo in row_task_mt");
#else
                if (!always_clean && !use_ref) req(dmt == 0, "B1 clean matrix triggered unexpected redo in row_task_mt");
#endif
                clean_redos += dmt;
                for (int t = 0; t < nt; ++t) {
                    for (int i = 0; i < nrows; ++i) {
                        out_mt_ref[t * 32 + i] = ref_row(sp.ty, mat.data() + (size_t)i * rb, nb, qptrs[t], moe ? 1 : 4);
                    }
                    equal_bits(out_mt.data() + t * 32, out_mt_ref.data() + t * 32, nrows, "B1 row_task_mt vs ref_row");
                }
            }
        }

        // B1 MMQ path: normal clean matrix -> 0 redos in normal builds, proving SIMD mmq_piece == ref_mmq_row (the IQ
        // types have no MMQ-order rows)
        for (int nt : { 1, 5, 8, 9, 16 }) {
            if (is_iq(sp.ty)) break;
            MmqIn min_buf[2];
            for (int v = 0; v < 2; ++v) {
                if (8 * v >= nt) break;
                const YM * tok[8];
                for (int l = 0; l < 8; ++l) tok[l] = (8 * v + l < nt) ? ymptrs[8 * v + l] : nullptr;
                mmq_build(min_buf[v], tok, sp.ncols / 32);
            }
            for (int mode = 0; mode < 2; ++mode) {
                const int mT = mode ? 64 : 16, mnch = mode ? 288 : 8;
                MmqPlan plans[16];
                for (int t = 0; t < nt; ++t) plans[t] = mmq_plan(mT, mnch, t % mnch, 0, 0, sp.gu ? F : D, nb);
                std::vector<float> out_mmq((size_t)nt * 32), out_mmq_ref((size_t)nt * 32);
                const long rb_q = unchecked_redo.load();
                row_task_mmq(sp.ty, mat.data(), rb, nrows, min_buf, nt, ymptrs, plans, out_mmq.data());
                const long dq = unchecked_redo.load() - rb_q;
#ifdef F53_FORCE_REDO
                req(dq == 1, "B1 F53_FORCE_REDO must force redo in row_task_mmq");
#else
                if (!always_clean && !use_ref) req(dq == 0, "B1 clean matrix triggered unexpected redo in row_task_mmq");
#endif
                clean_redos += dq;
                for (int t = 0; t < nt; ++t) {
                    for (int i = 0; i < nrows; ++i) {
                        out_mmq_ref[t * 32 + i] = ref_mmq_row(sp.ty, mat.data() + (size_t)i * rb, ymptrs[t], plans[t]);
                    }
                    equal_bits(out_mmq.data() + t * 32, out_mmq_ref.data() + t * 32, nrows, "B1 row_task_mmq vs ref_mmq_row");
                }
            }
        }

        // B1b KT d8-vs-d check: corrupting ym[s].d while preserving d8 must leave KT MMQ output identical (uses FP16 d8, not FP32 d).
        if (is_kt(sp.ty)) {
            std::vector<YM> y_skew(ymptrs[0], ymptrs[0] + sp.ncols / 32);
            for (auto & ys : y_skew) ys.d = ys.d8 * 1.125f;
            MmqIn in_skew{};
            const YM * tok[8] = { y_skew.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
            mmq_build(in_skew, tok, sp.ncols / 32);
            const YM * yp[1] = { y_skew.data() };
            const MmqPlan p_id{ 1, { 0 }, { nb } };
            float out_skew[32], out_ref[32];
            row_task_mmq(sp.ty, mat.data(), rb, nrows, &in_skew, 1, yp, &p_id, out_skew);
            for (int i = 0; i < nrows; ++i) {
                out_ref[i] = ref_mmq_row(sp.ty, mat.data() + (size_t)i * rb, ymptrs[0], p_id);
            }
            equal_bits(out_skew, out_ref, nrows, "B1b KT MMQ uses FP16 d8 not FP32 d");
        }

        // B2: Isolated single-cause edge triggers on KT types (4-row MR batch)
        if (is_kt(sp.ty)) {
            std::vector<uint8_t> edge((size_t)MR * rb);
            memcpy(edge.data(), mat.data(), (size_t)MR * rb);
            MmqIn edge_in;
            const YM * etok[8] = { ymptrs[1], nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
            mmq_build(edge_in, etok, sp.ncols / 32);
            const MmqPlan eplan = mmq_plan(16, 8, 0, 0, 0, sp.gu ? F : D, nb);

            // (i) Subnormal intermediate only (UE): row 0 = 1e-35f against token 1 (2^-14), no NaN anywhere
            float s_sub = 1e-35f;
            memcpy(edge.data(), &s_sub, 4);
            for (bool moe : { false, true }) {
                float out_e[MR], ref_e[MR];
                const long re0 = unchecked_redo.load();
                row_task(sp.gu, sp.ty, edge.data(), rb, MR, rptrs[1], qptrs[1], moe, out_e);
                if (!always_clean && !use_ref) req(unchecked_redo.load() == re0 + 1, "B2 subnormal UE did not trigger redo");
                edge_redos += unchecked_redo.load() - re0;
                for (int i = 0; i < MR; ++i) ref_e[i] = ref_row(sp.ty, edge.data() + (size_t)i * rb, nb, qptrs[1], moe ? 1 : 4);
                equal_bits(out_e, ref_e, MR, "B2 subnormal row_task");
            }
            {
                float out_em[32], ref_em[MR];
                const long re0 = unchecked_redo.load();
                row_task_mmq(sp.ty, edge.data(), rb, MR, &edge_in, 1, &ymptrs[1], &eplan, out_em);
                if (!always_clean && !use_ref) req(unchecked_redo.load() == re0 + 1, "B2 subnormal UE MMQ did not trigger redo");
                edge_redos += unchecked_redo.load() - re0;
                for (int i = 0; i < MR; ++i) ref_em[i] = ref_mmq_row(sp.ty, edge.data() + (size_t)i * rb, ymptrs[1], eplan);
                equal_bits(out_em, ref_em, MR, "B2 subnormal MMQ");
            }

            // (ii) Raw denormal row_d (1e-40f): kt_row_scale FTZs it to +0.0f before FP ops (0 UE/DE on normal y.d)
            float s_den = 1e-40f;
            memcpy(edge.data(), &s_den, 4);
            for (bool moe : { false, true }) {
                float out_e[MR], ref_e[MR];
                row_task(sp.gu, sp.ty, edge.data(), rb, MR, rptrs[1], qptrs[1], moe, out_e);
                for (int i = 0; i < MR; ++i) ref_e[i] = ref_row(sp.ty, edge.data() + (size_t)i * rb, nb, qptrs[1], moe ? 1 : 4);
                equal_bits(out_e, ref_e, MR, "B2 raw denormal row_d");
            }

            // (iii) Non-canonical qNaN scale (0x7fc04321): must trigger redo and canonicalize to 0x7fffffff
            const uint32_t qn = 0x7fc04321u;
            memcpy(edge.data(), &qn, 4);
            for (bool moe : { false, true }) {
                float out_e[MR], ref_e[MR];
                const long re0 = unchecked_redo.load();
                row_task(sp.gu, sp.ty, edge.data(), rb, MR, rptrs[1], qptrs[1], moe, out_e);
                if (!always_clean && !use_ref) req(unchecked_redo.load() == re0 + 1, "B2 qNaN did not trigger redo");
                edge_redos += unchecked_redo.load() - re0;
                for (int i = 0; i < MR; ++i) ref_e[i] = ref_row(sp.ty, edge.data() + (size_t)i * rb, nb, qptrs[1], moe ? 1 : 4);
                req(bits(out_e[0]) == 0x7fffffffu, "B2 qNaN canonicalized");
                equal_bits(out_e, ref_e, MR, "B2 qNaN row_task");
            }
            {
                float out_em[32], ref_em[MR];
                const long re0 = unchecked_redo.load();
                row_task_mmq(sp.ty, edge.data(), rb, MR, &edge_in, 1, &ymptrs[1], &eplan, out_em);
                if (!always_clean && !use_ref) req(unchecked_redo.load() == re0 + 1, "B2 qNaN MMQ did not trigger redo");
                edge_redos += unchecked_redo.load() - re0;
                for (int i = 0; i < MR; ++i) ref_em[i] = ref_mmq_row(sp.ty, edge.data() + (size_t)i * rb, ymptrs[1], eplan);
                req(bits(out_em[0]) == 0x7fffffffu, "B2 qNaN MMQ canonicalized");
                equal_bits(out_em, ref_em, MR, "B2 qNaN MMQ");
            }
        }
    }
    printf("Gate B (KT, K & IQ clean SIMD/MMQ + isolated edge triggers): passed (clean_redos=%ld, edge_redos=%ld)\n",
           clean_redos, edge_redos);
}

// Gate C: Offline full 3-matrix Pool end-to-end exactness + zero steady-state allocations
static void test_offline_pool() {
    // Deterministic 32 MiB MUFU rcp table (exact IEEE 1/x); read-only zero-page anonymous maps with MAP_NORESERVE
    // stand in for ex2p/ex2n cleanly in offline CI without requiring the 2 GiB binary files (e = +0.0f -> silu = g*u).
    std::vector<uint32_t> rcp_tbl(1u << 23);
    for (uint32_t m = 0; m < (1u << 23); ++m) {
        const uint32_t u = 0x3f800000u | m;
        float x; memcpy(&x, &u, 4);
        const float r = 1.0f / x;
        uint32_t ru; memcpy(&ru, &r, 4);
        rcp_tbl[m] = ru;
    }
    const size_t ex2p_sz = size_t(31) << 25, ex2n_sz = size_t(33) << 25;
    void * ex2p_map = mmap(nullptr, ex2p_sz, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    void * ex2n_map = mmap(nullptr, ex2n_sz, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    req(ex2p_map != MAP_FAILED && ex2n_map != MAP_FAILED, "mmap zero ex2p/ex2n");
    mufu_tables mt{};
    mt.rcp  = rcp_tbl.data();
    mt.ex2p = (const uint32_t *)ex2p_map;
    mt.ex2n = (const uint32_t *)ex2n_map;

    Pool * pool = pool_create(mt, { -1, -1, -1 }, 200);
    uint64_t seed = 0xcafebabe053ULL;

    for (auto [gt, dt] : std::vector<std::pair<int, int>>{ { IQ3KT, IQ3KT }, { IQ3KT, IQ4KT }, { IQ4KT, IQ4KT },
                                                           { IQ2XS, IQ3XXS }, { IQ2XS, IQ4XS }, { IQ3XXS, IQ4XS } }) {
        Layout L{};
        req(make_layout(gt, dt, L), "make_layout KT / IQ");
        constexpr int NREC = 4;
        std::vector<uint8_t> recs((size_t)NREC * L.rec);
        for (size_t i = 0; i < recs.size(); i += 8) {
            uint64_t r = splitmix64(seed);
            memcpy(recs.data() + i, &r, std::min<size_t>(8, recs.size() - i));
        }
        const size_t rbg = row_bytes(L.gt, NBG), rbd = row_bytes(L.dt, NBD);
        for (int e = 0; e < NREC && is_iq(gt); ++e) {   // IQ: every block's fp16 d a normal 2^-9 .. 2^-6 (gate/up), 2^-4 .. 2^-1 (down)
            uint8_t * base = recs.data() + (size_t)e * L.rec;
            for (size_t o = 0; o < 2 * L.gsz; o += kbytes(gt)) { const uint16_t h = encode_fp16_normal(0, -6 - int(o / kbytes(gt) % 4), 77); memcpy(base + o, &h, 2); }
            for (size_t o = 0; o < L.dsz; o += kbytes(dt)) { const uint16_t h = encode_fp16_normal(0, -1 - int(o / kbytes(dt) % 4), 77); memcpy(base + 2 * L.gsz + o, &h, 2); }
        }
        for (int e = 0; e < NREC && !is_iq(gt); ++e) {
            uint8_t * base = recs.data() + (size_t)e * L.rec;
            for (int i = 0; i < F; ++i) {
                const float gscale = 0.002f * (float)(1 + (i % 5));
                const float uscale = 0.002f * (float)(1 + (i % 5));
                memcpy(base + (size_t)i * rbg, &gscale, 4);
                memcpy(base + L.gsz + (size_t)i * rbg, &uscale, 4);
            }
            for (int i = 0; i < D; ++i) {
                const float dscale = 0.05f * (float)(1 + (i % 5));
                memcpy(base + 2 * L.gsz + (size_t)i * rbd, &dscale, 4);
            }
        }

        constexpr int T = 18; // crosses TT = 16 decode-once group boundary
        std::vector<float> x((size_t)T * D);
        for (int i = 0; i < T * D; ++i) x[i] = float((int)(splitmix64(seed) % 2001) - 1000) * 0.01f;

        std::vector<Pair> pr_grouped, pr_shuffled;
        for (int r = 0; r < NREC; ++r) {
            for (int t = 0; t < T; ++t) {
                if ((r + t) % 3 == 0) continue;
                pr_grouped.push_back({ recs.data() + (size_t)r * L.rec, &L, t, nullptr, r, 0 });
            }
        }
        pr_shuffled = pr_grouped;
        for (size_t i = pr_shuffled.size() - 1; i > 0; --i) std::swap(pr_shuffled[i], pr_shuffled[splitmix64(seed) % (i + 1)]);
        const size_t np = pr_grouped.size();
        std::vector<float> out_mt_grp(np * D), out_mt_shuf(np * D), out_single(np * D);

        // Warm once to grow Pool vectors, then test zero steady-state allocations
        for (size_t i = 0; i < np; ++i) {
            pr_grouped[i].out  = out_mt_grp.data() + i * D;
            pr_shuffled[i].out = out_mt_shuf.data() + i * D;
        }
        pool->moe = true; pool->mmq = false;
        pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
        pool_run_mt(pool, x.data(), T, pr_shuffled.data(), (int)np);

        for (size_t i = 0; i < np; ++i) {
            Pair p = pr_grouped[i];
            p.tok  = 0;
            p.out  = out_single.data() + i * D;
            pool_run(pool, x.data() + (size_t)pr_grouped[i].tok * D, 1, &p, 1);
        }
        equal_bits(out_mt_grp.data(), out_single.data(), np * D, "pool_run_mt vs pool_run");

        // Compare shuffled pairs against single-token order
        for (size_t i = 0; i < np; ++i) {
            bool found = false;
            for (size_t j = 0; j < np; ++j) {
                if (pr_shuffled[i].rec == pr_grouped[j].rec && pr_shuffled[i].tok == pr_grouped[j].tok) {
                    equal_bits(out_mt_shuf.data() + i * D, out_single.data() + j * D, D, "shuffled vs single");
                    found = true;
                    break;
                }
            }
            req(found, "pair map");
        }

        // Ensure outputs are genuinely non-zero (zero-mapped ex2p/ex2n return ex2=0 -> silu = g*u; closed-form |g*log2e| < 2^-25 returns ex2=1 -> 0.5*g*u)
        bool any_nonzero = false;
        for (float v : out_single) any_nonzero |= (v != 0.0f);
        req(any_nonzero, "offline pool non-zero outputs");

        if (!has_mmq(L)) {   // IQ: no MMQ order; the allocation audit on the single- and multi-token paths
            allocs = 0;
            counting = true;
            {
                Pair p1 = pr_grouped[0];
                p1.tok  = 0;
                p1.out  = out_single.data();
                pool_run(pool, x.data(), 1, &p1, 1);
                pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
            }
            counting = false;
            req(allocs.load() == 0, "steady-state pool allocations == 0 (IQ)");
            continue;
        }

        // Warm MMQ pool_run_mt with dedicated buffers and compare grouped vs shuffled
        std::vector<float> out_mmq_grp(np * D), out_mmq_shuf(np * D);
        for (size_t i = 0; i < np; ++i) pr_grouped[i].out = out_mmq_grp.data() + i * D;
        for (size_t i = 0; i < np; ++i) pr_shuffled[i].out = out_mmq_shuf.data() + i * D;
        pool->mmq = true; pool->mmq_T = T; pool->mmq_nch = NREC;
        pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
        pool_run_mt(pool, x.data(), T, pr_shuffled.data(), (int)np);
        for (size_t i = 0; i < np; ++i) {
            for (size_t j = 0; j < np; ++j) {
                if (pr_shuffled[i].rec == pr_grouped[j].rec && pr_shuffled[i].tok == pr_grouped[j].tok) {
                    equal_bits(out_mmq_shuf.data() + i * D, out_mmq_grp.data() + j * D, D, "mmq grouped vs shuffled");
                    break;
                }
            }
        }
        pool->mmq = false;

        // Exactness of KT MUL_MAT_ID (`mmq_id = true`, matching kt_cuda_mmq_moe_kernel: quant -> FP16 d8 -> swiglu_clamp_unary -> quant -> FP16 d8)
        std::vector<float> out_mmq_id(np * D), out_mmq_id_ref(np * D);
        for (size_t i = 0; i < np; ++i) pr_grouped[i].out = out_mmq_id.data() + i * D;
        pool->mmq = true; pool->mmq_id = true; pool->mmq_T = 1; pool->mmq_nch = NREC;
        pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
        pool->mmq = false;
        pool->mmq_id = false;
        for (size_t i = 0; i < np; ++i) {
            const float * xt = x.data() + (size_t)pr_grouped[i].tok * D;
            std::vector<YM> yx(D / 32), yh(F / 32);
            for (int b = 0; b < D / 32; ++b) quant_kt_mmq(xt + 32 * b, yx[b], mt);
            std::vector<float> h(F);
            for (int r = 0; r < F; ++r) {
                const float g = ref_mmq_piece(L.gt, pr_grouped[i].rec + (size_t)r * rbg, yx.data(), 0, NBG);
                const float u = ref_mmq_piece(L.gt, pr_grouped[i].rec + L.gsz + (size_t)r * rbg, yx.data(), 0, NBG);
                h[r] = swiglu_clamp_unary(g, u, mt);
            }
            for (int b = 0; b < F / 32; ++b) quant_kt_mmq(h.data() + 32 * b, yh[b], mt);
            for (int r = 0; r < D; ++r) {
                out_mmq_id_ref[i * D + r] = ref_mmq_piece(L.dt, pr_grouped[i].rec + 2 * L.gsz + (size_t)r * rbd, yh.data(), 0, NBD);
            }
        }
        equal_bits(out_mmq_id.data(), out_mmq_id_ref.data(), np * D, "offline pool mmq_id KT exact vs scalar ref");

        // Allocation-free hot-path audit on single-token + multi-token (grouped pairs)
        allocs = 0;
        counting = true;
        {
            Pair p1 = pr_grouped[0];
            p1.tok  = 0;
            p1.out  = out_single.data();
            pool_run(pool, x.data(), 1, &p1, 1);
            pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
            pool->mmq = true;
            pool->mmq_id = true;
            pool_run_mt(pool, x.data(), T, pr_grouped.data(), (int)np);
            pool->mmq_id = false;
            pool->mmq = false;
        }
        counting = false;
        req(allocs.load() == 0, "steady-state pool allocations == 0");
    }

    pool->stop = true;
    pool->epoch.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, reinterpret_cast<int *>(&pool->epoch), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    for (auto & th : pool->threads) th.join();
    delete pool;
    munmap(ex2p_map, ex2p_sz);
    munmap(ex2n_map, ex2n_sz);
    printf("Gate C (offline 3-matrix Pool exactness + 0 allocs): passed\n");
}

// Gate D: Match kt_cuda_harness rowdigest bit for bit on real 8-expert record files
static int cmd_rowdigest(const char * recs_path, int gt, int dt) {
    Layout L{};
    if (!make_layout(gt, dt, L) || !is_kt(gt) || !is_kt(dt)) {
        fprintf(stderr, "rowdigest requires KT types 154/155\n");
        return 1;
    }
    size_t nr = 0;
    uint8_t * R = read_file(recs_path, nr);
    const int NE = 8;
    if (nr != (size_t)NE * L.rec) {
        fprintf(stderr, "recs8 size %zu != expected %zu\n", nr, (size_t)NE * L.rec);
        free(R);
        return 1;
    }

    std::vector<Q8> q8d(D / 32), q8f(F / 32);
    std::vector<YM> ymd(D / 32), ymf(F / 32);
    fill_deterministic_y(D, q8d.data(), ymd.data(), 0x1122334455667788ULL);
    fill_deterministic_y(F, q8f.data(), ymf.data(), 0x8877665544332211ULL);

    RowInput rid{}, rif{};
    prepare(rid, q8d.data(), NBG);
    prepare(rif, q8f.data(), NBD);
    MmqIn mind{}, minf{};
    const YM * tokd[8] = { ymd.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    const YM * tokf[8] = { ymf.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
    mmq_build(mind, tokd, D / 32);
    mmq_build(minf, tokf, F / 32);

    const size_t rbg = row_bytes(gt, NBG), rbd = row_bytes(dt, NBD);
    uint64_t digest = 14695981039346656037ULL;

    auto run_matrix = [&](bool gu, int ty, const uint8_t * mat, size_t rb, int nrows, const RowInput & ri, const Q8 * q, const MmqIn & mi, const YM * ym, int e) {
        const int ncols = gu ? D : F, nb = gu ? NBG : NBD;
        std::vector<float> out(nrows), ref(nrows);
        for (bool moe : { false, true }) {
            row_task(gu, ty, mat, rb, nrows, &ri, q, moe, out.data());
            for (int r = 0; r < nrows; ++r) ref[r] = ref_row(ty, mat + (size_t)r * rb, nb, q, moe ? 1 : 4);
            equal_bits(out.data(), ref.data(), nrows, "rowdigest mmvq");
            digest = fnv1a_bytes(digest, out.data(), (size_t)nrows * 4);
        }
        const YM * ymp[1] = { ym };
        for (int start = 0; start < nrows; start += 32) {
            const MmqPlan plan = mmq_plan(16, 8, e, start / 128, 0, nrows, ncols / 256);
            row_task_mmq(ty, mat + (size_t)start * rb, rb, 32, &mi, 1, ymp, &plan, out.data() + start);
            for (int i = 0; i < 32; ++i) ref[start + i] = ref_mmq_row(ty, mat + (size_t)(start + i) * rb, ym, plan);
        }
        equal_bits(out.data(), ref.data(), nrows, "rowdigest mmq");
        digest = fnv1a_bytes(digest, out.data(), (size_t)nrows * 4);
    };

    for (int e = 0; e < NE; ++e) {
        const uint8_t * base = R + (size_t)e * L.rec;
        run_matrix(true,  gt, base,           rbg, F, rid, q8d.data(), mind, ymd.data(), e);
        run_matrix(true,  gt, base + L.gsz,   rbg, F, rid, q8d.data(), mind, ymd.data(), e);
        run_matrix(false, dt, base + 2 * L.gsz, rbd, D, rif, q8f.data(), minf, ymf.data(), e);
    }
    printf("f53q test_kt rowdigest %d/%d: digest=0x%016llx\n", gt, dt, (unsigned long long)digest);
    free(R);
    return 0;
}

// Gate E: the IQ rows (UD-Q2_K_XL) against the GB10. `flashrow synth <gt> <dt> <T> 6` ran the production ggml CUDA
// kernels (fork main 189831ec; the one-warp MoE kernel under GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1, the
// four-warp kernel under GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1) on synth_rows.h's records and activations
// and printed these digests of every gate, up and down row; f53q's rows (fast, then the cleaned redo) must give the
// same bytes. The activations quantise exactly (d a power of two), so no MUFU table is involved.
static void test_synth_digest() {
    struct Golden { int gt, dt, T; bool moe, clean; uint64_t g, u, d; };   // clean: also the cleaned rows (the redo path)
    static const Golden gold[] = {
        { IQ2XS,  IQ3XXS, 1, true,  true,  0xbdaa93867c80080dULL, 0xd1c11214ccf8e59bULL, 0x80ee9df13e206a24ULL },
        { IQ2XS,  IQ3XXS, 4, true,  false, 0xf8a42fa1f0cbbea2ULL, 0x900df075bb01da6dULL, 0xa6194e2579e18a62ULL },
        { IQ2XS,  IQ3XXS, 1, false, false, 0xec200da9a1eb41baULL, 0xb87a9d6f10d20284ULL, 0x1ed21afcfeb50422ULL },
        { IQ2XS,  IQ3XXS, 4, false, false, 0x597cd021a334a00aULL, 0x7af8cfe4039f63f5ULL, 0x4465bd3fcdc34824ULL },
        { IQ3XXS, IQ4XS,  1, true,  true,  0x75a5beb3b946be4cULL, 0x34f9dfb6346e4e07ULL, 0x0bc87f87b04cdfa3ULL },
        { IQ3XXS, IQ4XS,  4, true,  false, 0x2e566c325dc93594ULL, 0xa5cb1ca05e96265aULL, 0xc8e0c59ad7cbb6c4ULL },
        { IQ3XXS, IQ4XS,  1, false, false, 0xacb60c9ca49ad832ULL, 0x2fc9ab9e7996891aULL, 0x463d2d1cc1b4f3faULL },
        { IQ3XXS, IQ4XS,  4, false, false, 0x85ed6f8f603f5f5cULL, 0x2feee7589b43d039ULL, 0x14eeca5e480466afULL },
        { IQ2XS,  IQ4XS,  1, true,  true,  0x3ed66d9834b97125ULL, 0x5b1f611fb45ea244ULL, 0x80f451ef39fa1ed0ULL },
        { IQ2XS,  IQ4XS,  4, true,  false, 0xf1eb00fcf3af77e8ULL, 0xa3db4a82102b0382ULL, 0x1c71789dac0b4ddfULL },
        { IQ2XS,  IQ4XS,  1, false, false, 0xe6f445e7156260feULL, 0xe4cf9870d5d22a8cULL, 0xdc3a950ca2a3c745ULL },
        { IQ2XS,  IQ4XS,  4, false, false, 0x24d25877d7e56696ULL, 0x91b4110b0cef280bULL, 0xb867cf7e8feb529cULL },
    };
    std::vector<uint32_t> rcp_tbl(1u << 23);   // exact 1/x: quant() takes its closed form here (d a power of two)
    for (uint32_t m = 0; m < (1u << 23); ++m) { const float r = 1.0f / value(0x3f800000u | m); rcp_tbl[m] = bits(r); }
    mufu_tables mt{};
    mt.rcp = rcp_tbl.data();
    std::vector<RowInput> rin(2);
    std::vector<uint8_t> recs;
    for (const Golden & G : gold) {
        Layout L{};
        req(make_layout(G.gt, G.dt, L) && L.rec == synth::record_bytes(G.gt, G.dt), "Gate E layout");
        recs.resize(8 * L.rec);
        synth::records(G.gt, G.dt, recs.data(), synth::SEED ^ (uint64_t(G.gt) << 8) ^ uint64_t(G.dt));
        const size_t rbg = row_bytes(G.gt, NBG), rbd = row_bytes(G.dt, NBD);
        for (bool clean : { false, true }) {
            if (clean && !G.clean) break;
            uint64_t s = synth::SEED, hg = synth::FNV0, hu = synth::FNV0, hd = synth::FNV0;
            std::vector<float> x((size_t)G.T * D), xh((size_t)G.T * 8 * F), go((size_t)G.T * 8 * F), uo((size_t)G.T * 8 * F), dout((size_t)G.T * 8 * D);
            std::vector<int32_t> ids((size_t)G.T * 8);
            Q8 qx[D / 32], qh[F / 32];
            for (int c = 0; c < 6; ++c) {
                synth::acts(x.data(), G.T * D, s);
                for (int t = 0; t < G.T; ++t) synth::perm8(&ids[(size_t)t * 8], s);
                synth::acts(xh.data(), G.T * 8 * F, s);
                for (int t = 0; t < G.T; ++t) {
                    for (int b = 0; b < D / 32; ++b) { quant(x.data() + (size_t)t * D + 32 * b, qx[b], mt); req((qx[b].d & 0x3ff) == 0, "Gate E exact quantisation"); }
                    prepare(rin[0], qx, NBG);
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t * rec = recs.data() + (size_t)ids[t * 8 + k] * L.rec;
                        float * g = go.data() + ((size_t)t * 8 + k) * F, * u = uo.data() + ((size_t)t * 8 + k) * F;
                        if (clean) for (int i = 0; i < F; ++i) { g[i] = row_gu<true>(G.gt, rec + i * rbg, &rin[0], G.moe); u[i] = row_gu<true>(G.gt, rec + L.gsz + i * rbg, &rin[0], G.moe); }
                        else { row_task(true, G.gt, rec, rbg, F, &rin[0], qx, G.moe, g); row_task(true, G.gt, rec + L.gsz, rbg, F, &rin[0], qx, G.moe, u); }
                        for (int b = 0; b < F / 32; ++b) quant(xh.data() + ((size_t)t * 8 + k) * F + 32 * b, qh[b], mt);
                        prepare(rin[1], qh, NBD);
                        float * o = dout.data() + ((size_t)t * 8 + k) * D;
                        if (clean) for (int i = 0; i < D; ++i) o[i] = row_dn<true>(G.dt, rec + 2 * L.gsz + i * rbd, &rin[1], G.moe);
                        else row_task(false, G.dt, rec + 2 * L.gsz, rbd, D, &rin[1], qh, G.moe, o);
                    }
                }
                hg = synth::fnv1a(hg, go.data(), go.size() * 4);
                hu = synth::fnv1a(hu, uo.data(), uo.size() * 4);
                hd = synth::fnv1a(hd, dout.data(), dout.size() * 4);
            }
            if (hg != G.g || hu != G.u || hd != G.d) {
                fprintf(stderr, "FAIL Gate E %d/%d T=%d %s %s: gate 0x%016llx up 0x%016llx down 0x%016llx, GB10 0x%016llx 0x%016llx 0x%016llx\n", G.gt, G.dt, G.T,
                        G.moe ? "moe" : "4w", clean ? "cleaned" : "fast", (unsigned long long)hg, (unsigned long long)hu, (unsigned long long)hd,
                        (unsigned long long)G.g, (unsigned long long)G.u, (unsigned long long)G.d);
                exit(2);
            }
        }
        printf("Gate E %d/%d T=%d %s order: gate, up and down rows equal the GB10's (%s)\n", G.gt, G.dt, G.T, G.moe ? "one-warp MoE" : "four-warp",
               G.clean ? "fast and cleaned" : "fast");
    }
    printf("Gate E (IQ rows against GB10 digests): passed\n");
}

int main(int argc, char ** argv) {
    if (argc >= 5 && strcmp(argv[1], "rowdigest") == 0) {
        return cmd_rowdigest(argv[2], atoi(argv[3]), atoi(argv[4]));
    }
    test_kt_header();
    test_row_kernels();
    test_synth_digest();
    test_offline_pool();
    printf("ALL test_kt GATES PASSED\n");
    return 0;
}
