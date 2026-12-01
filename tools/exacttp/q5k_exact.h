// Portable exact arithmetic of the GB10's CUDA Q5_K GEMV (mul_mat_vec_q<Q5_K,1,false,false,false>, 4 warps) and of
// quantize_q8_1, as specified in SPEC-q5k.md. Scalar, no platform intrinsics, every float op explicit.
// Compile with -ffp-contract=off and without -ffast-math.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

namespace q5k {

inline uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
inline float value(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// --- fp32 with FTZ (NVIDIA .FTZ: denormal inputs read as signed zero, denormal results written as signed zero), NaN canonical
inline float ftz(float x) {
    uint32_t u = bits(x);
    if ((u & 0x7f800000u) == 0) return value(u & 0x80000000u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return value(0x7fffffffu);
    return x;
}
inline float fadd(float a, float b) { return ftz(ftz(a) + ftz(b)); }
inline float fmul(float a, float b) { return ftz(ftz(a) * ftz(b)); }
inline float ffma(float a, float b, float c) { return ftz(std::fma(ftz(a), ftz(b), ftz(c))); }

// --- binary16 <-> binary32, explicit (no dependence on compiler _Float16 support or FP16 denormal modes)
inline float half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return value(sign | 0x7f800000u | (m << 13));
    if (e) return value(sign | ((e + 112) << 23) | (m << 13));
    if (!m) return value(sign);
    uint32_t exp = 113;
    while (!(m & 1024)) { m <<= 1; --exp; }
    return value(sign | (exp << 23) | ((m & 1023) << 13));
}
// round to nearest even, F2FP.F16.F32.PACK_AB (no FTZ on the input; half subnormals produced; overflow -> inf)
inline uint16_t float_to_half(float x) {
    uint32_t u = bits(x), a = u & 0x7fffffffu, sign = (u >> 16) & 0x8000;
    if (a >= 0x7f800000u) return uint16_t(sign | 0x7c00 | (a > 0x7f800000u ? (((a >> 13) & 1023) | 512) : 0));
    if (a >= 0x477ff000u) return uint16_t(sign | 0x7c00);      // >= 65520 rounds to inf
    if (a < 0x33000000u) return uint16_t(sign);                 // < 2^-25: rounds to 0
    if (a < 0x38800000u) {                                      // half subnormal
        unsigned shift = 126 - (a >> 23), m = (a & 0x7fffff) | 0x800000;
        unsigned n = m >> shift, rem = m & ((1u << shift) - 1), tie = 1u << (shift - 1);
        return uint16_t(sign | (n + (rem > tie || (rem == tie && (n & 1)))));
    }
    unsigned n = (a - 0x38000000u) >> 13, rem = a & 8191;
    return uint16_t(sign | (n + (rem > 4096 || (rem == 4096 && (n & 1)))));
}

// --- MUFU.RCP from the GB10 table (rcp.bin: 2^23 uint32 entries, MUFU.RCP(1.m) for mantissa m)
struct RcpTable { std::vector<uint32_t> t; bool ok = false; };
inline bool load_rcp(RcpTable & T, const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb"); if (!f) return false;
    T.t.resize(1u << 23);
    size_t n = fread(T.t.data(), 4, T.t.size(), f); fclose(f);
    T.ok = n == T.t.size(); return T.ok;
}
inline float mufu_rcp(const RcpTable & T, float x) {
    uint32_t u = bits(x), s = u & 0x80000000u, E = (u >> 23) & 255u, m = u & 0x7fffffu;
    if (E == 255u) return value(m ? 0x7fffffffu : s);
    if (E == 0u) return value(s | 0x7f800000u);
    if (!m) return value(s | (E < 254 ? (254 - E) << 23 : 0));   // exact power of two: closed form (also what the table holds)
    const uint32_t t = T.t[m];
    const int e = (int) ((t >> 23) & 255u) + 127 - (int) E;
    if (e < 1) return value(s);
    return value(s | ((uint32_t) e << 23) | (t & 0x7fffffu));
}

// --- roundf then F2I.TRUNC with saturation, low byte stored (quantize_q8_1: FADD.FTZ.RZ(v, copysign(0.5,v)); FRND.TRUNC; F2I)
inline int32_t round_away_to_int(float v) {
    uint32_t u = bits(v), a = u & 0x7fffffffu; int e = int(a >> 23) - 127;
    if (a > 0x7f800000u) return 0;
    if (e >= 31) return (u >> 31) ? INT32_MIN : INT32_MAX;
    if (e < -1) return 0;
    uint32_t m = (a & 0x7fffff) | 0x800000, n;
    if (e >= 23) n = m << (e - 23);
    else { int s = 23 - e; n = (m >> s) + ((m & ((1u << s) - 1)) >= (1u << (s - 1))); }
    return (u >> 31) ? -int32_t(n) : int32_t(n);
}

// --- q8_1 block: 32 int8 + half d + half s (s = fp32 sum of the 32 inputs, rounded to half)
struct Q8_1 { int8_t qs[32]; uint16_t d, s; };
static_assert(sizeof(Q8_1) == 36, "q8_1 layout");

// quantize_q8_1, SPEC-q5k.md section 2. One block of 32 floats.
inline void quantize_block(const float * x, Q8_1 & q, const RcpTable & T) {
    float a[32], s[32];
    for (int i = 0; i < 32; i++) { a[i] = fadd(value(bits(x[i]) & 0x7fffffffu), -0.0f); s[i] = x[i]; }   // FADD.FTZ |x|, -0
    for (int off = 16; off; off >>= 1)                       // butterfly (xor off); every lane ends equal to this tree
        for (int i = 0; i < off; i++) { a[i] = a[i] > a[i + off] ? a[i] : a[i + off]; s[i] = fadd(s[i], s[i + off]); }
    const float amax = a[0], sum = s[0];
    const float d = fmul(amax, value(0x3c010204u));          // amax * (1/127)  (fast-math division)
    if (amax != 0.0f) {
        const float r = mufu_rcp(T, d);
        for (int i = 0; i < 32; i++) q.qs[i] = int8_t(uint8_t(round_away_to_int(fmul(r, x[i]))));
    } else {
        for (int i = 0; i < 32; i++) q.qs[i] = 0;
    }
    q.d = float_to_half(d); q.s = float_to_half(sum);
}
inline void quantize_row(const float * x, int64_t k, std::vector<Q8_1> & y, const RcpTable & T) {
    y.resize(k / 32);
    for (int64_t b = 0; b < k / 32; b++) quantize_block(x + 32 * b, y[b], T);
}

// --- Q5_K block (ggml): half d, half dmin, scales[12], qh[32], qs[128]  = 176 bytes
constexpr int Q5K_BLOCK = 176;
inline uint16_t ld16(const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; }
inline uint32_t ld32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }
inline int32_t dp4a(uint32_t a, uint32_t b) {              // signed int8 x signed int8, 4 lanes, exact
    int32_t s = 0;
    for (int i = 0; i < 4; i++) s += int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i)));
    return s;
}

// One CUDA vec_dot_q5_K_q8_1(vbq, bq8_1, kbx, iqs) call: SPEC-q5k.md section 3.2. blk = the Q5_K block, y = the 8 q8_1
// blocks of this super-block (y[0] aligned with the block's value 0), t = iqs/2 in 0..15.
inline float vec_dot(const uint8_t * blk, const Q8_1 * y, int t) {
    const int bq8_offset = 2 * (t / 4);                      // 0,2,4,6: first of the two q8_1 blocks used
    const int sub = 4 * (t % 4);                             // byte offset of this thread's 4-byte lane in a 16-byte group
    const uint32_t vl0 = ld32(blk + 48 + 16 * bq8_offset + sub);       // qs at 48
    const uint32_t vl1 = ld32(blk + 48 + 16 * bq8_offset + sub + 16);
    const uint32_t vh0 = ld32(blk + 16 + sub) >> bq8_offset;           // qh at 16 (logical shift: masked below)
    const uint32_t vh1 = ld32(blk + 16 + sub + 16) >> bq8_offset;
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t s0 = ld16(blk + 4 + 2 * (jm + 0)), s2 = ld16(blk + 4 + 2 * (jm + 2)), s4 = ld16(blk + 4 + 2 * (jm + 4));
    uint16_t aux0, aux1;
    if (j >= 2) { aux0 = uint16_t(((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)); aux1 = uint16_t(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)); }
    else        { aux0 = uint16_t(s0 & 0x3f3f);                                  aux1 = uint16_t(s2 & 0x3f3f); }
    const int sc[2] = { aux0 & 0xff, aux0 >> 8 }, mn[2] = { aux1 & 0xff, aux1 >> 8 };
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; i++) {
        const Q8_1 & yb = y[bq8_offset + i];
        const float d8 = half_to_float(yb.d);
        const uint32_t u0 = ld32((const uint8_t *) yb.qs + sub), u1 = ld32((const uint8_t *) yb.qs + sub + 16);
        const uint32_t v0 = ((vl0 >> (4 * i)) & 0x0f0f0f0fu) | (((vh0 >> i) << 4) & 0x10101010u);
        const uint32_t v1 = ((vl1 >> (4 * i)) & 0x0f0f0f0fu) | (((vh1 >> i) << 4) & 0x10101010u);
        const int32_t dot1 = dp4a(v0, u0) + dp4a(v1, u1);               // exact integers, order irrelevant
        const int32_t dot2 = dp4a(0x01010101u, u0) + dp4a(0x01010101u, u1);
        sumf_d = ffma(d8, float(dot1 * sc[i]), sumf_d);                  // I2FP exact (|.| < 2^22), then FFMA.FTZ
        sumf_m = ffma(d8, float(dot2 * mn[i]), sumf_m);
    }
    const float d = half_to_float(ld16(blk + 0)), dmin = half_to_float(ld16(blk + 2));
    return ffma(d, sumf_d, -fmul(dmin, sumf_m));                        // FMUL.FTZ then FFMA.FTZ with negated addend
}

// --- Q6_K block (ggml): ql[128] at 0, qh[64] at 128, int8 scales[16] at 192, half d at 208 = 210 bytes
constexpr int Q6K_BLOCK = 210;
// One CUDA vec_dot_q6_K_q8_1 call with iqs = 2t (t = 0..15), SPEC-q5k.md appendix A. Returns (d, sumf): the SASS fuses
// the final d*sumf into the thread accumulator (FFMA tmp = d*sumf + tmp), unlike Q5_K's FADD.
inline void vec_dot_q6(const uint8_t * blk, const Q8_1 * y, int t, float & d, float & sumf) {
    const int iqs = 2 * t;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    uint32_t vl[2], vh[2];
    for (int j = 0; j < 2; j++) {
        vl[j] = ld32(blk + 4 * (iqs + j));
        vh[j] = ld32(blk + 128 + 4 * (8 * (iqs / 16) + iqs % 8 + j)) >> vh_shift;
    }
    sumf = 0.0f;
    for (int i = 0; i < 2; i++) {
        const Q8_1 & yb = y[bq8_offset + 2 * i];
        const int sc = int8_t(blk[192 + scale_offset + 4 * i]);
        int32_t sumi = 0;
        for (int j = 0; j < 2; j++) {
            const uint32_t u = ld32((const uint8_t *) yb.qs + 4 * (iqs % 8 + j));
            const uint32_t v = ((vl[j] >> (4 * i)) & 0x0f0f0f0fu) | (((vh[j] >> (4 * i)) << 4) & 0x30303030u);
            sumi += dp4a(v, u) + dp4a(0xe0e0e0e0u, u);                  // value - 32 per byte, exact
        }
        sumf = ffma(half_to_float(yb.d), float(sumi * sc), sumf);     // FFMA.FTZ (first with +0 addend)
    }
    d = half_to_float(ld16(blk + 208));
}

// One output row: mul_mat_vec_q with nwarps warps (production: 4; 8 when GGML_CUDA_BATCH_INVARIANT is unset and K=4096).
// row = the row's blocks (nb = K/256 of them), y = the q8_1 blocks of the input (K/32 of them). q6: Q6_K instead of Q5_K.
inline float gemv_row(const uint8_t * row, int nb, const Q8_1 * y, int nwarps, bool q6 = false) {
    const int blocks_per_iter = 2 * nwarps;                              // vdr*nwarps*32/qi = 2*nwarps*32/32 (both types)
    float lane[32];
    for (int l = 0; l < 32; l++) {
        float acc = 0.0f;                                                // warp 0's partial, then += warps 1.. in order
        for (int w = 0; w < nwarps; w++) {
            const int tid = 32 * w + l;
            float tmp = 0.0f;
            for (int kbx = tid / 16; kbx < nb; kbx += blocks_per_iter) {
                if (q6) { float d, s; vec_dot_q6(row + Q6K_BLOCK * kbx, y + 8 * kbx, tid % 16, d, s); tmp = ffma(d, s, tmp); }  // FFMA.FTZ
                else tmp = fadd(vec_dot(row + Q5K_BLOCK * kbx, y + 8 * kbx, tid % 16), tmp);   // FADD.FTZ tmp = result + tmp
            }
            acc = w == 0 ? tmp : fadd(acc, tmp);
        }
        lane[l] = acc;
    }
    for (int off = 16; off; off >>= 1)                                   // warp_reduce_sum: x += shfl_xor(x, off)
        for (int l = 0; l < off; l++) lane[l] = fadd(lane[l], lane[l + off]);
    return lane[0];
}

// --- file helpers
inline bool read_file(const std::string & p, std::vector<uint8_t> & v) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) return false;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    v.resize(n); size_t r = fread(v.data(), 1, n, f); fclose(f); return r == (size_t) n;
}
inline int ulp_diff(float a, float b) {
    int32_t ia, ib; memcpy(&ia, &a, 4); memcpy(&ib, &b, 4);
    if (ia < 0) ia = INT32_MIN - ia; if (ib < 0) ib = INT32_MIN - ib;   // map to monotone integer line
    long d = (long) ia - (long) ib; if (d < 0) d = -d; return d > INT32_MAX ? INT32_MAX : (int) d;
}

} // namespace q5k
