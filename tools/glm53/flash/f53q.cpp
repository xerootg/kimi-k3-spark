// f53q: CUDA-exact CPU server for GLM-5.3-Flash routed experts, supporting UD-Q4_K_XL (Q4_K / Q5_K / Q6_K), UD-Q2_K_XL
// (IQ2_XS / IQ3_XXS / IQ4_XS) and KT trellis checkpoints (IQ3_KT 154 / IQ4_KT 155, shared C header ../kt_trellis.h).
// Same wire protocol, same pool, same SwiGLU; the row kernels and record layouts handle all three families.
//
// Expert layers of UD-Q4_K_XL (read from the GGUF tensor table): gate/up 4096 -> 2048, down 2048 -> 4096, 288 experts,
//   layers 3-10, 13-43, 45: gate Q4_K, up Q4_K, down Q5_K   (record 15,204,352 bytes)
//   layer 11:               gate Q5_K, up Q5_K, down Q6_K   (record 18,415,616 bytes)
//   layers 12, 44:          gate Q4_K, up Q4_K, down Q6_K   (record 16,318,464 bytes)
// Expert layers of KT trellis checkpoints (unrotated, Q8_0 spine, byte-aligned gate|up|down):
//   UD-IQ3_KT (154/154):    gate IQ3_KT, up IQ3_KT, down IQ3_KT  (record  9,863,168 bytes)
//   UD-IQ3_4_KT (154/155):  gate IQ3_KT, up IQ3_KT, down IQ4_KT  (record 10,780,672 bytes)
//   UD-IQ4_KT (155/155):    gate IQ4_KT, up IQ4_KT, down IQ4_KT  (record 12,615,680 bytes)
// Layers 0-2 are dense; the GGUF has no MTP layer. Every expert layer is covered.
// Expert layers of UD-Q2_K_XL (46 blocks, block 45 the MTP layer):
//   layers 3-10, 13-43:     gate IQ2_XS,  up IQ2_XS,  down IQ3_XXS  (record  8,060,928 bytes)
//   layer 11:               gate IQ3_XXS, up IQ3_XXS, down IQ4_XS   (record 10,878,976 bytes)
//   layers 12, 44:          gate IQ2_XS,  up IQ2_XS,  down IQ4_XS   (record  9,306,112 bytes)
//   layer 45 (MTP, Q2_K/Q2_K/Q3_K) is not served: production runs no MTP and the engine never sends its experts.
// The IQ rows follow vec_dot_iq2_xs_q8_1 / vec_dot_iq3_xxs_q8_1 / vec_dot_iq4_xs_q8_1 (8 virtual threads per block, as
// KT), checked against the GB10 by test_kt Gate E (flashrow synth digests) and f53q check on real records. They have no
// MMQ order: an MMQ-order prompt batch gets NaN rows for IQ pairs (the engine sends that order for K-quant experts only).
//
// Arithmetic: the production GB10 path. quantize_q8_1(x); mmvq rows with vec_dot_q4_K_q8_1 / vec_dot_q5_K_q8_1 /
// vec_dot_q6_K_q8_1 (vdr 2, qi 32: 16 virtual threads per 256-value block, slot t = thread % 16 covers sub-blocks
// 2(t/4) and 2(t/4)+1 at bytes 4(t%4) and 16 + 4(t%4) for Q4_K/Q5_K, sub-blocks 4(t/8) + (t%8)/4 and that + 2 at
// bytes 8(t%4) for Q6_K); fused GLU swiglu_clamp(limit 10) with MUFU ex2/rcp; quantize_q8_1(h); mmvq down rows.
// Per slot, the float sequence (tools/exacttp/SPEC-q5k.md, read from the SASS of the dense kernel; this file's check
// against GPU rows of the expert kernels is what pins it here):
//   Q4_K / Q5_K: sd = fma(d8_0, xd_0, +0); sm = fma(d8_0, xm_0, +0); sd = fma(d8_1, xd_1, sd); sm = fma(d8_1, xm_1, sm);
//                res = fma(d, sd, -(dmin * sm)); tmp = res + tmp
//   Q6_K:        s = fma(d8_0, x_0, +0); s = fma(d8_1, x_1, s); tmp = fma(d, s, tmp)
// with every op FTZ and NaN canonical. Row orders: the four-warp ncols_dst=1 kernel (mul_mat_vec_q, 4 warps, 8 blocks
// per iteration: thread 16(b%8)+t, then the warps summed 0,1,2,3 and the warp butterfly) and the one-warp MoE kernel
// (mul_mat_vec_q_moe, GGML_CUDA_BATCH_INVARIANT=1: 2 blocks per iteration, lane 16(b%2)+t, butterfly). The integer
// dot of a slot is exact, so it is computed any way that is fast; the float sequence per slot and the reduction are
// fixed and kept statement for statement.
//
// Wire (little endian, as f53s): request = int32 hdr[4 + 2*KMAX] { magic|k, ntok, seq, 0, (gid, tok) x k } followed by
// ntok * 4096 f32 inputs; reply = k rows of 4096 f32 in request order. gid = layer * 288 + expert. A pair the box does
// not hold gets a NaN row. Magic 0x4E440000 = four-warp order, 0x4E450000 = one-warp MoE order.
// Prompt batch (one-warp MoE order): int32 hdr[6] { 0x4E460000, npairs, ntok, seq, layer, 0 }, int32 (gid, tok) x
// npairs, ntok * 4096 f32 inputs; reply = npairs rows in pair order, sent as each run of same-gid pairs finishes.
// npairs <= 16384, ntok <= 2048. Byte layout and semantics: README.md. Each run of consecutive pairs on one record is
// computed with the record's weights decoded once per 16 tokens (fast_k45_mt / fast_q6_mt); every row equals the
// single-token path's row for that pair (f53q checkmt).
// Prompt batch in the MMQ order (what the Spark's own prefill computes above 8 tokens): int32 hdr[8] { 0x4E470000,
// npairs, ntok, seq, layer, T, nch, 0 }, int32 (gid, tok, z, rank) x npairs, inputs; T = the launch's token count, nch
// = its expert channel count (src0 ne[2]), z = the pair's expert channel, rank = the token's 0-based position among its
// expert's tokens in token order (the server derives the column tile rank / J).
// Reply as 0x4E46. Order and wire: README.md "f53q MMQ order"; check: f53q checkmmq.
//
// usage: f53q serve <records.bin> <records.idx> <port>   (idx lines: "gid offset gate_type down_type", ggml type numbers
//                                                          12 Q4_K, 13 Q5_K, 14 Q6_K, 17 IQ2_XS, 18 IQ3_XXS, 23 IQ4_XS,
//                                                          154 IQ3_KT, 155 IQ4_KT;
//                                                          record = gate|up|down)
//        f53q check <recs8.bin> <gate_type> <down_type> <flashrow.bin>   (8 records, the flashrow_q4 cases)
//        f53q bench <recs8.bin> <gate_type> <down_type> <k> <ntok> <reps>
//        f53q checkmt <recs8.bin> <gate_type> <down_type> [cases]   (multi-token against single-token, both orders)
//        f53q checkmmq <recs8.bin> <gate_type> <down_type> <dump.bin>   (MMQ order against flashrow_mmq GB10 rows)
//        f53q benchmt <recs8.bin> <gate_type> <down_type> [reps]    (tokens per second per record, T = 1..64)
//        f53q dump <recs8.bin> <gate_type> <down_type> <out.bin> <T> <ncases>   (this build's rows for random inputs, in
//                                                          flashrow format: F53_ROW=ref dump, then check, compares the
//                                                          fast rows with the scalar reference)
// env: F53_MUFU=<dir with rcp/ex2p/ex2n.bin> (required), F53_CPUS, F53_SPIN_US, F53_ORDER=moe (check/bench only),
//      F53_ORDER=mmq (benchmt in the MMQ order), F53_ROW=ref (check/bench with the scalar reference rows instead of
//      the AVX2/VNNI ones)
#include "../g53exact.h"
#include "../kt_trellis.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_SYCL
#include "../ref/ggml-common.h"   // iq2xs_grid, iq3xxs_grid, ksigns64, kvalues_iq4nl (the tables the CUDA kernels read)
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace g53exact;

static constexpr int D = 4096, F = 2048, NBG = D / 256, NBD = F / 256;
static constexpr int KMAX = 32, TMAX = 8, NEXP = 288, NLAYER = 48;
static constexpr uint32_t MAGIC = 0x4E440000u, MAGIC_MOE = 0x4E450000u;
static constexpr uint32_t MAGIC_PB = 0x4E460000u;   // prompt batch (one-warp MoE order), header int32[6], see README
static constexpr uint32_t MAGIC_PBQ = 0x4E470000u;  // prompt batch in the GB10 MMQ order, header int32[8], see README
static constexpr float LIMIT = 10.0f;
enum { Q4K = 12, Q5K = 13, Q6K = 14, IQ2XS = 17, IQ3XXS = 18, IQ4XS = 23, IQ3KT = KT_IQ3, IQ4KT = KT_IQ4 };
static kt_trellis_lut g_kt_lut;
struct KtLutInit { KtLutInit() { kt_trellis_lut_init(&g_kt_lut); } };
static KtLutInit g_kt_lut_init;
static constexpr bool is_kt(int ty) { return ty == IQ3KT || ty == IQ4KT; }
static constexpr bool is_iq(int ty) { return ty == IQ2XS || ty == IQ3XXS || ty == IQ4XS; }   // UD-Q2_K_XL routed experts
static constexpr size_t kbytes(int ty) {
    return ty == Q4K ? 144 : ty == Q5K ? 176 : ty == Q6K ? 210 : ty == IQ2XS ? 74 : ty == IQ3XXS ? 98 : ty == IQ4XS ? 136
         : ty == IQ3KT ? 100 : ty == IQ4KT ? 128 : 0;
}
static constexpr size_t row_bytes(int ty, int nb) { return (is_kt(ty) ? 4 : 0) + size_t(nb) * kbytes(ty); }
struct Layout {
    int gt = 0, dt = 0;   // gate/up type, down type
    size_t gsz = 0, dsz = 0, rec = 0;
};
static bool make_layout(int gt, int dt, Layout & l) {
    const bool ok_k  = (gt == Q4K || gt == Q5K) && (dt == Q5K || dt == Q6K);
    const bool ok_kt = is_kt(gt) && is_kt(dt);
    // UD-Q2_K_XL: gate/up IQ2_XS with down IQ3_XXS (regular layers) or IQ4_XS (two layers), gate/up IQ3_XXS with down
    // IQ4_XS (one layer)
    const bool ok_iq = (gt == IQ2XS && (dt == IQ3XXS || dt == IQ4XS)) || (gt == IQ3XXS && dt == IQ4XS);
    if (!ok_k && !ok_kt && !ok_iq) return false;
    l.gt = gt; l.dt = dt;
    l.gsz = size_t(F) * row_bytes(gt, NBG);
    l.dsz = size_t(D) * row_bytes(dt, NBD);
    l.rec = 2 * l.gsz + l.dsz;
    return true;
}

// ---- scalar reference: one CUDA vec_dot call per (block, slot), the kernels' thread loop and reduction, written out
static inline uint16_t ld16(const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t ld32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline int dp4a(uint32_t a, uint32_t b) {
    int s = 0;
    for (int i = 0; i < 4; i++) s += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i)));
    return s;
}
static inline void k4_scales(const uint8_t * scales, int q, int sc[2], int mn[2]) {   // vec_dot_q4_K/q5_K's aux words
    const int j = q, jm = j & 1;
    const uint32_t s0 = ld16(scales + 2 * jm), s2 = ld16(scales + 2 * (jm + 2)), s4 = ld16(scales + 2 * (jm + 4));
    uint16_t a0, a1;
    if (j >= 2) { a0 = uint16_t((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)); a1 = uint16_t(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)); }
    else        { a0 = uint16_t(s0 & 0x3f3f); a1 = uint16_t(s2 & 0x3f3f); }
    sc[0] = a0 & 0xff; sc[1] = a0 >> 8; mn[0] = a1 & 0xff; mn[1] = a1 >> 8;
}
// Q4_K (144 B: d, dmin, scales[12], qs[128]) and Q5_K (176 B: d, dmin, scales[12], qh[32], qs[128]); y = the block's
// 8 q8_1 blocks, t = slot 0..15. Returns the value added to the thread's accumulator.
static float ref_dot_k45(int ty, const uint8_t * blk, const Q8 * y, int t) {
    const int q = t / 4, sub = 4 * (t % 4);
    const uint8_t * qs = blk + (ty == Q4K ? 16 : 48) + 32 * q + sub;
    const uint32_t vl0 = ld32(qs), vl1 = ld32(qs + 16);
    uint32_t vh0 = 0, vh1 = 0;
    if (ty == Q5K) { vh0 = ld32(blk + 16 + sub) >> (2 * q); vh1 = ld32(blk + 16 + sub + 16) >> (2 * q); }
    int sc[2], mn[2];
    k4_scales(blk + 4, q, sc, mn);
    float sd = 0.0f, sm = 0.0f;
    for (int i = 0; i < 2; i++) {
        const Q8 & yb = y[2 * q + i];
        const float d8 = half(yb.d);
        const uint32_t u0 = ld32((const uint8_t *) yb.q + sub), u1 = ld32((const uint8_t *) yb.q + sub + 16);
        uint32_t v0 = (vl0 >> (4 * i)) & 0x0f0f0f0fu, v1 = (vl1 >> (4 * i)) & 0x0f0f0f0fu;
        if (ty == Q5K) { v0 |= ((vh0 >> i) << 4) & 0x10101010u; v1 |= ((vh1 >> i) << 4) & 0x10101010u; }
        const int dot1 = dp4a(v0, u0) + dp4a(v1, u1);
        const int dot2 = dp4a(0x01010101u, u0) + dp4a(0x01010101u, u1);
        sd = fma(d8, float(dot1 * sc[i]), sd);
        sm = fma(d8, float(dot2 * mn[i]), sm);
    }
    const float d = half(ld16(blk)), dmin = half(ld16(blk + 2));
    return fma(d, sd, -mul(dmin, sm));
}
// Q6_K (210 B: ql[128], qh[64], int8 scales[16], d): returns (d, sumf); the thread does tmp = fma(d, sumf, tmp)
static void ref_dot_q6(const uint8_t * blk, const Q8 * y, int t, float & d, float & sumf) {
    const int iqs = 2 * t;
    const int bq8 = 4 * (iqs / 16) + (iqs % 16) / 8, so = 8 * (iqs / 16) + (iqs % 16) / 4, vs = 2 * ((iqs % 16) / 8);
    uint32_t vl[2], vh[2];
    for (int j = 0; j < 2; j++) { vl[j] = ld32(blk + 4 * (iqs + j)); vh[j] = ld32(blk + 128 + 4 * (8 * (iqs / 16) + iqs % 8 + j)) >> vs; }
    sumf = 0.0f;
    for (int i = 0; i < 2; i++) {
        const Q8 & yb = y[bq8 + 2 * i];
        const int sc = int8_t(blk[192 + so + 4 * i]);
        int sumi = 0;
        for (int j = 0; j < 2; j++) {
            const uint32_t u = ld32((const uint8_t *) yb.q + 4 * (iqs % 8 + j));
            const uint32_t v = ((vl[j] >> (4 * i)) & 0x0f0f0f0fu) | (((vh[j] >> (4 * i)) << 4) & 0x30303030u);
            sumi += dp4a(v, u) + dp4a(0xe0e0e0e0u, u);
        }
        sumf = fma(half(yb.d), float(sumi * sc), sumf);
    }
    d = half(ld16(blk + 208));
}
static inline float kt_row_scale(int ty, const uint8_t * row) {
    const float d = kt_ldf32(row);
    return ty == IQ3KT ? mul(d, KT_IQ3_FACTOR) : ftz(d);
}
// one output row: nwarps 4 (four-warp kernel) or 1 (one-warp MoE kernel)
// K-quants: 16 virtual threads per block, blocks per iteration = 2 * nwarps.
// KT trellis: 8 virtual threads per block (32-weight sub-blocks), blocks per iteration = 4 * nwarps.
// IQ2_XS / IQ3_XXS / IQ4_XS: 8 virtual threads per block too (vdr 2, qi 16; vdr 4, qi 32), slot j = sub-block j; one
// slot is g53exact::dot (vec_dot_iq2_xs_q8_1 / vec_dot_iq3_xxs_q8_1 / vec_dot_iq4_xs_q8_1), tmp = fma(d, sumi, tmp).
static float ref_row(int ty, const uint8_t * row, int nb, const Q8 * y, int nwarps) {
    if (is_iq(ty)) {
        const int bpi = 4 * nwarps;
        float lane[32];
        for (int l = 0; l < 32; l++) {
            float acc = 0.0f;
            for (int w = 0; w < nwarps; w++) {
                const int tid = 32 * w + l;
                float tmp = 0.0f;
                for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
                    const int j = tid % 8;
                    const Dot dd = dot(ty, row, nb, kbx, j, y[8 * kbx + j], false, (const uint64_t *) iq2xs_grid,
                                       (const uint32_t *) iq3xxs_grid, kvalues_iq4nl);
                    tmp = fma(dd.d, float(dd.s), tmp);
                }
                acc = w == 0 ? tmp : add(acc, tmp);
            }
            lane[l] = acc;
        }
        for (int off = 16; off; off >>= 1)
            for (int l = 0; l < off; l++) lane[l] = add(lane[l], lane[l + off]);
        return lane[0];
    }
    if (is_kt(ty)) {
        const float rw = kt_row_scale(ty, row);
        const uint8_t * blks = row + 4;
        const size_t bb = kbytes(ty);
        const int bpi = 4 * nwarps;
        float lane[32];
        for (int l = 0; l < 32; l++) {
            float acc = 0.0f;
            for (int w = 0; w < nwarps; w++) {
                const int tid = 32 * w + l;
                float tmp = 0.0f;
                for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
                    const int j = tid % 8;
                    const Q8 & yb = y[8 * kbx + j];
                    const int32_t I = kt_dot32_scaled_lut(&g_kt_lut, ty, blks + bb * kbx, j, yb.q);
                    tmp = fma(mul(rw, half(yb.d)), float(I), tmp);
                }
                acc = w == 0 ? tmp : add(acc, tmp);
            }
            lane[l] = acc;
        }
        for (int off = 16; off; off >>= 1)
            for (int l = 0; l < off; l++) lane[l] = add(lane[l], lane[l + off]);
        return lane[0];
    }
    const int bpi = 2 * nwarps;
    float lane[32];
    for (int l = 0; l < 32; l++) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            const int tid = 32 * w + l;
            float tmp = 0.0f;
            for (int kbx = tid / 16; kbx < nb; kbx += bpi) {
                const uint8_t * blk = row + kbytes(ty) * kbx;
                if (ty == Q6K) { float d, s; ref_dot_q6(blk, y + 8 * kbx, tid % 16, d, s); tmp = fma(d, s, tmp); }
                else tmp = add(ref_dot_k45(ty, blk, y + 8 * kbx, tid % 16), tmp);
            }
            acc = w == 0 ? tmp : add(acc, tmp);
        }
        lane[l] = acc;
    }
    for (int off = 16; off; off >>= 1)
        for (int l = 0; l < off; l++) lane[l] = add(lane[l], lane[l + off]);
    return lane[0];
}

// ---- AVX2 / AVX-VNNI rows. A block's 16 slots are two vectors of 8 (lo: t 0..7, hi: t 8..15); each slot needs two
// sub-blocks (i = 0, 1), so a block is four "slot vectors" v = 2*half + i. Q4_K/Q5_K: v covers sub-blocks (sa, sb) =
// (0,2) (1,3) (4,6) (5,7), lanes 0-3 sa at byte groups g = 0..3, lanes 4-7 sb. Q6_K: (0,1) (2,3) (4,5) (6,7), lanes 0-3
// sa at 8-byte groups p = 0..3, lanes 4-7 sb. RowInput holds the activations in those orders.
struct alignas(64) RowInput {
    __m256i ya[NBG][4][2];   // Q4/Q5: [y_sa bytes 0..15 | y_sb bytes 0..15], [.. 16..31 | .. 16..31]
    __m256 dk[NBG][4];       // Q4/Q5: d8 per lane
    __m256i sk[NBG][4];      // Q4/Q5: sum of the lane's 8 y (dot2)
    __m256 dsk[NBG][4];      // Q4/Q5: d8 * sk, exact in float (11-bit half times |sk| <= 1016), for the multi-token rows
    __m256i y6[NBG][8];      // Q6 / KT: the q8 block of sub-block s as it is
    __m256 d6[NBG][4];       // Q6: d8 per lane
    __m256i s6[NBG][4];      // Q6: 32 * sum of the lane's 8 y (the -32 of every weight)
    __m256 dkt[NBG];         // KT: half(y[s].d) for sub-blocks s = 0..7
    __m256i c128[NBG];       // KT: 128 * sum(y[s].q[0..31]) for sub-blocks s = 0..7
    __m256i clo[NBG];        // IQ: 128 * sum(y[s].q[0..15]) for sub-blocks s = 0..7
    __m256i chi[NBG];        // IQ: 128 * sum(y[s].q[16..31])
};
static void prepare(RowInput & dst, const Q8 * src, int nb) {
    static const int pk[4][2] = { { 0, 2 }, { 1, 3 }, { 4, 6 }, { 5, 7 } }, p6[4][2] = { { 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 } };
    for (int b = 0; b < nb; ++b) {
        const Q8 * y = src + 8 * b;
        for (int v = 0; v < 4; ++v) {
            alignas(32) uint8_t a0[32], a1[32];
            alignas(32) float dd[8], d6[8];
            alignas(32) int ss[8], s6[8];
            for (int h = 0; h < 2; ++h) {
                const Q8 & ya = y[pk[v][h]], & y6 = y[p6[v][h]];
                memcpy(a0 + 16 * h, ya.q, 16);
                memcpy(a1 + 16 * h, ya.q + 16, 16);
                for (int g = 0; g < 4; ++g) {
                    int s = 0, t = 0;
                    for (int k = 0; k < 4; ++k) s += ya.q[4 * g + k] + ya.q[16 + 4 * g + k];
                    for (int k = 0; k < 8; ++k) t += y6.q[8 * g + k];
                    dd[4 * h + g] = half(ya.d); ss[4 * h + g] = s;
                    d6[4 * h + g] = half(y6.d); s6[4 * h + g] = 32 * t;
                }
            }
            dst.ya[b][v][0] = _mm256_load_si256((const __m256i *) a0);
            dst.ya[b][v][1] = _mm256_load_si256((const __m256i *) a1);
            dst.dk[b][v] = _mm256_load_ps(dd);
            dst.sk[b][v] = _mm256_load_si256((const __m256i *) ss);
            dst.dsk[b][v] = _mm256_mul_ps(dst.dk[b][v], _mm256_cvtepi32_ps(dst.sk[b][v]));
            dst.d6[b][v] = _mm256_load_ps(d6);
            dst.s6[b][v] = _mm256_load_si256((const __m256i *) s6);
        }
        alignas(32) float dkt[8];
        alignas(32) int ckt[8], clo[8], chi[8];
        for (int s = 0; s < 8; ++s) {
            dst.y6[b][s] = _mm256_loadu_si256((const __m256i *) y[s].q);
            int lo = 0, hi = 0;
            for (int k = 0; k < 16; ++k) { lo += y[s].q[k]; hi += y[s].q[16 + k]; }
            dkt[s] = half(y[s].d);
            ckt[s] = 128 * (lo + hi);
            clo[s] = 128 * lo;
            chi[s] = 128 * hi;
        }
        dst.dkt[b] = _mm256_load_ps(dkt);
        dst.c128[b] = _mm256_load_si256((const __m256i *) ckt);
        dst.clo[b] = _mm256_load_si256((const __m256i *) clo);
        dst.chi[b] = _mm256_load_si256((const __m256i *) chi);
    }
}
static __m256 clean(__m256 x) {
    auto u = _mm256_castps_si256(x), a = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
    auto sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x800000), a);
    u = _mm256_blendv_epi8(u, _mm256_and_si256(u, _mm256_set1_epi32(int(0x80000000))), sub);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(u, _mm256_set1_epi32(0x7fffffff), _mm256_cmpgt_epi32(a, _mm256_set1_epi32(0x7f800000))));
}
static inline __m256i dpb(__m256i acc, __m256i a, __m256i b) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(acc, a, b);
#else
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i lo = _mm256_madd_epi16(
        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(a)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b))), one);
    const __m256i hi = _mm256_madd_epi16(
        _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(a, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1))), one);
    const __m256i p = _mm256_set_m128i(
        _mm_hadd_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1)),
        _mm_hadd_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1)));
    return _mm256_add_epi32(acc, p);
#endif
}
// acc[g][h]: block group g = b % ng, h = lo/hi slot vector. ng = 8: four warps (thread 16g + t, warp w holds groups
// 2w, 2w+1); ng = 2: one warp (lane 16g + t). Lanes 0-7, 8-15 = group 2w lo, hi; 16-23, 24-31 = group 2w+1.
// cl<true> is clean; cl<false> leaves the value alone (the "unchecked" rows, see row_task)
template <bool C> static inline __m256 cl(__m256 x) { if constexpr (C) return clean(x); else return x; }
template <int ng, bool C> static inline float reduce_k(const __m256 (*acc)[2]) {
    __m256 L[4];
    if constexpr (ng == 8) {
        for (int h = 0; h < 2; ++h)
            for (int o = 0; o < 2; ++o)   // o: even / odd group
                L[2 * o + h] = cl<C>(_mm256_add_ps(cl<C>(_mm256_add_ps(cl<C>(_mm256_add_ps(acc[o][h], acc[2 + o][h])), acc[4 + o][h])), acc[6 + o][h]));
    } else {
        L[0] = acc[0][0]; L[1] = acc[0][1]; L[2] = acc[1][0]; L[3] = acc[1][1];
    }
    auto a = cl<C>(_mm256_add_ps(L[0], L[2]));   // xor 16
    auto c = cl<C>(_mm256_add_ps(L[1], L[3]));
    auto v = cl<C>(_mm256_add_ps(a, c));          // xor 8
    v = cl<C>(_mm256_add_ps(v, _mm256_permute2f128_ps(v, v, 1)));   // xor 4
    v = cl<C>(_mm256_add_ps(v, _mm256_permute_ps(v, 0x4e)));        // xor 2
    v = cl<C>(_mm256_add_ps(v, _mm256_permute_ps(v, 0xb1)));        // xor 1
    return _mm_cvtss_f32(_mm256_castps256_ps128(v));
}
// 8 six-bit scales then 8 six-bit mins of a Q4_K/Q5_K block, as bytes 0..15 (get_scale_min_k4 for all eight)
static inline __m128i k4_unpack(const uint8_t * s) {
    uint32_t u[4];
    memcpy(u, s, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    const uint32_t m = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = m;
    u[0] &= 0x3f3f3f3f;
    return _mm_loadu_si128((const __m128i *) u);
}
template <int ty, int nb, int ng, bool C> static float fast_k45(const uint8_t * r, const RowInput * y) {
    __m256 acc[ng][2];
    for (auto & a : acc) a[0] = a[1] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0f), zero = _mm256_setzero_si256();
    // scale (bytes 0..7) / min (8..15) of the slot vector's sub-blocks, 4 lanes each: v0 (0,2) v1 (1,3) v2 (4,6) v3 (5,7)
    const __m128i shs[4] = { _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 8, 8, 8, 8, 10, 10, 10, 10), _mm_setr_epi8(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 11, 11, 11, 11),
                             _mm_setr_epi8(4, 4, 4, 4, 6, 6, 6, 6, 12, 12, 12, 12, 14, 14, 14, 14), _mm_setr_epi8(5, 5, 5, 5, 7, 7, 7, 7, 13, 13, 13, 13, 15, 15, 15, 15) };
    for (int b = 0; b < nb; b++) {
        const uint8_t * w = r + b * kbytes(ty);
        const uint8_t * qs = w + (ty == Q4K ? 16 : 48);
        const __m128i S = k4_unpack(w + 4);
        __m256i hA = zero, hB = zero;
        if constexpr (ty == Q5K) {
            hA = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (w + 16)));
            hB = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (w + 32)));
        }
        __m256 res[2];
        for (int h = 0; h < 2; ++h) {   // slot half: sub-blocks 4h .. 4h+3, qs bytes 64h .. 64h+63
            const __m256i Wa = _mm256_loadu2_m128i((const __m128i *) (qs + 64 * h + 32), (const __m128i *) (qs + 64 * h));
            const __m256i Wb = _mm256_loadu2_m128i((const __m128i *) (qs + 64 * h + 48), (const __m128i *) (qs + 64 * h + 16));
            __m256 sd, sm;
            for (int i = 0; i < 2; ++i) {
                const int v = 2 * h + i;
                __m256i wa = _mm256_and_si256(i ? _mm256_srli_epi16(Wa, 4) : Wa, m4), wb = _mm256_and_si256(i ? _mm256_srli_epi16(Wb, 4) : Wb, m4);
                if constexpr (ty == Q5K) {   // bit (sub-block) of qh[p] is bit 4 of value p
                    const int sa = 4 * h + i, sb = sa + 2;
                    const __m256i M = _mm256_setr_m128i(_mm_set1_epi8(char(1 << sa)), _mm_set1_epi8(char(1 << sb)));
                    const __m256i bit = _mm256_set1_epi8(0x10);
                    wa = _mm256_or_si256(wa, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hA, M), M), bit));
                    wb = _mm256_or_si256(wb, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hB, M), M), bit));
                }
                const __m256i dot1 = dpb(dpb(zero, wa, y->ya[b][v][0]), wb, y->ya[b][v][1]);
                const __m128i sm8 = _mm_shuffle_epi8(S, shs[v]);
                const __m256i scv = _mm256_cvtepu8_epi32(sm8), mnv = _mm256_cvtepu8_epi32(_mm_srli_si128(sm8, 8));
                // |dot1| < 2^15 and the scale's high half is zero: madd_epi16 is the exact 32-bit product
                const __m256 xd = _mm256_cvtepi32_ps(_mm256_madd_epi16(dot1, scv)), xm = _mm256_cvtepi32_ps(_mm256_madd_epi16(y->sk[b][v], mnv));
                const __m256 d8 = y->dk[b][v];
                if (i == 0) {
                    sd = cl<C>(_mm256_fmadd_ps(d8, xd, _mm256_setzero_ps()));
                    sm = cl<C>(_mm256_fmadd_ps(d8, xm, _mm256_setzero_ps()));
                } else {
                    sd = cl<C>(_mm256_fmadd_ps(d8, xd, sd));
                    sm = cl<C>(_mm256_fmadd_ps(d8, xm, sm));
                }
            }
            const __m256 tM = cl<C>(_mm256_mul_ps(_mm256_set1_ps(half(ld16(w + 2))), sm));
            res[h] = cl<C>(_mm256_fmsub_ps(_mm256_set1_ps(half(ld16(w))), sd, tM));
        }
        acc[b % ng][0] = cl<C>(_mm256_add_ps(res[0], acc[b % ng][0]));
        acc[b % ng][1] = cl<C>(_mm256_add_ps(res[1], acc[b % ng][1]));
    }
    return reduce_k<ng, C>(acc);
}
template <int nb, int ng, bool C> static float fast_q6(const uint8_t * r, const RowInput * y) {
    __m256 acc[ng][2];
    for (auto & a : acc) a[0] = a[1] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0f), m30 = _mm256_set1_epi8(0x30), zero = _mm256_setzero_si256();
    for (int b = 0; b < nb; b++) {
        const uint8_t * w = r + b * 210;
        __m256i ds[8];
        for (int n = 0; n < 2; ++n) {   // sub-blocks 4n .. 4n+3 in value order
            const __m256i L0 = _mm256_loadu_si256((const __m256i *) (w + 64 * n)), L1 = _mm256_loadu_si256((const __m256i *) (w + 64 * n + 32));
            const __m256i H = _mm256_loadu_si256((const __m256i *) (w + 128 + 32 * n));
            const __m256i N0 = _mm256_or_si256(_mm256_and_si256(L0, m4), _mm256_and_si256(_mm256_slli_epi16(H, 4), m30));
            const __m256i N1 = _mm256_or_si256(_mm256_and_si256(L1, m4), _mm256_and_si256(_mm256_slli_epi16(H, 2), m30));
            const __m256i N2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L0, 4), m4), _mm256_and_si256(H, m30));
            const __m256i N3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(H, 2), m30));
            ds[4 * n + 0] = dpb(zero, N0, y->y6[b][4 * n + 0]);
            ds[4 * n + 1] = dpb(zero, N1, y->y6[b][4 * n + 1]);
            ds[4 * n + 2] = dpb(zero, N2, y->y6[b][4 * n + 2]);
            ds[4 * n + 3] = dpb(zero, N3, y->y6[b][4 * n + 3]);
        }
        const __m128i S = _mm_loadu_si128((const __m128i *) (w + 192));
        const __m128i Ul = _mm_unpacklo_epi8(S, S), Uh = _mm_unpackhi_epi8(S, S);
        const __m256i scv[4] = { _mm256_cvtepi8_epi32(Ul), _mm256_cvtepi8_epi32(_mm_srli_si128(Ul, 8)), _mm256_cvtepi8_epi32(Uh), _mm256_cvtepi8_epi32(_mm_srli_si128(Uh, 8)) };
        const __m256 dW = _mm256_set1_ps(half(ld16(w + 208)));
        for (int h = 0; h < 2; ++h) {
            __m256 s = _mm256_setzero_ps();
            for (int i = 0; i < 2; ++i) {
                const int v = 2 * h + i;   // sub-blocks (2v, 2v+1)
                const __m256i dot = _mm256_permute4x64_epi64(_mm256_hadd_epi32(ds[2 * v], ds[2 * v + 1]), 0xd8);
                const __m256i x = _mm256_mullo_epi32(_mm256_sub_epi32(dot, y->s6[b][v]), scv[v]);
                s = cl<C>(_mm256_fmadd_ps(y->d6[b][v], _mm256_cvtepi32_ps(x), s));
            }
            acc[b % ng][h] = cl<C>(_mm256_fmadd_ps(dW, s, acc[b % ng][h]));
        }
    }
    return reduce_k<ng, C>(acc);
}
// ---- KT trellis AVX2 / AVX-VNNI superblock unpack from L2-resident codebook g_kt_lut ----
// Unpack all 8 x 32-weight sub-blocks of one 256-weight KT superblock into unsigned biased bytes U[s] = uint8_t(w + 128)
// and exact int32 sub-block scales scv[0..7].
template <int ty, bool use_gather = false> static inline void kt_unpack_sb(const uint8_t * blk, __m256i U[8], __m256i & scv) {
    const __m256i bias = _mm256_set1_epi8(char(0x80));
    if constexpr (ty == IQ3KT) {
        const __m128i sc4 = _mm_cvtsi32_si128((int) kt_ld32(blk));
        const __m128i m0f = _mm_set1_epi8(0x0f);
        const __m128i lo = _mm_and_si128(sc4, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(sc4, 4), m0f);
        scv = _mm256_cvtepu8_epi32(_mm_unpacklo_epi32(lo, hi));
        const __m256i QH = _mm256_loadu_si256((const __m256i *) (blk + 68));
        const __m256i ones = _mm256_set1_epi8(1);
        const uint8_t * ql = blk + 4;
        for (int s = 0; s < 8; ++s) {
            const uint8_t * qs = ql + 8 * s;
            const __m256i mag = _mm256_set_epi64x(
                (long long) g_kt_lut.iq3_mag[kt_ld16(qs + 6)],
                (long long) g_kt_lut.iq3_mag[kt_ld16(qs + 4)],
                (long long) g_kt_lut.iq3_mag[kt_ld16(qs + 2)],
                (long long) g_kt_lut.iq3_mag[kt_ld16(qs + 0)]);
            const __m256i mb = _mm256_set1_epi8(char(1u << s));
            const __m256i ctrl = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(QH, mb), mb), ones);
            U[s] = _mm256_xor_si256(_mm256_sign_epi8(mag, ctrl), bias);
        }
    } else if constexpr (use_gather) {
        const __m256i shvec = _mm256_loadu_si256((const __m256i *) blk);
        scv = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_and_si256(shvec, _mm256_set1_epi32(0xff)), 1), _mm256_set1_epi32(64));
        const __m256i shifts = _mm256_setr_epi32(8, 11, 14, 17, 20, 23, 26, 29);
        const __m256i m_sh = _mm256_set1_epi32(7 << 12), m_qh = _mm256_set1_epi32(0xf00);
        for (int s = 0; s < 8; ++s) {
            const uint32_t shw = kt_ld32(blk + 4 * s);
            const __m256i v_ql = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (blk + 32 + 8 * s)));
            const __m256i v_qh = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (blk + 96 + 8 * (s & 3))));
            const __m256i qh_part = _mm256_and_si256(s < 4 ? _mm256_slli_epi32(v_qh, 8) : _mm256_slli_epi32(v_qh, 4), m_qh);
            const __m256i sh_part = _mm256_and_si256(_mm256_slli_epi32(_mm256_srlv_epi32(_mm256_set1_epi32((int) shw), shifts), 12), m_sh);
            const __m256i idx0 = _mm256_set1_epi32((int) ((shw & 1u) << 15));
            const __m256i seeds = _mm256_or_si256(_mm256_or_si256(v_ql, qh_part), _mm256_or_si256(sh_part, idx0));
            const __m256i w = _mm256_i32gather_epi32((const int *) g_kt_lut.iq4_s8, seeds, 4);
            U[s] = _mm256_xor_si256(w, bias);
        }
    } else {
        const __m256i shvec = _mm256_loadu_si256((const __m256i *) blk);
        scv = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_and_si256(shvec, _mm256_set1_epi32(0xff)), 1), _mm256_set1_epi32(64));
        for (int s = 0; s < 8; ++s) {
            const uint32_t shw = kt_ld32(blk + 4 * s);
            const uint8_t * ql = blk + 32 + 8 * s;
            const uint8_t * qh = blk + 96 + 8 * (s & 3);
            const int shift1 = 8 - 4 * (s >> 2);
            const __m256i w = _mm256_set_epi32(
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[7], qh[7], shift1, 7)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[6], qh[6], shift1, 6)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[5], qh[5], shift1, 5)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[4], qh[4], shift1, 4)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[3], qh[3], shift1, 3)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[2], qh[2], shift1, 2)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[1], qh[1], shift1, 1)],
                (int) g_kt_lut.iq4_s8[kt_iq4_seed16(shw, ql[0], qh[0], shift1, 0)]);
            U[s] = _mm256_xor_si256(w, bias);
        }
    }
}
template <int ng, bool C> static inline float reduce_kt(const __m256 * p) {
    __m256 lane[4];
    if constexpr (ng == 16) {
        for (int i = 0; i < 4; ++i)
            lane[i] = cl<C>(_mm256_add_ps(cl<C>(_mm256_add_ps(cl<C>(_mm256_add_ps(p[i], p[i + 4])), p[i + 8])), p[i + 12]));
    } else {
        for (int i = 0; i < 4; ++i) lane[i] = p[i];
    }
    const __m256 a = cl<C>(_mm256_add_ps(lane[0], lane[2]));   // xor 16
    const __m256 c = cl<C>(_mm256_add_ps(lane[1], lane[3]));
    __m256 v = cl<C>(_mm256_add_ps(a, c));                     // xor 8
    v = cl<C>(_mm256_add_ps(v, _mm256_permute2f128_ps(v, v, 1))); // xor 4
    v = cl<C>(_mm256_add_ps(v, _mm256_permute_ps(v, 0x4e)));      // xor 2
    v = cl<C>(_mm256_add_ps(v, _mm256_permute_ps(v, 0xb1)));      // xor 1
    return _mm_cvtss_f32(_mm256_castps256_ps128(v));
}
template <int ty, int nb, int ng, bool C> static float fast_kt(const uint8_t * r, const RowInput * y) {
    __m256 acc[ng];
    for (auto & a : acc) a = _mm256_setzero_ps();
    const __m256 rw = _mm256_set1_ps(kt_row_scale(ty, r));
    const __m256i zero = _mm256_setzero_si256();
    const uint8_t * blks = r + 4;
    for (int b = 0; b < nb; ++b) {
        __m256i U[8], scv;
        kt_unpack_sb<ty, true>(blks + b * kbytes(ty), U, scv);
        __m256i v[8];
#pragma GCC unroll 8
        for (int s = 0; s < 8; ++s) v[s] = dpb(zero, U[s], y->y6[b][s]);
        const __m256i h01 = _mm256_hadd_epi32(v[0], v[1]), h23 = _mm256_hadd_epi32(v[2], v[3]);
        const __m256i h45 = _mm256_hadd_epi32(v[4], v[5]), h67 = _mm256_hadd_epi32(v[6], v[7]);
        const __m256i g0 = _mm256_hadd_epi32(h01, h23), g1 = _mm256_hadd_epi32(h45, h67);
        const __m256i dot = _mm256_add_epi32(_mm256_permute2x128_si256(g0, g1, 0x20), _mm256_permute2x128_si256(g0, g1, 0x31));
        const __m256i I = _mm256_mullo_epi32(_mm256_sub_epi32(dot, y->c128[b]), scv);
        const __m256 d = cl<C>(_mm256_mul_ps(rw, y->dkt[b]));
        acc[b % ng] = cl<C>(_mm256_fmadd_ps(d, _mm256_cvtepi32_ps(I), acc[b % ng]));
    }
    return reduce_kt<ng, C>(acc);
}
// ---- IQ2_XS / IQ3_XXS / IQ4_XS (the UD-Q2_K_XL routed experts). Per 256-value block, the 8 sub-blocks' weights are
// unpacked to unsigned bytes w + 128 in the CUDA dot's value order (byte i meets y[s].q[i]): IQ2_XS / IQ3_XXS grid rows
// with the ksigns signs applied (|w| <= 62), IQ4_XS kvalues_iq4nl through pshufb. One dpbusd per sub-block against y
// as it is, then 128 * sum(y) off again per 16-value half (clo / chi), gives the vec_dot's dp4a half sums a (values
// 0..15) and c (16..31): integers, so any order is the CUDA's value. The scale formula is the vec_dot's in integers
// (C truncating divisions); the float part is fast_kt's: d = half(d) * half(d8), tmp = fma(d, float(sumi), tmp), slot
// j = sub-block j, the same thread loop and reduction (8 virtual threads per block for all three types).
static inline __m256i idiv2(__m256i x) { return _mm256_srai_epi32(_mm256_add_epi32(x, _mm256_srli_epi32(x, 31)), 1); }   // C x / 2
template <int ty> static inline void iq_unpack_sb(const uint8_t * w, __m256i U[8]) {
    const __m256i bias = _mm256_set1_epi8(char(0x80)), one = _mm256_set1_epi8(1);
    if constexpr (ty == IQ2XS) {   // d, qs[32] (u16: 9-bit grid index, 7 sign bits), scales[8]
        for (int s = 0; s < 8; ++s) {
            const uint8_t * q = w + 2 + 8 * s;
            const unsigned a = ld16(q), b = ld16(q + 2), c = ld16(q + 4), e = ld16(q + 6);
            const __m256i g = _mm256_setr_epi64x((long long) iq2xs_grid[a & 511], (long long) iq2xs_grid[b & 511],
                                                 (long long) iq2xs_grid[c & 511], (long long) iq2xs_grid[e & 511]);
#ifdef __GFNI__   // sign masks without the ksigns64 table: bit 7 of byte i of gf2p8affineqb(x, A, 0) is parity(A.byte0 & x_i);
                  // A.byte0 = the code's high byte (bit 0 the grid index's top bit, bits 1-7 the signs), x_i = its sign bit
                  // i for i < 7 and all seven for i = 7 (the parity sign of ksigns_iq2xs)
            const __m256i A = _mm256_srli_epi64(_mm256_cvtepu16_epi64(_mm_loadl_epi64((const __m128i *) q)), 8);
            const __m256i m = _mm256_gf2p8affine_epi64_epi8(_mm256_set1_epi64x(0xfe80402010080402ll), A, 0);
#else
            const __m256i m = _mm256_setr_epi64x((long long) ksigns64[a >> 9], (long long) ksigns64[b >> 9],
                                                 (long long) ksigns64[c >> 9], (long long) ksigns64[e >> 9]);
#endif
            U[s] = _mm256_xor_si256(_mm256_sign_epi8(g, _mm256_or_si256(m, one)), bias);
        }
    } else if constexpr (ty == IQ3XXS) {   // d, qs[64] (grid indices), then per sub-block u32: 4 x 7 sign bits, 4-bit scale
        for (int s = 0; s < 8; ++s) {
            const uint8_t * q = w + 2 + 8 * s;
            const uint32_t sc = ld32(w + 66 + 4 * s);
            const __m256i g = _mm256_setr_epi32((int) iq3xxs_grid[q[0]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[3]],
                                                (int) iq3xxs_grid[q[4]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[7]]);
#ifdef __GFNI__   // as above, with A.byte0 = sign group g (bits 7g .. 7g+6 of the u32) and x_7 = the seven bits
            const __m256i A = _mm256_srlv_epi64(_mm256_set1_epi64x((long long) sc), _mm256_setr_epi64x(0, 7, 14, 21));
            const __m256i m = _mm256_gf2p8affine_epi64_epi8(_mm256_set1_epi64x(0x7f40201008040201ll), A, 0);
#else
            const __m256i m = _mm256_setr_epi64x((long long) ksigns64[sc & 127], (long long) ksigns64[(sc >> 7) & 127],
                                                 (long long) ksigns64[(sc >> 14) & 127], (long long) ksigns64[(sc >> 21) & 127]);
#endif
            U[s] = _mm256_xor_si256(_mm256_sign_epi8(g, _mm256_or_si256(m, one)), bias);
        }
    } else {   // IQ4_XS: d, scales_h (u16), scales_l[4], qs[128]; sub-block s: low nibbles = values 0..15, high = 16..31
        const __m256i T = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8(char(0x80))));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        for (int s = 0; s < 8; ++s) {
            const __m128i Q = _mm_loadu_si128((const __m128i *) (w + 8 + 16 * s));
            U[s] = _mm256_shuffle_epi8(T, _mm256_setr_m128i(_mm_and_si128(Q, m4), _mm_and_si128(_mm_srli_epi16(Q, 4), m4)));
        }
    }
}
// the scale operands of the 8 sub-blocks: IQ2_XS ls0 / ls1, IQ3_XXS aux32 >> 28, IQ4_XS ls - 32
template <int ty> static inline void iq_scales(const uint8_t * w, __m256i & S0, __m256i & S1) {
    if constexpr (ty == IQ2XS) {
        const __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (w + 66)));
        S0 = _mm256_and_si256(sc, _mm256_set1_epi32(15));
        S1 = _mm256_srli_epi32(sc, 4);
    } else if constexpr (ty == IQ3XXS) {
        S0 = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i *) (w + 66)), 28);
        S1 = S0;
    } else {   // ls = ((scales_l[j/2] >> 4(j&1)) & 15) | (((scales_h >> 2j) & 3) << 4) = bits 4j.. of scales_l as a u32, 2j.. of scales_h
        const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) ld32(w + 4)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
        const __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) ld16(w + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
        S0 = _mm256_sub_epi32(_mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)), _mm256_set1_epi32(32));
        S1 = S0;
    }
}
// v[s] = dpbusd(U[s], y[s]) for the 8 sub-blocks -> the vec_dot's sumi per sub-block (8 lanes)
template <int ty> static inline __m256i iq_sumi(const __m256i v[8], __m256i clo, __m256i chi, __m256i S0, __m256i S1) {
    const __m256i h01 = _mm256_hadd_epi32(v[0], v[1]), h23 = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i h45 = _mm256_hadd_epi32(v[4], v[5]), h67 = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i g0 = _mm256_hadd_epi32(h01, h23), g1 = _mm256_hadd_epi32(h45, h67);   // [a0..3 | c0..3], [a4..7 | c4..7]
    const __m256i a = _mm256_sub_epi32(_mm256_permute2x128_si256(g0, g1, 0x20), clo);
    const __m256i c = _mm256_sub_epi32(_mm256_permute2x128_si256(g0, g1, 0x31), chi);
    if constexpr (ty == IQ2XS) {   // (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, S0), _mm256_mullo_epi32(c, S1)), idiv2(_mm256_add_epi32(a, c)));
        return _mm256_srai_epi32(_mm256_add_epi32(sum, _mm256_and_si256(_mm256_srai_epi32(sum, 31), _mm256_set1_epi32(3))), 2);
    } else if constexpr (ty == IQ3XXS) {   // (ls*sumi + sumi/2)/2
        const __m256i t = _mm256_add_epi32(a, c);
        return idiv2(_mm256_add_epi32(_mm256_mullo_epi32(S0, t), idiv2(t)));
    } else {   // sumi * (ls - 32)
        (void) S1;
        return _mm256_mullo_epi32(_mm256_add_epi32(a, c), S0);
    }
}
template <int ty, int nb, int ng, bool C> static float fast_iq(const uint8_t * r, const RowInput * y) {
    __m256 acc[ng];
    for (auto & a : acc) a = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256();
    for (int b = 0; b < nb; ++b) {
        const uint8_t * w = r + b * kbytes(ty);
        __m256i U[8], v[8], S0, S1;
        iq_unpack_sb<ty>(w, U);
        iq_scales<ty>(w, S0, S1);
#pragma GCC unroll 8
        for (int s = 0; s < 8; ++s) v[s] = dpb(zero, U[s], y->y6[b][s]);
        const __m256i sum = iq_sumi<ty>(v, y->clo[b], y->chi[b], S0, S1);
        const __m256 d = cl<C>(_mm256_mul_ps(_mm256_set1_ps(half(ld16(w))), y->dkt[b]));
        acc[b % ng] = cl<C>(_mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), acc[b % ng]));
    }
    return reduce_kt<ng, C>(acc);
}
// ---- multi-token rows: R weight rows against nt tokens. Per block, the R rows' weights are decoded once (nibbles,
// high bits, scales, mins, d, dmin); then for every token its block inputs are loaded once and, for each of the R
// rows, the block's integer dot and the float steps run exactly as in fast_k45 / fast_q6, into that (token, row)'s
// own accumulators. Each value is the single-token value bit for bit: the integer dot is exact, and the float
// sequence per (token, row) is the same statements in the same order (only other tokens' and rows' independent
// statements are interleaved). Tokens go in tiles of TQ (accumulators on the stack: TQ * R * ng * 2 vectors), so the
// weights are decoded once per TQ tokens.
#ifndef F53_MT_R
#define F53_MT_R 4
#endif
#ifndef F53_MT_TQ
#define F53_MT_TQ 16
#endif
static constexpr int TT = F53_MT_TQ;     // tokens per group (a record with more tokens takes more groups)
static constexpr int MR = F53_MT_R;      // rows per pass (divides 32)
static constexpr int TQ = F53_MT_TQ;     // tokens per decode
static_assert(32 % MR == 0 && TT % TQ == 0 && TT <= 16, "tile sizes (the MMQ rows take at most two lane groups of 8 tokens)");
template <int ty, int nb, int ng, bool C> static void fast_k45_mt(const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, float * out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), zero = _mm256_setzero_si256();
    const __m128i shs[4] = { _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 8, 8, 8, 8, 10, 10, 10, 10), _mm_setr_epi8(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 11, 11, 11, 11),
                             _mm_setr_epi8(4, 4, 4, 4, 6, 6, 6, 6, 12, 12, 12, 12, 14, 14, 14, 14), _mm_setr_epi8(5, 5, 5, 5, 7, 7, 7, 7, 13, 13, 13, 13, 15, 15, 15, 15) };
    for (int t0 = 0; t0 < nt; t0 += TQ) {
        const int tn = std::min(TQ, nt - t0);
        __m256 acc[TQ][MR][ng][2];
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) for (int g = 0; g < ng; ++g) acc[t][k][g][0] = acc[t][k][g][1] = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256i W[MR][4][2], SC[MR][4];
            __m256 MN[MR][4], Dw[MR], Dm[MR];
            for (int k = 0; k < MR; ++k) {
                const uint8_t * w = r + k * rb + b * kbytes(ty);
                const uint8_t * qs = w + (ty == Q4K ? 16 : 48);
                const __m128i S = k4_unpack(w + 4);
                __m256i hA = zero, hB = zero;
                if constexpr (ty == Q5K) {
                    hA = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (w + 16)));
                    hB = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (w + 32)));
                }
                for (int h = 0; h < 2; ++h) {
                    const __m256i Wa = _mm256_loadu2_m128i((const __m128i *) (qs + 64 * h + 32), (const __m128i *) (qs + 64 * h));
                    const __m256i Wb = _mm256_loadu2_m128i((const __m128i *) (qs + 64 * h + 48), (const __m128i *) (qs + 64 * h + 16));
                    for (int i = 0; i < 2; ++i) {
                        const int v = 2 * h + i;
                        __m256i wa = _mm256_and_si256(i ? _mm256_srli_epi16(Wa, 4) : Wa, m4), wb = _mm256_and_si256(i ? _mm256_srli_epi16(Wb, 4) : Wb, m4);
                        if constexpr (ty == Q5K) {
                            const int sa = 4 * h + i, sb = sa + 2;
                            const __m256i M = _mm256_setr_m128i(_mm_set1_epi8(char(1 << sa)), _mm_set1_epi8(char(1 << sb)));
                            const __m256i bit = _mm256_set1_epi8(0x10);
                            wa = _mm256_or_si256(wa, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hA, M), M), bit));
                            wb = _mm256_or_si256(wb, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hB, M), M), bit));
                        }
                        W[k][v][0] = wa; W[k][v][1] = wb;
                        const __m128i sm8 = _mm_shuffle_epi8(S, shs[v]);
                        SC[k][v] = _mm256_cvtepu8_epi32(sm8); MN[k][v] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(sm8, 8)));
                    }
                }
                Dw[k] = _mm256_set1_ps(half(ld16(w))); Dm[k] = _mm256_set1_ps(half(ld16(w + 2)));
            }
            for (int t = 0; t < tn; ++t) {
                const RowInput * y = ys[t0 + t];
                for (int h = 0; h < 2; ++h) {
                    __m256 sd[MR], sm[MR];
                    for (int i = 0; i < 2; ++i) {
                        const int v = 2 * h + i;
                        const __m256i y0 = y->ya[b][v][0], y1 = y->ya[b][v][1];
                        const __m256 dsk = y->dsk[b][v];
                        const __m256 d8 = y->dk[b][v];
                        for (int k = 0; k < MR; ++k) {
                            const __m256i dot1 = dpb(dpb(zero, W[k][v][0], y0), W[k][v][1], y1);
                            // the min term: fast_k45 does fma(d8, float(sk * mn), sm). sk * mn (< 2^16) and d8 * sk (a
                            // half's 11 bits times |sk| <= 1016) are both exact, so d8 * float(sk * mn) and
                            // (d8 * sk) * mn are the same real number and the fma rounds it the same way; a zero product
                            // can differ only in sign, which an fma with a +0 or nonzero addend does not show
                            const __m256 xd = _mm256_cvtepi32_ps(_mm256_madd_epi16(dot1, SC[k][v]));
                            if (i == 0) {
                                sd[k] = cl<C>(_mm256_fmadd_ps(d8, xd, _mm256_setzero_ps()));
                                sm[k] = cl<C>(_mm256_fmadd_ps(dsk, MN[k][v], _mm256_setzero_ps()));
                            } else {
                                sd[k] = cl<C>(_mm256_fmadd_ps(d8, xd, sd[k]));
                                sm[k] = cl<C>(_mm256_fmadd_ps(dsk, MN[k][v], sm[k]));
                            }
                        }
                    }
                    for (int k = 0; k < MR; ++k) {
                        const __m256 tM = cl<C>(_mm256_mul_ps(Dm[k], sm[k]));
                        const __m256 res = cl<C>(_mm256_fmsub_ps(Dw[k], sd[k], tM));
                        acc[t][k][b % ng][h] = cl<C>(_mm256_add_ps(res, acc[t][k][b % ng][h]));
                    }
                }
            }
        }
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) out[32 * (t0 + t) + k] = reduce_k<ng, C>(acc[t][k]);
    }
}
template <int nb, int ng, bool C> static void fast_q6_mt(const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, float * out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), m30 = _mm256_set1_epi8(0x30), zero = _mm256_setzero_si256();
    for (int t0 = 0; t0 < nt; t0 += TQ) {
        const int tn = std::min(TQ, nt - t0);
        __m256 acc[TQ][MR][ng][2];
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) for (int g = 0; g < ng; ++g) acc[t][k][g][0] = acc[t][k][g][1] = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256i N[MR][8], scv[MR][4];
            __m256 dW[MR];
            for (int k = 0; k < MR; ++k) {
                const uint8_t * w = r + k * rb + b * 210;
                for (int n = 0; n < 2; ++n) {
                    const __m256i L0 = _mm256_loadu_si256((const __m256i *) (w + 64 * n)), L1 = _mm256_loadu_si256((const __m256i *) (w + 64 * n + 32));
                    const __m256i H = _mm256_loadu_si256((const __m256i *) (w + 128 + 32 * n));
                    N[k][4 * n + 0] = _mm256_or_si256(_mm256_and_si256(L0, m4), _mm256_and_si256(_mm256_slli_epi16(H, 4), m30));
                    N[k][4 * n + 1] = _mm256_or_si256(_mm256_and_si256(L1, m4), _mm256_and_si256(_mm256_slli_epi16(H, 2), m30));
                    N[k][4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L0, 4), m4), _mm256_and_si256(H, m30));
                    N[k][4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(H, 2), m30));
                }
                const __m128i S = _mm_loadu_si128((const __m128i *) (w + 192));
                const __m128i Ul = _mm_unpacklo_epi8(S, S), Uh = _mm_unpackhi_epi8(S, S);
                scv[k][0] = _mm256_cvtepi8_epi32(Ul); scv[k][1] = _mm256_cvtepi8_epi32(_mm_srli_si128(Ul, 8));
                scv[k][2] = _mm256_cvtepi8_epi32(Uh); scv[k][3] = _mm256_cvtepi8_epi32(_mm_srli_si128(Uh, 8));
                dW[k] = _mm256_set1_ps(half(ld16(w + 208)));
            }
            for (int t = 0; t < tn; ++t) {
                const RowInput * y = ys[t0 + t];
                for (int h = 0; h < 2; ++h) {
                    __m256 s[MR];
                    for (int i = 0; i < 2; ++i) {
                        const int v = 2 * h + i;   // sub-blocks (2v, 2v+1)
                        const __m256i ya = y->y6[b][2 * v], yb = y->y6[b][2 * v + 1], s6 = y->s6[b][v];
                        const __m256 d6 = y->d6[b][v];
                        for (int k = 0; k < MR; ++k) {
                            const __m256i dot = _mm256_permute4x64_epi64(_mm256_hadd_epi32(dpb(zero, N[k][2 * v], ya), dpb(zero, N[k][2 * v + 1], yb)), 0xd8);
                            const __m256i x = _mm256_mullo_epi32(_mm256_sub_epi32(dot, s6), scv[k][v]);
                            s[k] = cl<C>(_mm256_fmadd_ps(d6, _mm256_cvtepi32_ps(x), i ? s[k] : _mm256_setzero_ps()));
                        }
                    }
                    for (int k = 0; k < MR; ++k) acc[t][k][b % ng][h] = cl<C>(_mm256_fmadd_ps(dW[k], s[k], acc[t][k][b % ng][h]));
                }
            }
        }
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) out[32 * (t0 + t) + k] = reduce_k<ng, C>(acc[t][k]);
    }
}
template <int ty, int nb, int ng, bool C> static void fast_kt_mt(const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, float * out) {
    const __m256i zero = _mm256_setzero_si256();
    __m256 rw[MR];
    for (int k = 0; k < MR; ++k) rw[k] = _mm256_set1_ps(kt_row_scale(ty, r + k * rb));
    for (int t0 = 0; t0 < nt; t0 += TQ) {
        const int tn = std::min(TQ, nt - t0);
        __m256 acc[TQ][MR][ng];
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) for (int g = 0; g < ng; ++g) acc[t][k][g] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m256i U[MR][8], scv[MR];
            for (int k = 0; k < MR; ++k) kt_unpack_sb<ty>(r + k * rb + 4 + b * kbytes(ty), U[k], scv[k]);
            for (int t = 0; t < tn; ++t) {
                const RowInput * y = ys[t0 + t];
                const __m256 dkt = y->dkt[b];
                const __m256i c128 = y->c128[b];
                for (int k = 0; k < MR; ++k) {
                    __m256i v[8];
#pragma GCC unroll 8
                    for (int s = 0; s < 8; ++s) v[s] = dpb(zero, U[k][s], y->y6[b][s]);
                    const __m256i h01 = _mm256_hadd_epi32(v[0], v[1]), h23 = _mm256_hadd_epi32(v[2], v[3]);
                    const __m256i h45 = _mm256_hadd_epi32(v[4], v[5]), h67 = _mm256_hadd_epi32(v[6], v[7]);
                    const __m256i g0 = _mm256_hadd_epi32(h01, h23), g1 = _mm256_hadd_epi32(h45, h67);
                    const __m256i dot = _mm256_add_epi32(_mm256_permute2x128_si256(g0, g1, 0x20), _mm256_permute2x128_si256(g0, g1, 0x31));
                    const __m256i I = _mm256_mullo_epi32(_mm256_sub_epi32(dot, c128), scv[k]);
                    const __m256 d = cl<C>(_mm256_mul_ps(rw[k], dkt));
                    acc[t][k][b % ng] = cl<C>(_mm256_fmadd_ps(d, _mm256_cvtepi32_ps(I), acc[t][k][b % ng]));
                }
            }
        }
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) out[32 * (t0 + t) + k] = reduce_kt<ng, C>(acc[t][k]);
    }
}
// fast_iq for R rows and nt tokens: the block's weights and scales of the R rows are unpacked once per TQ tokens; per
// (token, row) the statements of fast_iq in its order
template <int ty, int nb, int ng, bool C> static void fast_iq_mt(const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, float * out) {
    const __m256i zero = _mm256_setzero_si256();
    for (int t0 = 0; t0 < nt; t0 += TQ) {
        const int tn = std::min(TQ, nt - t0);
        __m256 acc[TQ][MR][ng];
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) for (int g = 0; g < ng; ++g) acc[t][k][g] = _mm256_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            __m256i U[MR][8], S0[MR], S1[MR];
            __m256 dW[MR];
            for (int k = 0; k < MR; ++k) {
                const uint8_t * w = r + k * rb + b * kbytes(ty);
                iq_unpack_sb<ty>(w, U[k]);
                iq_scales<ty>(w, S0[k], S1[k]);
                dW[k] = _mm256_set1_ps(half(ld16(w)));
            }
            for (int t = 0; t < tn; ++t) {
                const RowInput * y = ys[t0 + t];
                const __m256 dkt = y->dkt[b];
                const __m256i clo = y->clo[b], chi = y->chi[b];
                for (int k = 0; k < MR; ++k) {
                    __m256i v[8];
#pragma GCC unroll 8
                    for (int s = 0; s < 8; ++s) v[s] = dpb(zero, U[k][s], y->y6[b][s]);
                    const __m256i sum = iq_sumi<ty>(v, clo, chi, S0[k], S1[k]);
                    const __m256 d = cl<C>(_mm256_mul_ps(dW[k], dkt));
                    acc[t][k][b % ng] = cl<C>(_mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), acc[t][k][b % ng]));
                }
            }
        }
        for (int t = 0; t < tn; ++t) for (int k = 0; k < MR; ++k) out[32 * (t0 + t) + k] = reduce_kt<ng, C>(acc[t][k]);
    }
}
// ---- MMQ order: the GB10's prompt-batch kernels (ggml_cuda_mul_mat_q, MUL_MAT_ID above MMVQ_MAX_BATCH_SIZE tokens).
// On sm_121 the K-quants take the Turing+ int8 MMA path with the Ampere tile table: 128 rows per tile (I), J columns
// (tokens of one expert) per tile with J the smallest of 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 that gives the
// fewest column tiles for T = the launch's token count (ne12), K walked one 256-value superblock per step, and the
// stream-k split of mul_mat_q over 48 blocks unless one block per tile fills at least 90 % of the last wave. The
// activations are quantised by quantize_mmq_q8_1 (per 32 values: d_inv = 127 / amax, q = round(x * d_inv),
// d = 1 / d_inv; Q4_K/Q5_K rows read half2 (d, sum) with sum = the lane-0 view of a 4-wide sum and a 4/2/1 butterfly,
// Q6_K rows read the float d). Per output element (one row, one token) the float sequence is, from sum = +0, per
// superblock kb of the piece in order:
//   Q4_K / Q5_K: per sub-block s = 0..7 (32 values; dmx = half(d * sc_s), dmy = half(-dmin * m_s) from the tile load):
//                sum = fma(dmx * d8_s, float(dot_s), sum); sum = fma(dmy, s8_s, sum)
//   Q6_K:        per half h = 0, 1: tmp = +0; per sub-block s = 4h..4h+3: tmp = fma(float(dot16a * sc_2s + dot16b * sc_2s+1), df_s, tmp);
//                then sum = fma(tmp, d, sum)
// A tile split by stream-k is the block holding the tile's end (its piece, written to dst) plus fix, where fix = +0
// plus the earlier blocks' pieces, nearest first (mul_mat_q_stream_k_fixup). Which piece boundaries a row gets depends
// on the launch (T, the number of expert channels nch, the expert's channel z, the row tile, the token's column tile
// jt = rank / J), not on the inputs; mmq_plan computes them. SwiGLU between is the unary swiglu_clamp kernel's (no
// fused bias adds).
static constexpr int MMQ_NSM = 48;   // GB10 streaming multiprocessors (the stream-k block count)
static constexpr int MMQ_MAXP = 17;  // pieces per tile: at most one per K block, plus one
struct MmqPlan { int n = 0; int k0[MMQ_MAXP], k1[MMQ_MAXP]; };   // piece 0 = the tile end's block, then the fixup order
static int mmq_jbest(int T) {
    static const int Js[] = { 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 };
    int best = 8, nb = INT_MAX;
    for (int J : Js) { if (nb <= 1) break; const int n = (T + J - 1) / J; if (n < nb) { nb = n; best = J; } }
    return best;
}
// one block per tile: no K split for any tile of the launch. Split launches exist only for nch <= 16 (any T <= 2048,
// checked over nch = 1 .. 2^20 against this formula); the prefill bank's thousands of channels and the staged 288 are
// always tiled. int64 here; the GPU computes 100 * ntiles in int, so callers keep 100 * ntiles below 2^31 (mmq_launch_ok).
static bool mmq_tiled(int T, int nch, int nrows) {
    const int64_t ntx = (T + mmq_jbest(T) - 1) / mmq_jbest(T), ntiles = ntx * (nrows / 128) * nch;
    const int64_t waves = (ntiles + MMQ_NSM - 1) / MMQ_NSM;
    return 100 * ntiles / (MMQ_NSM * waves) >= 90;
}
// launch shapes the GPU itself handles: 100 * ntiles fits its int and ntiles * K blocks < 2^30 (its assert), for the
// larger matrix (down: 32 row tiles x 8 K blocks; gate/up: 16 x 16, the same product)
static bool mmq_launch_ok(int T, int nch) {
    if (T < 1 || T > (1 << 20) || nch < 1 || nch > (1 << 20)) return false;
    const int64_t ntx = (T + mmq_jbest(T) - 1) / mmq_jbest(T), ntiles = ntx * 32 * nch;
    return 100 * ntiles <= INT_MAX && ntiles * 8 < (int64_t(1) << 30);
}
static MmqPlan mmq_plan(int T, int nch, int z, int it, int jt, int nrows, int bpn) {
    MmqPlan P;
    const int J = mmq_jbest(T);
    const int64_t ntx = (T + J - 1) / J, ntiles = ntx * (nrows / 128) * nch;
    if (mmq_tiled(T, nch, nrows)) { P.n = 1; P.k0[0] = 0; P.k1[0] = bpn; return P; }
    const int64_t total = int64_t(ntiles) * bpn, ti = (int64_t(it) * nch + z) * ntx + jt, t0 = ti * bpn, t1 = t0 + bpn;
    auto kbc = [&](int b) { return int64_t(b) * total / MMQ_NSM; };
    int E = 0;
    while (!(kbc(E) < t1 && kbc(E + 1) >= t1)) ++E;
    if (kbc(E) <= t0) { P.n = 1; P.k0[0] = 0; P.k1[0] = bpn; return P; }
    P.k0[0] = int(kbc(E) - t0); P.k1[0] = bpn; P.n = 1;
    int64_t stop = kbc(E);
    for (int b = E - 1;; --b) {
        const int64_t k = kbc(b);
        if (k == stop) continue;
        P.k0[P.n] = int(std::max(k, t0) - t0); P.k1[P.n] = int(stop - t0); P.n++;
        if (k <= t0) break;
        stop = k;
    }
    return P;
}
// quantize_mmq_q8_1 for 32 values
struct YM { int8_t q[32]; float d, d8, s8; };   // d8 = half(d), s8 = half(sum) as the DS4 layout stores them
static void quant_mmq(const float * x, YM & y, const mufu_tables & t) {
    // fmaxf of the absolute values (CUDA: a NaN operand yields the other one, so only an all-NaN block gives NaN)
    auto fmax_cuda = [](float a, float b) { return a != a ? b : b != b ? a : a > b ? a : b; };
    float amax = ftz(value(bits(x[0]) & 0x7fffffff));
    for (int i = 1; i < 32; ++i) amax = fmax_cuda(amax, ftz(value(bits(x[i]) & 0x7fffffff)));
    float S[8];
    for (int k = 0; k < 8; ++k) S[k] = add(add(add(x[4 * k], x[4 * k + 1]), x[4 * k + 2]), x[4 * k + 3]);
    const float s = add(add(add(S[0], S[4]), add(S[2], S[6])), add(add(S[1], S[5]), add(S[3], S[7])));
    const float dinv = mul(127.0f, rcp(t, amax));
    for (int i = 0; i < 32; ++i) y.q[i] = int8_t(uint8_t(roundaway(mul(x[i], dinv))));
    y.d = rcp(t, dinv);
    y.d8 = half(tohalf(y.d));
    y.s8 = half(tohalf(s));
}
static void quant_kt_mmq(const float * x, YM & y, const mufu_tables & t) {
    Q8 q{};
    quant(x, q, t);
    memcpy(y.q, q.q, 32);
    y.d8 = half(q.d);
    y.d  = y.d8;
    y.s8 = half(q.s);
}
// scalar reference: superblock decode in value order (Q4_K/Q5_K 0..31, Q6_K the raw 6-bit value 0..63)
struct MmqSB { uint8_t v[256]; float dmx[8], dmy[8]; int sc6[16]; float d6; };
static inline void k4_scale_min(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void mmq_decode(int ty, const uint8_t * b, MmqSB & s) {
    if (ty == Q6K) {
        const uint8_t * ql = b, * qh = b + 128;
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l) {
                const int o = 128 * n, h = qh[32 * n + l];
                s.v[o + l]      = uint8_t((ql[64 * n + l] & 0xF) | ((h & 3) << 4));
                s.v[o + l + 32] = uint8_t((ql[64 * n + l + 32] & 0xF) | (((h >> 2) & 3) << 4));
                s.v[o + l + 64] = uint8_t((ql[64 * n + l] >> 4) | (((h >> 4) & 3) << 4));
                s.v[o + l + 96] = uint8_t((ql[64 * n + l + 32] >> 4) | (((h >> 6) & 3) << 4));
            }
        for (int i = 0; i < 16; ++i) s.sc6[i] = int8_t(b[192 + i]);
        s.d6 = half(ld16(b + 208));
        return;
    }
    const float d = half(ld16(b)), dmin = half(ld16(b + 2));
    const uint8_t * qh = b + 16, * qs = b + (ty == Q4K ? 16 : 48);
    for (int j = 0; j < 4; ++j)
        for (int l = 0; l < 32; ++l) {
            int lo = qs[32 * j + l] & 0xF, hi = qs[32 * j + l] >> 4;
            if (ty == Q5K) { lo |= ((qh[l] >> (2 * j)) & 1) << 4; hi |= ((qh[l] >> (2 * j + 1)) & 1) << 4; }
            s.v[64 * j + l] = uint8_t(lo); s.v[64 * j + 32 + l] = uint8_t(hi);
        }
    for (int k = 0; k < 8; ++k) {   // the tile load's half2 products, each rounded to half
        int sc, m; k4_scale_min(k, b + 4, sc, m);
        s.dmx[k] = half(tohalf(d * float(sc)));
        s.dmy[k] = half(tohalf(-dmin * float(m)));
    }
}
static float ref_mmq_piece(int ty, const uint8_t * row, const YM * y, int k0, int k1) {
    float sum = 0.f;
    if (is_kt(ty)) {
        const float rw = kt_row_scale(ty, row);
        const uint8_t * blks = row + 4;
        const size_t bb = kbytes(ty);
        for (int kb = k0; kb < k1; ++kb) {
            for (int j = 0; j < 8; ++j) {
                const YM & yy = y[8 * kb + j];
                const int32_t I = kt_dot32_scaled_lut(&g_kt_lut, ty, blks + bb * kb, j, yy.q);
                sum = fma(mul(rw, yy.d8), float(I), sum);
            }
        }
        return sum;
    }
    MmqSB s;
    for (int kb = k0; kb < k1; ++kb) {
        mmq_decode(ty, row + kbytes(ty) * kb, s);
        if (ty == Q6K) {
            for (int h = 0; h < 2; ++h) {
                float tmp = 0.f;
                for (int j = 4 * h; j < 4 * h + 4; ++j) {
                    const YM & yy = y[8 * kb + j];
                    int c0 = 0, c1 = 0;
                    for (int i = 0; i < 16; ++i) { c0 += (int(s.v[32 * j + i]) - 32) * yy.q[i]; c1 += (int(s.v[32 * j + 16 + i]) - 32) * yy.q[16 + i]; }
                    tmp = fma(float(c0 * s.sc6[2 * j] + c1 * s.sc6[2 * j + 1]), yy.d, tmp);
                }
                sum = fma(tmp, s.d6, sum);
            }
            continue;
        }
        for (int j = 0; j < 8; ++j) {
            const YM & yy = y[8 * kb + j];
            int c = 0;
            for (int i = 0; i < 32; ++i) c += int(s.v[32 * j + i]) * yy.q[i];
            sum = fma(mul(s.dmx[j], yy.d8), float(c), sum);
            sum = fma(s.dmy[j], yy.s8, sum);
        }
    }
    return sum;
}
static float ref_mmq_row(int ty, const uint8_t * row, const YM * y, const MmqPlan & P) {
    const float dst = ref_mmq_piece(ty, row, y, P.k0[0], P.k1[0]);
    if (P.n == 1) return dst;
    float fix = 0.f;
    for (int i = 1; i < P.n; ++i) fix = add(fix, ref_mmq_piece(ty, row, y, P.k0[i], P.k1[i]));
    return add(dst, fix);
}
// Vector rows: lanes = 8 tokens of one record, so every lane is one element's chain and nothing is reduced across
// lanes. MmqIn is the activations of 8 tokens transposed: per sub-block s and 4-byte group g, the 8 tokens' bytes.
static constexpr int MMQ_NSUB = D / 32;
struct alignas(64) MmqIn {
    __m256i q[MMQ_NSUB][8];
    __m256 d8[MMQ_NSUB], s8[MMQ_NSUB], df[MMQ_NSUB];
    __m256i c32[MMQ_NSUB][2];   // Q6_K: 32 * sum of the 16 q of each half sub-block (the raw value's +32)
};
static void mmq_build(MmqIn & dst, const YM * const * tok, int nsub) {   // tok[8], nullptr = empty lane (zeros)
    static const YM zero{};
    for (int s = 0; s < nsub; ++s) {
        alignas(32) int32_t q[8][8], c[2][8];
        alignas(32) float d8[8], s8[8], df[8];
        for (int l = 0; l < 8; ++l) {
            const YM & y = tok[l] ? tok[l][s] : zero;
            for (int g = 0; g < 8; ++g) memcpy(&q[g][l], y.q + 4 * g, 4);
            int a = 0, b = 0;
            for (int i = 0; i < 16; ++i) { a += y.q[i]; b += y.q[16 + i]; }
            c[0][l] = 32 * a; c[1][l] = 32 * b;
            d8[l] = y.d8; s8[l] = y.s8; df[l] = y.d;
        }
        for (int g = 0; g < 8; ++g) dst.q[s][g] = _mm256_load_si256((const __m256i *) q[g]);
        dst.c32[s][0] = _mm256_load_si256((const __m256i *) c[0]); dst.c32[s][1] = _mm256_load_si256((const __m256i *) c[1]);
        dst.d8[s] = _mm256_load_ps(d8); dst.s8[s] = _mm256_load_ps(s8); dst.df[s] = _mm256_load_ps(df);
    }
}
static inline __m256i bc32(const uint8_t * p) { int32_t v; memcpy(&v, p, 4); return _mm256_set1_epi32(v); }
// MR rows (row bytes rb) x NV lane groups, superblocks [k0, k1), from +0: acc[k][v]
template <int ty, int NV> static void mmq_piece(const uint8_t * r, size_t rb, const MmqIn * in, int k0, int k1, __m256 (*acc)[2]) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), m30 = _mm256_set1_epi8(0x30), zero = _mm256_setzero_si256();
    for (int k = 0; k < MR; ++k) for (int v = 0; v < NV; ++v) acc[k][v] = _mm256_setzero_ps();
    if constexpr (is_kt(ty)) {
        __m256 rw[MR];
        for (int k = 0; k < MR; ++k) rw[k] = _mm256_set1_ps(kt_row_scale(ty, r + k * rb));
        for (int kb = k0; kb < k1; ++kb) {
            alignas(32) uint8_t Ubytes[MR][8][32];
            alignas(32) int32_t sc[MR][8];
            for (int k = 0; k < MR; ++k) {
                __m256i U[8], scv;
                kt_unpack_sb<ty>(r + k * rb + 4 + size_t(kb) * kbytes(ty), U, scv);
                _mm256_store_si256((__m256i *) sc[k], scv);
                for (int j = 0; j < 8; ++j) _mm256_store_si256((__m256i *) Ubytes[k][j], U[j]);
            }
            for (int j = 0; j < 8; ++j) {
                const int s = 8 * kb + j;
                for (int k = 0; k < MR; ++k) {
                    __m256i w[8];
                    for (int g = 0; g < 8; ++g) w[g] = bc32(Ubytes[k][j] + 4 * g);
                    const __m256i sv = _mm256_set1_epi32(sc[k][j]);
                    for (int v = 0; v < NV; ++v) {
                        const MmqIn & y = in[v];
                        __m256i c = dpb(dpb(dpb(dpb(zero, w[0], y.q[s][0]), w[1], y.q[s][1]), w[2], y.q[s][2]), w[3], y.q[s][3]);
                        c = dpb(dpb(dpb(dpb(c, w[4], y.q[s][4]), w[5], y.q[s][5]), w[6], y.q[s][6]), w[7], y.q[s][7]);
                        const __m256i c128 = _mm256_slli_epi32(_mm256_add_epi32(y.c32[s][0], y.c32[s][1]), 2);
                        const __m256i I = _mm256_mullo_epi32(_mm256_sub_epi32(c, c128), sv);
                        acc[k][v] = _mm256_fmadd_ps(_mm256_mul_ps(rw[k], y.d8[s]), _mm256_cvtepi32_ps(I), acc[k][v]);
                    }
                }
            }
        }
        return;
    }
    for (int kb = k0; kb < k1; ++kb) {
        alignas(32) uint8_t W[MR][256];
        float dmx[MR][8], dmy[MR][8], d6[MR];
        int8_t sc6[MR][16];
        for (int k = 0; k < MR; ++k) {
            const uint8_t * b = r + k * rb + size_t(kb) * kbytes(ty);
            if constexpr (ty == Q6K) {
                for (int n = 0; n < 2; ++n) {
                    const __m256i L0 = _mm256_loadu_si256((const __m256i *) (b + 64 * n)), L1 = _mm256_loadu_si256((const __m256i *) (b + 64 * n + 32));
                    const __m256i H = _mm256_loadu_si256((const __m256i *) (b + 128 + 32 * n));
                    _mm256_store_si256((__m256i *) (W[k] + 128 * n + 0),  _mm256_or_si256(_mm256_and_si256(L0, m4), _mm256_and_si256(_mm256_slli_epi16(H, 4), m30)));
                    _mm256_store_si256((__m256i *) (W[k] + 128 * n + 32), _mm256_or_si256(_mm256_and_si256(L1, m4), _mm256_and_si256(_mm256_slli_epi16(H, 2), m30)));
                    _mm256_store_si256((__m256i *) (W[k] + 128 * n + 64), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L0, 4), m4), _mm256_and_si256(H, m30)));
                    _mm256_store_si256((__m256i *) (W[k] + 128 * n + 96), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(H, 2), m30)));
                }
                memcpy(sc6[k], b + 192, 16);
                d6[k] = half(ld16(b + 208));
            } else {
                const uint8_t * qs = b + (ty == Q4K ? 16 : 48);
                __m256i qh = zero;
                if constexpr (ty == Q5K) qh = _mm256_loadu_si256((const __m256i *) (b + 16));
                for (int j = 0; j < 4; ++j) {
                    const __m256i Q = _mm256_loadu_si256((const __m256i *) (qs + 32 * j));
                    __m256i lo = _mm256_and_si256(Q, m4), hi = _mm256_and_si256(_mm256_srli_epi16(Q, 4), m4);
                    if constexpr (ty == Q5K) {
                        const __m256i ma = _mm256_set1_epi8(char(1 << (2 * j))), mb = _mm256_set1_epi8(char(1 << (2 * j + 1))), bit = _mm256_set1_epi8(0x10);
                        lo = _mm256_or_si256(lo, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, ma), ma), bit));
                        hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mb), mb), bit));
                    }
                    _mm256_store_si256((__m256i *) (W[k] + 64 * j), lo);
                    _mm256_store_si256((__m256i *) (W[k] + 64 * j + 32), hi);
                }
                const float d = half(ld16(b)), dmin = half(ld16(b + 2));
                for (int s = 0; s < 8; ++s) {
                    int sc, m; k4_scale_min(s, b + 4, sc, m);
                    dmx[k][s] = half(tohalf(d * float(sc)));
                    dmy[k][s] = half(tohalf(-dmin * float(m)));
                }
            }
        }
        if constexpr (ty == Q6K) {
            for (int h = 0; h < 2; ++h) {
                __m256 tmp[MR][2];
                for (int j = 4 * h; j < 4 * h + 4; ++j) {
                    const int s = 8 * kb + j;
                    for (int k = 0; k < MR; ++k) {
                        __m256i w[8];
                        for (int g = 0; g < 8; ++g) w[g] = bc32(W[k] + 32 * j + 4 * g);
                        const __m256i sa = _mm256_set1_epi32(sc6[k][2 * j]), sb = _mm256_set1_epi32(sc6[k][2 * j + 1]);
                        for (int v = 0; v < NV; ++v) {
                            const MmqIn & y = in[v];
                            __m256i c0 = dpb(dpb(dpb(dpb(zero, w[0], y.q[s][0]), w[1], y.q[s][1]), w[2], y.q[s][2]), w[3], y.q[s][3]);
                            __m256i c1 = dpb(dpb(dpb(dpb(zero, w[4], y.q[s][4]), w[5], y.q[s][5]), w[6], y.q[s][6]), w[7], y.q[s][7]);
                            c0 = _mm256_sub_epi32(c0, y.c32[s][0]); c1 = _mm256_sub_epi32(c1, y.c32[s][1]);
                            const __m256 ci = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_mullo_epi32(c0, sa), _mm256_mullo_epi32(c1, sb)));
                            tmp[k][v] = _mm256_fmadd_ps(ci, y.df[s], j == 4 * h ? _mm256_setzero_ps() : tmp[k][v]);
                        }
                    }
                }
                for (int k = 0; k < MR; ++k) { const __m256 dk = _mm256_set1_ps(d6[k]); for (int v = 0; v < NV; ++v) acc[k][v] = _mm256_fmadd_ps(tmp[k][v], dk, acc[k][v]); }
            }
        } else {
            for (int j = 0; j < 8; ++j) {
                const int s = 8 * kb + j;
                for (int k = 0; k < MR; ++k) {
                    __m256i w[8];
                    for (int g = 0; g < 8; ++g) w[g] = bc32(W[k] + 32 * j + 4 * g);
                    const __m256 dx = _mm256_set1_ps(dmx[k][j]), dy = _mm256_set1_ps(dmy[k][j]);
                    for (int v = 0; v < NV; ++v) {
                        const MmqIn & y = in[v];
                        __m256i c = dpb(dpb(dpb(dpb(zero, w[0], y.q[s][0]), w[1], y.q[s][1]), w[2], y.q[s][2]), w[3], y.q[s][3]);
                        c = dpb(dpb(dpb(dpb(c, w[4], y.q[s][4]), w[5], y.q[s][5]), w[6], y.q[s][6]), w[7], y.q[s][7]);
                        acc[k][v] = _mm256_fmadd_ps(_mm256_mul_ps(dx, y.d8[s]), _mm256_cvtepi32_ps(c), acc[k][v]);
                        acc[k][v] = _mm256_fmadd_ps(dy, y.s8[s], acc[k][v]);
                    }
                }
            }
        }
    }
}
template <int ty, int NV> static void mmq_rows(const uint8_t * r, size_t rb, const MmqIn * in, const MmqPlan & P, __m256 (*out)[2]) {
    mmq_piece<ty, NV>(r, rb, in, P.k0[0], P.k1[0], out);
    if (P.n == 1) return;
    __m256 fix[MR][2], p[MR][2];
    for (int k = 0; k < MR; ++k) for (int v = 0; v < NV; ++v) fix[k][v] = _mm256_setzero_ps();
    for (int i = 1; i < P.n; ++i) {
        mmq_piece<ty, NV>(r, rb, in, P.k0[i], P.k1[i], p);
        for (int k = 0; k < MR; ++k) for (int v = 0; v < NV; ++v) fix[k][v] = _mm256_add_ps(fix[k][v], p[k][v]);
    }
    for (int k = 0; k < MR; ++k) for (int v = 0; v < NV; ++v) out[k][v] = _mm256_add_ps(out[k][v], fix[k][v]);
}
// The IQ types (UD-Q2_K_XL) have no MMQ-order rows: the engine sends MMQ-order prompt batches only for K-quant and KT
// experts, and a box answers an IQ pair of one with a NaN row (has_mmq), so these are never reached with them.
static constexpr bool has_mmq(const Layout & L) { return !is_iq(L.gt) && !is_iq(L.dt); }
template <int NV> static void mmq_rows_ty(int ty, const uint8_t * r, size_t rb, const MmqIn * in, const MmqPlan & P, __m256 (*out)[2]) {
    if (ty == Q4K) mmq_rows<Q4K, NV>(r, rb, in, P, out);
    else if (ty == Q5K) mmq_rows<Q5K, NV>(r, rb, in, P, out);
    else if (ty == Q6K) mmq_rows<Q6K, NV>(r, rb, in, P, out);
    else if (ty == IQ3KT) mmq_rows<IQ3KT, NV>(r, rb, in, P, out);
    else if (ty == IQ4KT) mmq_rows<IQ4KT, NV>(r, rb, in, P, out);
    else { fprintf(stderr, "f53q: no MMQ-order rows for type %d\n", ty); abort(); }
}

static std::atomic<long> unchecked_redo{ 0 };   // row tasks the check sent back to the cleaned rows
static const bool use_ref = getenv("F53_ROW") && strcmp(getenv("F53_ROW"), "ref") == 0;
static const bool env_moe = getenv("F53_ORDER") != nullptr && strcmp(getenv("F53_ORDER"), "moe") == 0;
static const bool env_mmq = getenv("F53_ORDER") != nullptr && strcmp(getenv("F53_ORDER"), "mmq") == 0;
static const bool always_clean = getenv("F53_ROW") && strcmp(getenv("F53_ROW"), "clean") == 0;
// gate/up rows (K = 4096) and down rows (K = 2048); C: clean after every op
template <bool C> static inline float row_gu(int ty, const uint8_t * r, const RowInput * y, bool moe) {
    if (ty == Q4K) return moe ? fast_k45<Q4K, NBG, 2, C>(r, y) : fast_k45<Q4K, NBG, 8, C>(r, y);
    if (ty == Q5K) return moe ? fast_k45<Q5K, NBG, 2, C>(r, y) : fast_k45<Q5K, NBG, 8, C>(r, y);
    if (ty == IQ2XS) return moe ? fast_iq<IQ2XS, NBG, 4, C>(r, y) : fast_iq<IQ2XS, NBG, 16, C>(r, y);
    if (ty == IQ3XXS) return moe ? fast_iq<IQ3XXS, NBG, 4, C>(r, y) : fast_iq<IQ3XXS, NBG, 16, C>(r, y);
    if (ty == IQ3KT) return moe ? fast_kt<IQ3KT, NBG, 4, C>(r, y) : fast_kt<IQ3KT, NBG, 16, C>(r, y);
    return moe ? fast_kt<IQ4KT, NBG, 4, C>(r, y) : fast_kt<IQ4KT, NBG, 16, C>(r, y);
}
template <bool C> static inline float row_dn(int ty, const uint8_t * r, const RowInput * y, bool moe) {
    if (ty == Q5K) return moe ? fast_k45<Q5K, NBD, 2, C>(r, y) : fast_k45<Q5K, NBD, 8, C>(r, y);
    if (ty == Q6K) return moe ? fast_q6<NBD, 2, C>(r, y) : fast_q6<NBD, 8, C>(r, y);
    if (ty == IQ3XXS) return moe ? fast_iq<IQ3XXS, NBD, 4, C>(r, y) : fast_iq<IQ3XXS, NBD, 16, C>(r, y);
    if (ty == IQ4XS) return moe ? fast_iq<IQ4XS, NBD, 4, C>(r, y) : fast_iq<IQ4XS, NBD, 16, C>(r, y);
    if (ty == IQ3KT) return moe ? fast_kt<IQ3KT, NBD, 4, C>(r, y) : fast_kt<IQ3KT, NBD, 16, C>(r, y);
    return moe ? fast_kt<IQ4KT, NBD, 4, C>(r, y) : fast_kt<IQ4KT, NBD, 16, C>(r, y);
}
// n rows of one matrix (row bytes rb, K = 4096 if gu else 2048) into out[0..n). Default: the rows without the clean()
// after every op, then the check that every one of those cleans would have been the identity: clean(x) != x only
// for a denormal x or a NaN. With the MXCSR flags cleared first, a denormal result that is inexact raises UE, one that
// is exact raises DE when the next op reads it (every intermediate is read again, down to the row's value), and a NaN
// made from non-NaN operands raises IE; a NaN that came in with the operands (a NaN scale) reaches the row's value,
// because every intermediate does. So: no UE/DE/IE and no NaN or denormal row value = every clean was the identity =
// the same bits as the cleaned rows. Otherwise the n rows are computed again with the cleans (never seen with real
// weights; the check is what makes the shortcut exact, not the data). The asm statements order the flag accesses
// against the row stores. F53_ROW=clean always takes the cleaned rows, F53_ROW=ref the scalar reference.
static inline void row_task(bool gu, int ty, const uint8_t * r, size_t rb, int n, const RowInput * y, const Q8 * q, bool moe, float * out) {
    if (use_ref) { for (int i = 0; i < n; ++i) out[i] = ref_row(ty, r + i * rb, gu ? NBG : NBD, q, moe ? 1 : 4); return; }
    if (!always_clean) {
        unsigned csr;
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        csr &= ~0x3fu;
        asm volatile("ldmxcsr %0" :: "m"(csr) : "memory");
        for (int i = 0; i < n; ++i) out[i] = gu ? row_gu<false>(ty, r + i * rb, y, moe) : row_dn<false>(ty, r + i * rb, y, moe);
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        bool ok = (csr & 0x13u) == 0;   // IE, DE, UE
        for (int i = 0; i < n; ++i) { const uint32_t a = bits(out[i]) & 0x7fffffffu; ok &= a == 0 || (a >= 0x800000u && a <= 0x7f800000u); }
#ifdef F53_FORCE_REDO   // test build: every task takes the redo path
        ok = false;
#endif
        if (ok) return;
        unchecked_redo.fetch_add(1, std::memory_order_relaxed);
    }
    for (int i = 0; i < n; ++i) out[i] = gu ? row_gu<true>(ty, r + i * rb, y, moe) : row_dn<true>(ty, r + i * rb, y, moe);
}
template <bool C> static inline void row_gu_mt(int ty, const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, bool moe, float * out) {
    if (ty == Q4K) { if (moe) fast_k45_mt<Q4K, NBG, 2, C>(r, rb, ys, nt, out); else fast_k45_mt<Q4K, NBG, 8, C>(r, rb, ys, nt, out); return; }
    if (ty == Q5K) { if (moe) fast_k45_mt<Q5K, NBG, 2, C>(r, rb, ys, nt, out); else fast_k45_mt<Q5K, NBG, 8, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ2XS) { if (moe) fast_iq_mt<IQ2XS, NBG, 4, C>(r, rb, ys, nt, out); else fast_iq_mt<IQ2XS, NBG, 16, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ3XXS) { if (moe) fast_iq_mt<IQ3XXS, NBG, 4, C>(r, rb, ys, nt, out); else fast_iq_mt<IQ3XXS, NBG, 16, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ3KT) { if (moe) fast_kt_mt<IQ3KT, NBG, 4, C>(r, rb, ys, nt, out); else fast_kt_mt<IQ3KT, NBG, 16, C>(r, rb, ys, nt, out); return; }
    if (moe) fast_kt_mt<IQ4KT, NBG, 4, C>(r, rb, ys, nt, out); else fast_kt_mt<IQ4KT, NBG, 16, C>(r, rb, ys, nt, out);
}
template <bool C> static inline void row_dn_mt(int ty, const uint8_t * r, size_t rb, const RowInput * const * ys, int nt, bool moe, float * out) {
    if (ty == Q5K) { if (moe) fast_k45_mt<Q5K, NBD, 2, C>(r, rb, ys, nt, out); else fast_k45_mt<Q5K, NBD, 8, C>(r, rb, ys, nt, out); return; }
    if (ty == Q6K) { if (moe) fast_q6_mt<NBD, 2, C>(r, rb, ys, nt, out); else fast_q6_mt<NBD, 8, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ3XXS) { if (moe) fast_iq_mt<IQ3XXS, NBD, 4, C>(r, rb, ys, nt, out); else fast_iq_mt<IQ3XXS, NBD, 16, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ4XS) { if (moe) fast_iq_mt<IQ4XS, NBD, 4, C>(r, rb, ys, nt, out); else fast_iq_mt<IQ4XS, NBD, 16, C>(r, rb, ys, nt, out); return; }
    if (ty == IQ3KT) { if (moe) fast_kt_mt<IQ3KT, NBD, 4, C>(r, rb, ys, nt, out); else fast_kt_mt<IQ3KT, NBD, 16, C>(r, rb, ys, nt, out); return; }
    if (moe) fast_kt_mt<IQ4KT, NBD, 4, C>(r, rb, ys, nt, out); else fast_kt_mt<IQ4KT, NBD, 16, C>(r, rb, ys, nt, out);
}
// row_task for nt tokens: n rows (n <= 32, a multiple of MR), out[t * 32 + i]. The same unchecked-then-verify scheme over all n * nt values.
static inline void row_task_mt(bool gu, int ty, const uint8_t * r, size_t rb, int n, const RowInput * const * ys, const Q8 * const * qs, int nt, bool moe, float * out) {
    if (use_ref) { for (int t = 0; t < nt; ++t) for (int i = 0; i < n; ++i) out[32 * t + i] = ref_row(ty, r + i * rb, gu ? NBG : NBD, qs[t], moe ? 1 : 4); return; }
    if (!always_clean) {
        unsigned csr;
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        csr &= ~0x3fu;
        asm volatile("ldmxcsr %0" :: "m"(csr) : "memory");
        for (int i = 0; i < n; i += MR) { if (gu) row_gu_mt<false>(ty, r + i * rb, rb, ys, nt, moe, out + i); else row_dn_mt<false>(ty, r + i * rb, rb, ys, nt, moe, out + i); }
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        bool ok = (csr & 0x13u) == 0;
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < n; ++i) { const uint32_t a = bits(out[32 * t + i]) & 0x7fffffffu; ok &= a == 0 || (a >= 0x800000u && a <= 0x7f800000u); }
#ifdef F53_FORCE_REDO
        ok = false;
#endif
        if (ok) return;
        unchecked_redo.fetch_add(1, std::memory_order_relaxed);
    }
    for (int i = 0; i < n; i += MR) { if (gu) row_gu_mt<true>(ty, r + i * rb, rb, ys, nt, moe, out + i); else row_dn_mt<true>(ty, r + i * rb, rb, ys, nt, moe, out + i); }
}
// MMQ rows for nt tokens of one record (nt <= 16, lane group v = tokens 8v..8v+7): n rows (a multiple of MR) of
// matrix r, out[t * 32 + i]. plans[t] = the token's stream-k pieces (tokens with different column tiles can differ:
// each distinct plan is computed for all lanes and stored for its tokens). Same unchecked-then-verify scheme as
// row_task, with the scalar reference as the redo path.
static void row_task_mmq(int ty, const uint8_t * r, size_t rb, int n, const MmqIn * in, int nt, const YM * const * ys, const MmqPlan * plans, float * out) {
    auto same = [](const MmqPlan & a, const MmqPlan & b) {
        if (a.n != b.n) return false;
        for (int i = 0; i < a.n; ++i) if (a.k0[i] != b.k0[i] || a.k1[i] != b.k1[i]) return false;
        return true;
    };
    if (!use_ref && !always_clean) {
        unsigned csr;
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        csr &= ~0x3fu;
        asm volatile("ldmxcsr %0" :: "m"(csr) : "memory");
        const int nv = nt > 8 ? 2 : 1;
        uint32_t todo = (1u << nt) - 1;
        while (todo) {
            const MmqPlan & P = plans[__builtin_ctz(todo)];
            uint32_t mine = 0;
            for (int t = 0; t < nt; ++t) if (((todo >> t) & 1) && same(plans[t], P)) mine |= 1u << t;
            for (int i = 0; i < n; i += MR) {
                __m256 o[MR][2];
                if (nv == 1) mmq_rows_ty<1>(ty, r + size_t(i) * rb, rb, in, P, o); else mmq_rows_ty<2>(ty, r + size_t(i) * rb, rb, in, P, o);
                alignas(32) float lanes[MR][16];
                for (int k = 0; k < MR; ++k) for (int v = 0; v < nv; ++v) _mm256_store_ps(lanes[k] + 8 * v, o[k][v]);
                for (int t = 0; t < nt; ++t) if ((mine >> t) & 1) for (int k = 0; k < MR; ++k) out[32 * t + i + k] = lanes[k][t];
            }
            todo &= ~mine;
        }
        asm volatile("stmxcsr %0" : "=m"(csr) :: "memory");
        bool ok = (csr & 0x13u) == 0;
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < n; ++i) { const uint32_t a = bits(out[32 * t + i]) & 0x7fffffffu; ok &= a == 0 || (a >= 0x800000u && a <= 0x7f800000u); }
#ifdef F53_FORCE_REDO
        ok = false;
#endif
        if (ok) return;
        unchecked_redo.fetch_add(1, std::memory_order_relaxed);
    }
    // the scalar reference (F53_ROW=ref, F53_ROW=clean, or the redo)
    for (int t = 0; t < nt; ++t) for (int i = 0; i < n; ++i) out[32 * t + i] = ref_mmq_row(ty, r + size_t(i) * rb, ys[t], plans[t]);
}
// the unary swiglu_clamp kernel (the MMQ path does not fuse the GLU): no bias placeholders
static inline float swiglu_clamp_unary(float g, float u, const mufu_tables & t) {
    g = fminf(g, LIMIT);
    u = fmaxf(fminf(u, LIMIT), -LIMIT);
    const float e = value(mufu_ex2_bits(&t, bits(mul(g, value(0xbfb8aa3b)))));
    return mul(mul(g, rcp(t, add(1.f, e))), u);
}
// fused GLU of the GB10 path: x_bias/gate_bias placeholders (+0), then ggml_cuda_op_swiglu_clamp_single
static inline float swiglu_clamp(float g, float u, const mufu_tables & t) {
    g = add(g, 0.f);
    u = add(u, 0.f);
    g = fminf(g, LIMIT);
    u = fmaxf(fminf(u, LIMIT), -LIMIT);
    return silu(g, u, t);
}

// The SwiGLU of n values makes 2n dependent lookups in the 2 GB EX2 and the 32 MB RCP tables, nearly all DRAM misses;
// one at a time they cost about a fifth of a multi-token task. This touches the entries swiglu_clamp will read, all
// EX2 entries first, then (from those, now cached) all RCP entries, so the misses overlap. It only reads: the values
// still come from swiglu_clamp, unchanged.
static inline const uint32_t * ex2_entry(const mufu_tables & t, uint32_t u) {
    const uint32_t a = u & 0x7fffffffu, E = a >> 23;
    if (a > 0x7f800000u || E == 0u) return nullptr;
    if (!(u >> 31)) return E >= MUFU_EX2P_E0 && E <= MUFU_EX2P_E1 ? &t.ex2p[((E - MUFU_EX2P_E0) << 23) | (a & 0x7fffffu)] : nullptr;
    return E >= MUFU_EX2N_E0 && E <= MUFU_EX2N_E1 ? &t.ex2n[((E - MUFU_EX2N_E0) << 23) | (a & 0x7fffffu)] : nullptr;
}
static inline uint32_t ex2_arg(float g) { return bits(mul(add(fminf(add(g, 0.f), LIMIT), 0.f), value(0xbfb8aa3b))); }
static void swiglu_prefetch(const float * g, int n, const mufu_tables & t) {
    for (int i = 0; i < n; ++i) if (const uint32_t * e = ex2_entry(t, ex2_arg(g[i]))) _mm_prefetch((const char *) e, _MM_HINT_T0);
    for (int i = 0; i < n; ++i) {
        const float e = value(mufu_ex2_bits(&t, ex2_arg(g[i])));
        const uint32_t d = bits(add(1.f, e)), E = (d >> 23) & 255u;
        if (E && E < 255u && (d & 0x7fffffu)) _mm_prefetch((const char *) &t.rcp[d & 0x7fffffu], _MM_HINT_T0);
    }
}

// 2 MiB-aligned buffer, transparent huge pages asked for (the tables and records are read at random / streamed; with
// 4 KiB pages nearly every table lookup is also a page walk)
static uint8_t * alloc_huge(size_t n) {
    const size_t sz = (n + (size_t(2) << 20) - 1) & ~((size_t(2) << 20) - 1);
    uint8_t * p = (uint8_t *) aligned_alloc(size_t(2) << 20, sz);
    if (p) madvise(p, sz, MADV_HUGEPAGE);
    return p;
}
static bool load_mufu(const char * dir, mufu_tables * out) {
    *out = {};
    const char * names[] = { "rcp.bin", "ex2p.bin", "ex2n.bin" };
    size_t sizes[] = { size_t(1) << 25, size_t(31) << 25, size_t(33) << 25 };
    const uint32_t ** dst[] = { &out->rcp, &out->ex2p, &out->ex2n };
    for (int i = 0; i < 3; i++) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        int fd = open(path, O_RDONLY);
        struct stat st {};
        if (fd < 0) return false;
        bool ok = !fstat(fd, &st) && size_t(st.st_size) == sizes[i];
        // anonymous and locked: a file mapping is page cache, which a large read evicts (major faults on the hot path)
        uint8_t * p = ok ? alloc_huge(sizes[i]) : nullptr;
        size_t got = 0;
        while (p && got < sizes[i]) { ssize_t r = read(fd, p + got, sizes[i] - got); if (r <= 0) { ok = false; break; } got += (size_t) r; }
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
        if (!ok || !p) return false;
        if (mlock(p, sizes[i]) != 0) fprintf(stderr, "f53q: mlock of %s failed (%s)\n", names[i], strerror(errno));
        *dst[i] = (const uint32_t *) p;
    }
    return true;
}

// ---- the compute pool (f53s's): one request at a time, two phases, 32-row tasks; no allocation after create ----
struct Pair { const uint8_t * rec; const Layout * lay; int tok; float * out; int z = 0, jt = 0; };   // z, jt: MMQ channel and column tile
// multi-token request: a group is one record with up to TT of its tokens, slots s0 .. s0+n-1 of the current sub-run
struct MtGroup { const uint8_t * rec; const Layout * lay; int s0, n; };
static constexpr int MT_TOK = 2048, MT_PAIRS = 16384, MT_SLOTS = 2048;   // request limits; slots per sub-run
static constexpr int MT_GROUPS = (MT_SLOTS + TT - 1) / TT;   // groups per sub-run (a sub-run is one record's tokens)
enum { PH_GU = 0, PH_DN = 1, PH_PREPX = 2, PH_MTGU = 3, PH_PREPH = 4, PH_MTDN = 5, PH_MMQGX = 6 };
struct Pool {
    mufu_tables mt;
    Pair pr[KMAX];
    int k = 0, ntok = 0, phase = 0, ntasks = 0;
    // multi-token state (grown on first use, never shrunk)
    const float * mx = nullptr;
    std::vector<Q8> mqx, mqh;            // [token][D/32], [slot][F/32]
    std::vector<RowInput> mix, mih;      // [token], [slot]
    std::vector<int> prep, stok;         // tokens to quantise; token of each slot
    std::vector<float *> sout;           // reply row of each slot
    std::vector<MtGroup> groups;
    bool moe = env_moe;
    // MMQ order (pool_run_mt with mmq set): the launch's token count and expert channel count, per-token MMQ
    // activations, per-group transposed activations (two lane groups per group), each slot's channel and column tile
    bool mmq = false;
    bool mmq_id = false;
    bool mmq_need_k = false, mmq_need_kt = false;
    int mmq_T = 0, mmq_nch = 0;
    std::vector<YM> ymx, ymx_kt, ymh;    // [token][D/32], KT [token][D/32], [slot][F/32]
    std::vector<MmqIn> gix, gih;         // [group * 2 + lane group]
    std::vector<int> sz, sjt;
    Q8 qx[TMAX][D / 32];
    Q8 qh[KMAX][F / 32];
    RowInput ix[TMAX], ih[KMAX];
    float h[KMAX][F];
    std::vector<std::thread> threads;
    alignas(64) std::atomic<int> epoch{ 0 };
    alignas(64) std::atomic<int> next{ 0 };
    alignas(64) std::atomic<int> done{ 0 };
    std::atomic<int> ready{ 0 };
    bool stop = false;
};
// one task of an MMQ-order request (the phases of pool_run_mt, MMQ activations and rows)
static void work_mmq(Pool * p, int n) {
    if (p->phase == PH_PREPX) {
        const int t = p->prep[n];
        if (p->mmq_need_k) {
            for (int b = 0; b < D / 32; b++) quant_mmq(p->mx + size_t(t) * D + 32 * b, p->ymx[size_t(t) * (D / 32) + b], p->mt);
        }
        if (p->mmq_need_kt) {
            for (int b = 0; b < D / 32; b++) quant_kt_mmq(p->mx + size_t(t) * D + 32 * b, p->ymx_kt[size_t(t) * (D / 32) + b], p->mt);
        }
        return;
    }
    if (p->phase == PH_MMQGX || p->phase == PH_PREPH) {   // transposed activations of group n (gate/up input, down input)
        const MtGroup & G = p->groups[n];
        const bool gx = p->phase == PH_MMQGX;
        const std::vector<YM> & gx_src = is_kt(G.lay->gt) ? p->ymx_kt : p->ymx;
        for (int v = 0; v < 2; ++v) {
            if (8 * v >= G.n) break;
            const YM * tok[8];
            for (int l = 0; l < 8; ++l) {
                const int t = 8 * v + l;
                tok[l] = t >= G.n ? nullptr : gx ? &gx_src[size_t(p->stok[G.s0 + t]) * (D / 32)] : &p->ymh[size_t(G.s0 + t) * (F / 32)];
            }
            mmq_build((gx ? p->gix : p->gih)[2 * size_t(n) + v], tok, gx ? D / 32 : F / 32);
        }
        return;
    }
    const int ngr = (int) p->groups.size();   // chunk-major as work_mt
    const int gi = n % ngr, start = 32 * (n / ngr);
    const MtGroup & G = p->groups[gi];
    const Layout & L = *G.lay;
    const YM * ys[TT];
    MmqPlan plans[TT];
    if (p->phase == PH_MTGU) {
        const int c = n / ngr;
        const size_t rb = row_bytes(L.gt, NBG);
        const std::vector<YM> & x_src = is_kt(L.gt) ? p->ymx_kt : p->ymx;
        for (int t = 0; t < G.n; ++t) {
            ys[t] = &x_src[size_t(p->stok[G.s0 + t]) * (D / 32)];
            plans[t] = (p->mmq_id && (L.gt == IQ3KT || L.gt == IQ4KT))
                ? MmqPlan{ 1, { 0 }, { NBG } }
                : mmq_plan(p->mmq_T, p->mmq_nch, p->sz[G.s0 + t], start / 128, p->sjt[G.s0 + t], F, NBG);
        }
        alignas(32) float g[TT * 32], u[TT * 32];
        row_task_mmq(L.gt, G.rec + size_t(start) * rb, rb, 32, &p->gix[2 * size_t(gi)], G.n, ys, plans, g);
        row_task_mmq(L.gt, G.rec + L.gsz + size_t(start) * rb, rb, 32, &p->gix[2 * size_t(gi)], G.n, ys, plans, u);
        swiglu_prefetch(g, 32 * G.n, p->mt);
        for (int t = 0; t < G.n; ++t) {
            float h[32];
            for (int i = 0; i < 32; i++) h[i] = swiglu_clamp_unary(g[32 * t + i], u[32 * t + i], p->mt);
            if (is_kt(L.dt)) quant_kt_mmq(h, p->ymh[size_t(G.s0 + t) * (F / 32) + c], p->mt);
            else quant_mmq(h, p->ymh[size_t(G.s0 + t) * (F / 32) + c], p->mt);
        }
    } else {   // PH_MTDN
        const size_t rb = row_bytes(L.dt, NBD);
        for (int t = 0; t < G.n; ++t) {
            ys[t] = &p->ymh[size_t(G.s0 + t) * (F / 32)];
            plans[t] = (p->mmq_id && (L.dt == IQ3KT || L.dt == IQ4KT))
                ? MmqPlan{ 1, { 0 }, { NBD } }
                : mmq_plan(p->mmq_T, p->mmq_nch, p->sz[G.s0 + t], start / 128, p->sjt[G.s0 + t], D, NBD);
        }
        alignas(32) float o[TT * 32];
        row_task_mmq(L.dt, G.rec + 2 * L.gsz + size_t(start) * rb, rb, 32, &p->gih[2 * size_t(gi)], G.n, ys, plans, o);
        for (int t = 0; t < G.n; ++t) memcpy(p->sout[G.s0 + t] + start, o + 32 * t, 32 * 4);
    }
}
static void work_mt(Pool * p) {
    const bool moe = p->moe;
    for (int n; (n = p->next.fetch_add(1, std::memory_order_relaxed)) < p->ntasks;) {
        if (p->mmq) { work_mmq(p, n); continue; }
        if (p->phase == PH_PREPX) {
            const int t = p->prep[n];
            Q8 * q = &p->mqx[size_t(t) * (D / 32)];
            for (int b = 0; b < D / 32; b++) quant(p->mx + size_t(t) * D + 32 * b, q[b], p->mt);
            prepare(p->mix[t], q, NBG);
        } else if (p->phase == PH_PREPH) {
            prepare(p->mih[n], &p->mqh[size_t(n) * (F / 32)], NBD);
        } else if (p->phase == PH_MTGU) {
            const int ngr = (int) p->groups.size();   // chunk-major: a chunk's groups run together, its rows stay cached
            const MtGroup & G = p->groups[n % ngr];
            const int c = n / ngr, start = 32 * c;
            const Layout & L = *G.lay;
            const RowInput * ys[TT]; const Q8 * qs[TT];
            for (int t = 0; t < G.n; ++t) { const int tok = p->stok[G.s0 + t]; ys[t] = &p->mix[tok]; qs[t] = &p->mqx[size_t(tok) * (D / 32)]; }
            const size_t rb = row_bytes(L.gt, NBG);
            alignas(32) float g[TT * 32], u[TT * 32];
            if (G.n == 1) {   // one token: the single-token rows (nothing to amortise)
                row_task(true, L.gt, G.rec + size_t(start) * rb, rb, 32, ys[0], qs[0], moe, g);
                row_task(true, L.gt, G.rec + L.gsz + size_t(start) * rb, rb, 32, ys[0], qs[0], moe, u);
            } else {
                row_task_mt(true, L.gt, G.rec + size_t(start) * rb, rb, 32, ys, qs, G.n, moe, g);
                row_task_mt(true, L.gt, G.rec + L.gsz + size_t(start) * rb, rb, 32, ys, qs, G.n, moe, u);
            }
            swiglu_prefetch(g, 32 * G.n, p->mt);
            for (int t = 0; t < G.n; ++t) {
                float h[32];
                for (int i = 0; i < 32; i++) h[i] = swiglu_clamp(g[32 * t + i], u[32 * t + i], p->mt);
                quant(h, p->mqh[size_t(G.s0 + t) * (F / 32) + c], p->mt);
            }
        } else {   // PH_MTDN
            const int ngr = (int) p->groups.size();
            const MtGroup & G = p->groups[n % ngr];
            const int start = 32 * (n / ngr);
            const Layout & L = *G.lay;
            const RowInput * ys[TT]; const Q8 * qs[TT];
            for (int t = 0; t < G.n; ++t) { ys[t] = &p->mih[G.s0 + t]; qs[t] = &p->mqh[size_t(G.s0 + t) * (F / 32)]; }
            const size_t rb = row_bytes(L.dt, NBD);
            alignas(32) float o[TT * 32];
            if (G.n == 1) row_task(false, L.dt, G.rec + 2 * L.gsz + size_t(start) * rb, rb, 32, ys[0], qs[0], moe, o);
            else row_task_mt(false, L.dt, G.rec + 2 * L.gsz + size_t(start) * rb, rb, 32, ys, qs, G.n, moe, o);
            for (int t = 0; t < G.n; ++t) memcpy(p->sout[G.s0 + t] + start, o + 32 * t, 32 * 4);
        }
    }
}
static void work(Pool * p) {
    if (p->phase >= PH_PREPX) { work_mt(p); return; }
    const int chunks = p->phase ? D / 32 : F / 32;
    for (int n; (n = p->next.fetch_add(1, std::memory_order_relaxed)) < p->k * chunks;) {
        const int e = n / chunks, start = (n % chunks) * 32;
        const Pair & v = p->pr[e];
        const Layout & L = *v.lay;
        const bool moe = p->moe;
        if (!p->phase) {
            const size_t rb = row_bytes(L.gt, NBG);
            float g[32], u[32];
            row_task(true, L.gt, v.rec + size_t(start) * rb, rb, 32, &p->ix[v.tok], p->qx[v.tok], moe, g);
            row_task(true, L.gt, v.rec + L.gsz + size_t(start) * rb, rb, 32, &p->ix[v.tok], p->qx[v.tok], moe, u);
            for (int i = 0; i < 32; i++) p->h[e][start + i] = swiglu_clamp(g[i], u[i], p->mt);
            quant(p->h[e] + start, p->qh[e][start / 32], p->mt);
        } else {
            const size_t rb = row_bytes(L.dt, NBD);
            row_task(false, L.dt, v.rec + 2 * L.gsz + size_t(start) * rb, rb, 32, &p->ih[e], p->qh[e], moe, v.out + start);
        }
    }
}
__attribute__((noinline)) static void prefault_stack() {
    volatile uint8_t pages[192 * 1024];   // the multi-token tasks keep ~50 KB of accumulators and rows on the stack
    for (size_t i = 0; i < sizeof pages; i += 4096) pages[i] = 0;
}
static Pool * pool_create(const mufu_tables & mt, const std::vector<int> & cpus, int spin_us) {
    auto * p = new Pool;
    memset(p->qx, 0, sizeof p->qx); memset(p->qh, 0, sizeof p->qh); memset(p->h, 0, sizeof p->h);
    memset((void *) p->ix, 0, sizeof p->ix); memset((void *) p->ih, 0, sizeof p->ih);
    p->mt = mt;
    const int n = (int) cpus.size();
    for (int i = 0; i < n; i++) {
        const int cpu = cpus[i];
        p->threads.emplace_back([p, cpu, spin_us] {
            if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
            prefault_stack();
            {   // touch every row kernel once (code pages, before the first request)
                static RowInput in{}; uint8_t raw[4 + 16 * 210]{};
                volatile float r = 0;
                for (int ty : { Q4K, Q5K, IQ2XS, IQ3XXS, IQ3KT, IQ4KT }) for (bool m : { false, true }) { r = row_gu<false>(ty, raw, &in, m); r = row_gu<true>(ty, raw, &in, m); }
                for (int ty : { Q5K, Q6K, IQ3XXS, IQ4XS, IQ3KT, IQ4KT }) for (bool m : { false, true }) { r = row_dn<false>(ty, raw, &in, m); r = row_dn<true>(ty, raw, &in, m); }
                const RowInput * ys[1] = { &in };
                float o[32];
                for (int ty : { Q4K, Q5K, IQ2XS, IQ3XXS, IQ3KT, IQ4KT }) for (bool m : { false, true }) { row_gu_mt<false>(ty, raw, 0, ys, 1, m, o); row_gu_mt<true>(ty, raw, 0, ys, 1, m, o); }
                for (int ty : { Q5K, Q6K, IQ3XXS, IQ4XS, IQ3KT, IQ4KT }) for (bool m : { false, true }) { row_dn_mt<false>(ty, raw, 0, ys, 1, m, o); row_dn_mt<true>(ty, raw, 0, ys, 1, m, o); }
                (void) r;
            }
            errno = 0;
            int last = 0;
            auto idle = std::chrono::steady_clock::now();
            p->ready.fetch_add(1, std::memory_order_release);
            for (;;) {
                const int ep = p->epoch.load(std::memory_order_acquire);
                if (ep == last) {
                    if (spin_us < 0 || std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - idle).count() < spin_us) {
                        _mm_pause();
                        continue;
                    }
                    syscall(SYS_futex, reinterpret_cast<int *>(&p->epoch), FUTEX_WAIT_PRIVATE, last, nullptr, nullptr, 0);
                    continue;
                }
                last = ep;
                if (p->stop) return;
                work(p);
                p->done.fetch_add(1, std::memory_order_release);
                idle = std::chrono::steady_clock::now();
            }
        });
    }
    while (p->ready.load(std::memory_order_acquire) != n) _mm_pause();
    return p;
}
static void pool_run(Pool * p, const float * x, int ntok, const Pair * pairs, int k) {
    p->k = k;
    p->ntok = ntok;
    for (int i = 0; i < k; i++) p->pr[i] = pairs[i];
    for (int t = 0; t < ntok; t++) {
        for (int b = 0; b < D / 32; b++) quant(x + size_t(t) * D + 32 * b, p->qx[t][b], p->mt);
        prepare(p->ix[t], p->qx[t], NBG);
    }
    for (int phase = 0; phase < 2; phase++) {
        if (phase) for (int i = 0; i < k; ++i) prepare(p->ih[i], p->qh[i], NBD);
        p->phase = phase;
        p->next.store(0, std::memory_order_relaxed);
        p->done.store(0, std::memory_order_relaxed);
        p->epoch.fetch_add(1, std::memory_order_release);
        syscall(SYS_futex, reinterpret_cast<int *>(&p->epoch), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
        work(p);
        while (p->done.load(std::memory_order_acquire) != (int) p->threads.size()) _mm_pause();
    }
}
static void run_phase(Pool * p, int phase, int ntasks) {
    p->phase = phase;
    p->ntasks = ntasks;
    p->next.store(0, std::memory_order_relaxed);
    p->done.store(0, std::memory_order_relaxed);
    p->epoch.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, reinterpret_cast<int *>(&p->epoch), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
    work(p);
    while (p->done.load(std::memory_order_acquire) != (int) p->threads.size()) _mm_pause();
}
// Multi-token request: x = ntok tokens (ntok <= MT_TOK), np pairs in request order; a pair with rec == nullptr is
// skipped (the caller fills its row). Every token a pair uses is quantised once. Then each run of consecutive pairs on
// the same record (the engine sends a record's tokens together) is computed with the record decoded once per TT
// tokens, in sub-runs of at most MT_SLOTS pairs; after each run, done(ctx, end) reports that the rows of pairs
// [0, end) are final, so a server can send them while the rest computes (done returning false stops the request
// there, e.g. when the client is gone). Pairs that are not grouped make shorter runs
// (down to one pair each): slower, the same rows. Each pair's row equals what pool_run gives for that pair alone.
// Allocates only when a request is larger than any before.
typedef bool (*mt_done_fn)(void * ctx, int end);   // false: stop (the remaining rows are not computed)
static void pool_run_mt(Pool * p, const float * x, int ntok, const Pair * pairs, int np, mt_done_fn done = nullptr, void * ctx = nullptr) {
    if (p->mmq) {
        if (p->ymx.size() < size_t(ntok) * (D / 32)) p->ymx.resize(size_t(ntok) * (D / 32));
        if (p->ymx_kt.size() < size_t(ntok) * (D / 32)) p->ymx_kt.resize(size_t(ntok) * (D / 32));
        if (p->ymh.empty()) { p->ymh.resize(size_t(MT_SLOTS) * (F / 32)); p->gix.resize(2 * MT_GROUPS); p->gih.resize(2 * MT_GROUPS); p->sz.resize(MT_SLOTS); p->sjt.resize(MT_SLOTS); }
    } else if ((int) p->mix.size() < ntok) { p->mix.resize(ntok); p->mqx.resize(size_t(ntok) * (D / 32)); }
    if (p->stok.empty()) { p->mih.resize(MT_SLOTS); p->mqh.resize(size_t(MT_SLOTS) * (F / 32)); p->stok.resize(MT_SLOTS); p->sout.resize(MT_SLOTS); p->groups.reserve(MT_SLOTS); }
    static thread_local std::vector<char> used;
    p->mx = x;
    used.assign(ntok, 0);
    p->prep.clear();
    p->mmq_need_k = false;
    p->mmq_need_kt = false;
    for (int i = 0; i < np; ++i) {
        if (pairs[i].rec) {
            if (!used[pairs[i].tok]) { used[pairs[i].tok] = 1; p->prep.push_back(pairs[i].tok); }
            if (is_kt(pairs[i].lay->gt)) p->mmq_need_kt = true;
            else p->mmq_need_k = true;
        }
    }
    if (!p->prep.empty()) run_phase(p, PH_PREPX, (int) p->prep.size());
    int i = 0;
    while (i < np) {
        if (!pairs[i].rec) { ++i; if (done && !done(ctx, i)) return; continue; }
        int e = i;
        while (e < np && pairs[e].rec == pairs[i].rec) ++e;
        while (i < e) {   // one sub-run of this record's run
            p->groups.clear();
            int ns = 0;
            while (i < e && ns < MT_SLOTS) {
                MtGroup G{ pairs[i].rec, pairs[i].lay, ns, 0 };
                while (i < e && G.n < TT && ns < MT_SLOTS) {
                    p->stok[ns] = pairs[i].tok; p->sout[ns] = pairs[i].out;
                    if (p->mmq) { p->sz[ns] = pairs[i].z; p->sjt[ns] = pairs[i].jt; }
                    ++ns; ++G.n; ++i;
                }
                p->groups.push_back(G);
            }
            const int ng = (int) p->groups.size();
            if (p->mmq) run_phase(p, PH_MMQGX, ng);
            run_phase(p, PH_MTGU, ng * (F / 32));
            run_phase(p, PH_PREPH, p->mmq ? ng : ns);
            run_phase(p, PH_MTDN, ng * (D / 32));
        }
        if (done && !done(ctx, i)) return;
    }
}

static std::vector<int> parse_cpus(const char * s) {
    std::vector<int> v;
    if (!s || !*s) { for (int i = 0; i < 4; i++) v.push_back(-1); return v; }
    while (*s) {
        char * e; long a = strtol(s, &e, 10), b = a;
        if (*e == '-') b = strtol(e + 1, &e, 10);
        for (long i = a; i <= b; i++) v.push_back((int) i);
        s = *e == ',' ? e + 1 : e;
    }
    return v;
}
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint8_t * read_file(const char * path, size_t & n) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st {};
    fstat(fd, &st);
    n = (size_t) st.st_size;
    uint8_t * p = alloc_huge(n);
    size_t got = 0;
    while (got < n) {
        const size_t want = std::min(n - got, (size_t) 256 << 20);
        ssize_t r = read(fd, p + got, want);
        if (r <= 0) { perror("read"); exit(1); }
        posix_fadvise(fd, (off_t) got, r, POSIX_FADV_DONTNEED);
        got += (size_t) r;
    }
    close(fd);
    return p;
}
static bool layout_arg(const char * g, const char * d, Layout & L) {
    if (!make_layout(atoi(g), atoi(d), L)) { fprintf(stderr, "unsupported types %s/%s (K: 12|13 / 13|14; KT: 154|155 / 154|155; IQ: 17/18, 17/23, 18/23)\n", g, d); return false; }
    return true;
}

static int cmd_check(Pool * pool, const char * recs, const Layout & L, const char * frb) {
    size_t nr, nf;
    uint8_t * R = read_file(recs, nr);
    uint8_t * B = read_file(frb, nf);
    if (nr != 8 * L.rec) { fprintf(stderr, "recs8 size %zu != %zu\n", nr, 8 * L.rec); return 1; }
    const int * hdr = (const int *) B;
    if (nf < 12) { fprintf(stderr, "%s: shorter than its 12-byte header\n", frb); return 1; }
    const int nc = hdr[0], T = hdr[1], NE = hdr[2];
    if (nc < 1 || T < 1 || T > TMAX || NE != 8) { fprintf(stderr, "%s: bad header (cases %d, T %d, experts %d; need cases >= 1, T 1..%d, 8 experts)\n", frb, nc, T, NE, TMAX); return 1; }
    if (nf != 12 + size_t(nc) * T * (D * 4 + NE * 4 + size_t(NE) * D * 4)) { fprintf(stderr, "%s: size %zu does not match its header\n", frb, nf); return 1; }
    const uint8_t * c = B + 12;
    std::vector<float> out((size_t) T * NE * D);
    long rows = 0, bad = 0, badv = 0;
    double tsum = 0;
    for (int ci = 0; ci < nc; ci++) {
        const float * x = (const float *) c; c += size_t(T) * D * 4;
        const int * ids = (const int *) c; c += size_t(T) * NE * 4;
        const float * ref = (const float *) c; c += size_t(T) * NE * D * 4;
        std::vector<Pair> pr;
        for (int i = 0; i < T * NE; i++)
            if (ids[i] < 0 || ids[i] >= NE) { fprintf(stderr, "%s: case %d: record id %d outside 0..%d\n", frb, ci, ids[i], NE - 1); return 1; }
        for (int t = 0; t < T; t++) for (int j = 0; j < NE; j++) pr.push_back({ R + size_t(ids[t * NE + j]) * L.rec, &L, t, out.data() + pr.size() * D });
        const int k = (int) pr.size();
        double t0 = now_us();
        for (int o = 0; o < k; o += KMAX) pool_run(pool, x, T, pr.data() + o, std::min(KMAX, k - o));
        tsum += now_us() - t0;
        for (int i = 0; i < k; i++) {
            const float * a = pr[i].out, * b = ref + size_t(i) * D;
            int nb = 0;
            for (int j = 0; j < D; j++) nb += bits(a[j]) != bits(b[j]);
            rows++;
            if (nb) {
                if (bad < 5) {
                    int j = 0; while (bits(a[j]) == bits(b[j])) j++;
                    fprintf(stderr, "case %d pair %d (tok %d rec %d): %d values differ, first [%d] %.9g vs ref %.9g\n", ci, i, pr[i].tok, ids[i], nb, j, a[j], b[j]);
                }
                bad++; badv += nb;
            }
        }
    }
    printf("check %s (types %d/%d/%d, %s order, %s rows): %d cases T=%d, %ld rows, %ld rows differ (%ld values), %.1f us per case, %ld row tasks redone with cleans\n", frb, L.gt, L.gt, L.dt,
           pool->moe ? "one-warp MoE" : "four-warp", use_ref ? "scalar reference" : "AVX2/VNNI", nc, T, rows, bad, badv, tsum / nc, unchecked_redo.load());
    return bad ? 2 : 0;
}

static int cmd_bench(Pool * pool, const char * recs, const Layout & L, int k, int ntok, int reps) {
    if (k < 1 || k > KMAX || ntok < 1 || ntok > TMAX || reps < 1) {
        fprintf(stderr, "usage: f53q bench recs8 gtype dtype k ntok reps   (k 1..%d, ntok 1..%d, reps >= 1)\n", KMAX, TMAX);
        return 1;
    }
    size_t nr;
    uint8_t * R = read_file(recs, nr);
    if (nr < 8 * L.rec) { fprintf(stderr, "recs8 size %zu < %zu\n", nr, 8 * L.rec); return 1; }
    std::vector<float> x((size_t) TMAX * D), out((size_t) KMAX * D);
    for (size_t i = 0; i < x.size(); i++) x[i] = float((i * 2654435761u) % 2001) / 1000.0f - 1.0f;
    Pair pr[KMAX];
    for (int i = 0; i < k; i++) pr[i] = { R + size_t(i % 8) * L.rec, &L, i % ntok, out.data() + size_t(i) * D };
    std::vector<double> t;
    for (int r = 0; r < reps; r++) { double t0 = now_us(); pool_run(pool, x.data(), ntok, pr, k); t.push_back(now_us() - t0); }
    std::sort(t.begin(), t.end());
    printf("bench %d/%d/%d %s k=%d ntok=%d: p50 %.0f us p90 %.0f us min %.0f us (%.0f us per pair, %.2f GB/s of records, %ld row tasks redone with cleans)\n", L.gt, L.gt, L.dt, pool->moe ? "moe" : "4w", k, ntok,
           t[t.size() / 2], t[t.size() * 9 / 10], t[0], t[t.size() / 2] / k, k * (double) L.rec / t[t.size() / 2] / 1e3, unchecked_redo.load());
    return 0;
}

static int cmd_dump(Pool * pool, const char * recs, const Layout & L, const char * outp, int T, int nc) {
    size_t nr;
    uint8_t * R = read_file(recs, nr);
    if (nr != 8 * L.rec || T < 1 || T > TMAX) { fprintf(stderr, "recs8 size %zu != %zu or bad T\n", nr, 8 * L.rec); return 1; }
    FILE * o = fopen(outp, "wb");
    if (!o) { perror(outp); return 1; }
    const int NE = 8, hdr[3] = { nc, T, NE };
    fwrite(hdr, 4, 3, o);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    std::vector<float> x((size_t) T * D), out((size_t) T * NE * D);
    std::vector<int> ids((size_t) T * NE);
    const float scales[] = { 0.02f, 0.1f, 0.3f, 1.0f, 2.0f, 5.0f, 20.0f };
    for (int c = 0; c < nc; c++) {
        for (auto & v : x) {   // roughly normal: sum of four uniforms
            float u = 0; for (int k = 0; k < 4; k++) u += float(rnd() >> 40) / float(1 << 24) - 0.5f;
            v = u * 1.7320508f * scales[c % 7];
        }
        if (c % 11 == 5) for (int i = 0; i < T * D; i += 3) x[i] = 0.0f;
        if (c % 13 == 7) x[rnd() % (T * D)] = 300.0f;
        std::vector<Pair> pr;
        for (int t = 0; t < T; t++) {
            int p[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            for (int k = 7; k > 0; k--) std::swap(p[k], p[rnd() % (k + 1)]);
            for (int k = 0; k < NE; k++) { ids[t * NE + k] = p[k]; pr.push_back({ R + size_t(p[k]) * L.rec, &L, t, out.data() + pr.size() * D }); }
        }
        for (size_t o2 = 0; o2 < pr.size(); o2 += KMAX) pool_run(pool, x.data(), T, pr.data() + o2, std::min<int>(KMAX, (int) (pr.size() - o2)));
        fwrite(x.data(), 4, x.size(), o);
        fwrite(ids.data(), 4, ids.size(), o);
        fwrite(out.data(), 4, out.size(), o);
    }
    fclose(o);
    fprintf(stderr, "wrote %d cases, T=%d, %s order, %s rows\n", nc, T, pool->moe ? "one-warp MoE" : "four-warp", use_ref ? "scalar reference" : "AVX2/VNNI");
    return 0;
}

// random activations as cmd_dump makes them (case c picks the scale; some cases with zeros or one outlier)
static void rand_x(std::vector<float> & x, int c, uint64_t & s) {
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    const float scales[] = { 0.02f, 0.1f, 0.3f, 1.0f, 2.0f, 5.0f, 20.0f };
    for (auto & v : x) {
        float u = 0; for (int k = 0; k < 4; k++) u += float(rnd() >> 40) / float(1 << 24) - 0.5f;
        v = u * 1.7320508f * scales[c % 7];
    }
    if (c % 3 == 1) for (size_t i = 0; i < x.size(); i += 3) x[i] = 0.0f;
    if (c % 3 == 2) x[rnd() % x.size()] = 300.0f;
}
// multi-token path against the single-token path, token by token: T tokens, each routed to a random subset of the
// 8 records (record r taken with probability (9 - r) / 9, so group sizes range from about T to about T / 9), pairs
// grouped by record (even cases) or shuffled (odd cases); both row orders; every byte compared
static int cmd_checkmt(Pool * pool, const char * recs, const Layout & L, int ncase) {
    if (ncase < 1) { fprintf(stderr, "checkmt: cases must be >= 1\n"); return 1; }
    size_t nr;
    uint8_t * R = read_file(recs, nr);
    if (nr != 8 * L.rec) { fprintf(stderr, "recs8 size %zu != %zu\n", nr, 8 * L.rec); return 1; }
    uint64_t s = 0x2545f4914f6cdd1dull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    long total_rows = 0, total_bad = 0, total_bytes = 0;
    int fail = 0;
    for (int moe = 0; moe < 2; ++moe) {
        pool->moe = moe;
        for (int T : { 2, 7, 16, 57, 64, 150 }) {
            long rows = 0, badrows = 0, badbytes = 0; double tm = 0, ts = 0;
            for (int c = 0; c < ncase; ++c) {
                std::vector<float> x((size_t) T * D);
                rand_x(x, c + T, s);
                std::vector<Pair> pr;
                for (int t = 0; t < T; ++t) {
                    bool any = false;
                    for (int r = 0; r < 8; ++r) if (rnd() % 9 < uint64_t(9 - r)) { pr.push_back({ R + size_t(r) * L.rec, &L, t, nullptr }); any = true; }
                    if (!any) pr.push_back({ R + size_t(rnd() % 8) * L.rec, &L, t, nullptr });
                }
                // odd cases: shuffled request order (the not-grouped fallback); even cases: grouped by record, records
                // ascending, as the engine sends them
                if (c % 2) for (size_t k = pr.size() - 1; k > 0; --k) std::swap(pr[k], pr[rnd() % (k + 1)]);
                else std::stable_sort(pr.begin(), pr.end(), [](const Pair & a, const Pair & b) { return a.rec < b.rec; });
                const size_t np = pr.size();
                std::vector<float> om(np * D, -1.0f), os(np * D, -2.0f);
                for (size_t k = 0; k < np; ++k) pr[k].out = om.data() + k * D;
                struct Ends { int last, bad; } ends{ 0, 0 };
                auto on_done = [](void * c, int end) { auto * e = (Ends *) c; e->bad |= end < e->last; e->last = end; return true; };
                double t0 = now_us();
                pool_run_mt(pool, x.data(), T, pr.data(), (int) np, on_done, &ends);
                tm += now_us() - t0;
                if (ends.bad || ends.last != (int) np) { fprintf(stderr, "T %d case %d: progress reports out of order or short (%d of %zu)\n", T, c, ends.last, np); badrows++; }
                t0 = now_us();
                for (size_t k = 0; k < np; ++k) {   // single-token reference: each pair alone, its token as token 0
                    Pair q = pr[k]; q.tok = 0; q.out = os.data() + k * D;
                    pool_run(pool, x.data() + size_t(pr[k].tok) * D, 1, &q, 1);
                }
                ts += now_us() - t0;
                for (size_t k = 0; k < np; ++k) {
                    const uint8_t * a = (const uint8_t *) (om.data() + k * D), * b = (const uint8_t *) (os.data() + k * D);
                    int nb = 0;
                    for (int j = 0; j < D * 4; ++j) nb += a[j] != b[j];
                    rows++;
                    if (nb) {
                        if (badrows < 5) fprintf(stderr, "T %d case %d pair %zu (tok %d): %d bytes differ\n", T, c, k, pr[k].tok, nb);
                        badrows++; badbytes += nb;
                    }
                }
            }
            printf("checkmt types %d/%d/%d %s order T=%3d: %d cases, %5ld rows, %ld rows differ, %ld differing bytes (multi-token %.0f us, single-token %.0f us per case)\n", L.gt, L.gt, L.dt,
                   moe ? "one-warp MoE" : "four-warp", T, ncase, rows, badrows, badbytes, tm / ncase, ts / ncase);
            total_rows += rows; total_bad += badrows; total_bytes += badbytes;
            fail |= badrows != 0;
        }
    }
    printf("checkmt %s (%s rows): %ld rows, %ld differ, %ld differing bytes, %ld row tasks redone with cleans\n", fail ? "FAILED" : "passed",
           use_ref ? "scalar reference" : always_clean ? "cleaned" : "AVX2/VNNI", total_rows, total_bad, total_bytes, unchecked_redo.load());
    return fail ? 2 : 0;
}
// MMQ order against the GB10's prompt-batch rows (flashrow_mmq.cpp dumps): per case the sampled tokens' pairs, grouped
// by record, through the multi-token path in the MMQ order of a T-token launch over the dump's 8 expert channels
// (z = record index). Every byte of every row is compared. A launch that splits K and has more than one column tile
// needs each token's rank in its expert, which the dump does not hold: such a dump is refused, not guessed at.
static int cmd_checkmmq(Pool * pool, const char * recs, const Layout & L, const char * dump) {
    if (!has_mmq(L)) { fprintf(stderr, "checkmmq: types %d/%d have no MMQ-order rows\n", L.gt, L.dt); return 1; }
    size_t nr, nf;
    uint8_t * R = read_file(recs, nr);
    uint8_t * B = read_file(dump, nf);
    if (nr != 8 * L.rec) { fprintf(stderr, "recs8 size %zu != %zu\n", nr, 8 * L.rec); return 1; }
    if (nf < 20) { fprintf(stderr, "%s: shorter than its header\n", dump); return 1; }
    const int * hdr = (const int *) B;
    const int nc = hdr[0], S = hdr[1], K = hdr[2], NE = hdr[3], T = hdr[4];
    if (nc < 1 || S < 1 || S > MT_TOK || K < 1 || K > 8 || NE != 8 || T < S || !mmq_launch_ok(T, NE)) { fprintf(stderr, "%s: bad header %d %d %d %d %d\n", dump, nc, S, K, NE, T); return 1; }
    const size_t per_tok = 4 + size_t(D) * 4 + size_t(K) * 4 + size_t(K) * D * 4;
    if (nf != 20 + size_t(nc) * (32 + S * per_tok)) { fprintf(stderr, "%s: size %zu does not match its header\n", dump, nf); return 1; }
    const int J = mmq_jbest(T), ntx = (T + J - 1) / J;
    const bool split_g = !mmq_tiled(T, NE, F), split_d = !mmq_tiled(T, NE, D);
    if ((split_g || split_d) && ntx > 1) {   // the column tile (rank / J) then changes the pieces, and ranks are not in the dump
        fprintf(stderr, "%s: T=%d splits K with %d column tiles; the dump has no per-expert ranks, so it cannot be checked\n", dump, T, ntx);
        return 1;
    }
    const uint8_t * c = B + 20;
    long rows = 0, bad = 0, badb = 0; int64_t maxulp = 0; double tsum = 0;
    std::vector<float> x((size_t) S * D), out((size_t) S * K * D);
    for (int ci = 0; ci < nc; ci++) {
        const int * cnt = (const int *) c; c += 32;
        const uint8_t * toks = c; c += S * per_tok;
        std::vector<Pair> pr;
        std::vector<const float *> ref;
        for (int s = 0; s < S; ++s) {
            const uint8_t * q = toks + s * per_tok;
            memcpy(&x[(size_t) s * D], q + 4, size_t(D) * 4);
            const int * ids = (const int *) (q + 4 + size_t(D) * 4);
            const float * o = (const float *) (q + 4 + size_t(D) * 4 + size_t(K) * 4);
            for (int k = 0; k < K; ++k) {
                if (ids[k] < 0 || ids[k] >= NE || cnt[ids[k]] < 1) { fprintf(stderr, "%s: case %d: bad record id %d\n", dump, ci, ids[k]); return 1; }
                Pair p{ R + size_t(ids[k]) * L.rec, &L, s, out.data() + pr.size() * D };
                p.z = ids[k]; p.jt = 0;
                pr.push_back(p); ref.push_back(o + size_t(k) * D);
            }
        }
        std::vector<int> ord(pr.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int) i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return pr[a].z < pr[b].z; });
        std::vector<Pair> sorted;
        for (int i : ord) sorted.push_back(pr[i]);
        pool->mmq = true; pool->mmq_id = true; pool->mmq_T = T; pool->mmq_nch = NE;
        const double t0 = now_us();
        pool_run_mt(pool, x.data(), S, sorted.data(), (int) sorted.size());
        tsum += now_us() - t0;
        pool->mmq = false;
        pool->mmq_id = false;
        for (size_t i = 0; i < pr.size(); ++i) {
            const uint8_t * a = (const uint8_t *) pr[i].out, * b = (const uint8_t *) ref[i];
            int nb = 0;
            for (int j = 0; j < D * 4; ++j) nb += a[j] != b[j];
            for (int j = 0; j < D; ++j) {
                const uint32_t ua = bits(pr[i].out[j]), ub = bits(ref[i][j]);
                if (ua == ub) continue;
                auto ord32 = [](uint32_t u) { return (u >> 31) ? -int64_t(u & 0x7fffffffu) : int64_t(u); };
                maxulp = std::max<int64_t>(maxulp, std::llabs(ord32(ua) - ord32(ub)));
            }
            rows++;
            if (nb) {
                if (bad < 5) {
                    int j = 0; while (bits(pr[i].out[j]) == bits(ref[i][j])) j++;
                    fprintf(stderr, "case %d sample %d rec %d (count %d): %d bytes differ, first [%d] %.9g vs GB10 %.9g\n", ci, pr[i].tok, pr[i].z, cnt[pr[i].z], nb, j, pr[i].out[j], ref[i][j]);
                }
                bad++; badb += nb;
            }
        }
    }
    printf("checkmmq %s (types %d/%d/%d, %s rows): %d cases T=%d K=%d (J=%d, gate/up %s, down %s), %ld rows, %ld rows differ, %ld differing bytes, max ulp %lld, %.0f us per case, %ld row tasks redone\n",
           dump, L.gt, L.gt, L.dt, use_ref ? "scalar reference" : always_clean ? "cleaned" : "AVX2/VNNI", nc, T, K, J, split_g ? "stream-k" : "tiled", split_d ? "stream-k" : "tiled",
           rows, bad, badb, (long long) maxulp, tsum / nc, unchecked_redo.load());
    return bad ? 2 : 0;
}
// tokens per second per expert record: 8 records (DRAM, as in service), each with the same T tokens, one request;
// against the single-token path's p50 per pair (8 pairs of the 8 records, ntok 1)
static int cmd_benchmt(Pool * pool, const char * recs, const Layout & L, int reps) {
    if (env_mmq && !has_mmq(L)) { fprintf(stderr, "benchmt: types %d/%d have no MMQ-order rows\n", L.gt, L.dt); return 1; }
    size_t nr;
    uint8_t * R = read_file(recs, nr);
    if (nr < 8 * L.rec || reps < 1) { fprintf(stderr, "recs8 size %zu < %zu or reps < 1\n", nr, 8 * L.rec); return 1; }
    uint64_t s = 0x9e3779b97f4a7c15ull;
    std::vector<float> x((size_t) 64 * D), out((size_t) 8 * 64 * D);
    rand_x(x, 3, s);
    auto p50 = [](std::vector<double> & t) { std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    double single;
    {
        Pair pr[8];
        for (int i = 0; i < 8; i++) pr[i] = { R + size_t(i) * L.rec, &L, 0, out.data() + size_t(i) * D };
        std::vector<double> t;
        for (int r = 0; r < reps; r++) { double t0 = now_us(); pool_run(pool, x.data(), 1, pr, 8); t.push_back(now_us() - t0); }
        single = p50(t) / 8;
    }
    printf("benchmt types %d/%d/%d %s order, record %.2f MB: single-token path %.0f us per pair (%.2f GB/s of records)\n", L.gt, L.gt, L.dt,
           env_mmq ? "MMQ (8 channels, multi-token rows)" : pool->moe ? "one-warp MoE" : "four-warp",
           L.rec / 1e6, single, L.rec / single / 1e3);
    printf("%4s %12s %14s %16s %14s %10s\n", "T", "request p50", "per record", "tokens/s/record", "records GB/s", "speed-up");
    for (int T : { 1, 8, 32, 57, 64 }) {
        std::vector<Pair> pr;
        for (int r = 0; r < 8; ++r) for (int t = 0; t < T; ++t) { Pair q{ R + size_t(r) * L.rec, &L, t, out.data() + pr.size() * D }; q.z = r; q.jt = t / mmq_jbest(T); pr.push_back(q); }
        pool->mmq = env_mmq; pool->mmq_T = T; pool->mmq_nch = 8;
        std::vector<double> tv;
        for (int r = 0; r < reps; r++) { double t0 = now_us(); pool_run_mt(pool, x.data(), T, pr.data(), (int) pr.size()); tv.push_back(now_us() - t0); }
        pool->mmq = false;
        const double t = p50(tv), per = t / 8;
        printf("%4d %9.0f us %11.0f us %16.0f %14.2f %9.2fx\n", T, t, per, T / per * 1e6, 8 * L.rec / t / 1e3, T * single / per);
    }
    printf("row tasks redone with cleans: %ld\n", unchecked_redo.load());
    return 0;
}

static bool recv_all(int fd, void * buf, size_t n, int spin_us) {
    uint8_t * p = (uint8_t *) buf;
    size_t got = 0;
    double t_idle = now_us();
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, MSG_DONTWAIT);
        if (r > 0) { got += (size_t) r; t_idle = now_us(); continue; }
        if (r == 0) return false;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
        if (now_us() - t_idle > spin_us) { pollfd pf = { fd, POLLIN, 0 }; poll(&pf, 1, 100); }
        else _mm_pause();
    }
    return true;
}
static bool send_all(int fd, const void * buf, size_t n) {
    const uint8_t * p = (const uint8_t *) buf;
    while (n) { ssize_t r = send(fd, p, n, MSG_NOSIGNAL); if (r <= 0) { if (errno == EINTR) continue; return false; } p += r; n -= (size_t) r; }
    return true;
}

static int cmd_serve(Pool * pool, const char * recs, const char * idx, int port, int spin_us) {
    size_t nr;
    uint8_t * R = read_file(recs, nr);
    {   // lock as much of the records as RLIMIT_MEMLOCK allows (after the tables); the rest stays anonymous memory
        rlimit rl{}; getrlimit(RLIMIT_MEMLOCK, &rl);
        size_t lim = rl.rlim_cur == RLIM_INFINITY ? nr : (size_t) rl.rlim_cur;
        const size_t tables = (size_t(65) << 25) + (64u << 20);
        size_t want = lim > tables ? std::min(nr, (lim - tables) & ~size_t(4095)) : 0;
        const bool ok = want > 0 && mlock(R, want) == 0;
        fprintf(stderr, "f53q: locked %.1f of %.1f GB of records (memlock limit %.1f GB)\n", ok ? want / 1e9 : 0.0, nr / 1e9, lim / 1e9);
    }
    static const int pairs_ty[][2] = { { Q4K, Q5K }, { Q5K, Q6K }, { Q4K, Q6K }, { IQ3KT, IQ3KT }, { IQ3KT, IQ4KT }, { IQ4KT, IQ4KT },
                                       { IQ4KT, IQ3KT }, { IQ2XS, IQ3XXS }, { IQ2XS, IQ4XS }, { IQ3XXS, IQ4XS } };
    static Layout lays[sizeof pairs_ty / sizeof pairs_ty[0]];
    for (size_t i = 0; i < sizeof pairs_ty / sizeof pairs_ty[0]; ++i) make_layout(pairs_ty[i][0], pairs_ty[i][1], lays[i]);
    std::vector<const uint8_t *> by_gid(size_t(NLAYER) * NEXP, nullptr);
    std::vector<const Layout *> lay_gid(size_t(NLAYER) * NEXP, nullptr);
    FILE * f = fopen(idx, "r");
    if (!f) { perror(idx); return 1; }
    long gid; long long off; int gt, dt; size_t n = 0;
    while (fscanf(f, "%ld %lld %d %d", &gid, &off, &gt, &dt) == 4) {
        const Layout * L = nullptr;
        for (auto & l : lays) if (l.gt == gt && l.dt == dt) L = &l;
        if (!L || gid < 0 || gid >= NLAYER * NEXP || off < 0 || size_t(off) + L->rec > nr) { fprintf(stderr, "bad idx line %ld %lld %d %d\n", gid, off, gt, dt); return 1; }
        by_gid[(size_t) gid] = R + off; lay_gid[(size_t) gid] = L; n++;
    }
    fclose(f);
    fprintf(stderr, "f53q: %zu records (%.1f GB), %zu workers + caller, port %d\n", n, nr / 1e9, pool->threads.size(), port);
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((uint16_t) port); a.sin_addr.s_addr = INADDR_ANY;
    if (bind(ls, (sockaddr *) &a, sizeof a) || listen(ls, 4)) { perror("bind/listen"); return 1; }
    int32_t hdr[4 + 2 * KMAX];
    std::vector<float> x((size_t) TMAX * D), out((size_t) KMAX * D);
    const std::vector<float> nanrow(D, __builtin_nanf(""));
    uint64_t nreq = 0, npairs = 0, nnan = 0, nmoe = 0, nprompt = 0, nptok = 0, nmmq = 0; double tc = 0;
    std::vector<int32_t> plist;                 // prompt batches: grown to the largest request seen, never shrunk
    std::vector<float> mx, mout;
    std::vector<Pair> mpr;
    std::vector<float> tlat(1 << 16, 0.f);
    rusage ru0{}; getrusage(RUSAGE_SELF, &ru0);
    for (;;) {
        int fd = accept(ls, nullptr, nullptr);
        if (fd < 0) continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        fprintf(stderr, "f53q: client connected\n");
        for (;;) {
            if (!recv_all(fd, hdr, 16, spin_us)) break;
            const uint32_t magic = uint32_t(hdr[0]) & 0xffff0000u;
            if (uint32_t(hdr[0]) == MAGIC_PB || uint32_t(hdr[0]) == MAGIC_PBQ) {
                // prompt batch: { magic, npairs, ntok, seq, layer, 0 }, (gid, tok) pairs, inputs; MMQ order:
                // { magic, npairs, ntok, seq, layer, T, nch, 0 }, (gid, tok, z, rank) pairs, inputs
                const bool q = uint32_t(hdr[0]) == MAGIC_PBQ;
                const int pw = q ? 4 : 2;   // int32 per pair
                if (!recv_all(fd, hdr + 4, q ? 16 : 8, spin_us)) break;
                const int np = hdr[1], ntok = hdr[2], lT = q ? hdr[5] : 0, lch = q ? hdr[6] : 0;
                if (np < 1 || np > MT_PAIRS || ntok < 1 || ntok > MT_TOK) { fprintf(stderr, "f53q: bad prompt-batch header: %d pairs, %d tokens\n", np, ntok); break; }
                if (q && (!mmq_launch_ok(lT, lch) || hdr[7] != 0)) { fprintf(stderr, "f53q: bad MMQ prompt-batch header: T %d, %d channels\n", lT, lch); break; }
                if (plist.size() < size_t(pw) * np) plist.resize(size_t(pw) * np);
                if (mx.size() < size_t(ntok) * D) mx.resize(size_t(ntok) * D);
                if (mout.size() < size_t(np) * D) mout.resize(size_t(np) * D);
                if (mpr.size() < size_t(np)) mpr.resize(np);
                if (!recv_all(fd, plist.data(), size_t(np) * 4 * pw, spin_us)) break;
                if (!recv_all(fd, mx.data(), size_t(ntok) * D * 4, spin_us)) break;
                const double t0 = now_us();
                int kk = 0;
                const int lJ = q ? mmq_jbest(lT) : 1;
                for (int i = 0; i < np; i++) {
                    const int g = plist[pw * i], t = plist[pw * i + 1], z = q ? plist[pw * i + 2] : 0, rank = q ? plist[pw * i + 3] : 0;
                    const int jt = rank / lJ;
                    float * o = mout.data() + size_t(i) * D;
                    const bool tile_ok = !q || (z >= 0 && z < lch && rank >= 0 && rank < lT);
                    const bool held = g >= 0 && g < NLAYER * NEXP && by_gid[(size_t) g];
                    // an MMQ-order pair on a record without MMQ-order rows (IQ types) gets a NaN row, as one not held
                    if (held && t >= 0 && t < ntok && tile_ok && (!q || has_mmq(*lay_gid[(size_t) g]))) { mpr[i] = { by_gid[(size_t) g], lay_gid[(size_t) g], t, o, z, jt }; kk++; }
                    else { mpr[i] = { nullptr, nullptr, 0, o }; memcpy(o, nanrow.data(), D * 4); nnan++; }
                }
                pool->moe = true;
                pool->mmq = q; pool->mmq_id = q; pool->mmq_T = lT; pool->mmq_nch = lch;
                struct Sender { int fd, sent; const float * rows; bool ok; double send_us; } snd{ fd, 0, mout.data(), true, 0.0 };
                // rows go out as each record's run finishes, in pair order; the time spent sending (network
                // backpressure) is kept out of the compute statistics
                auto on_done = [](void * c, int end) {
                    auto * q = (Sender *) c;
                    const double ts = now_us();
                    if (q->ok && end > q->sent) q->ok = send_all(q->fd, q->rows + size_t(q->sent) * D, size_t(end - q->sent) * D * 4);
                    q->sent = end;
                    q->send_us += now_us() - ts;
                    return q->ok;   // a failed send (client gone) stops the request between runs
                };
                pool_run_mt(pool, mx.data(), ntok, mpr.data(), np, on_done, &snd);
                pool->mmq = false;
                pool->mmq_id = false;
                const double dt_us = now_us() - t0 - snd.send_us;
                tc += dt_us; nprompt++; nptok += (uint64_t) ntok; nmmq += q;
                tlat[nreq % tlat.size()] = (float) (dt_us / std::max(kk, 1));
                if (!snd.ok || snd.sent != np) break;
                nreq++; npairs += (uint64_t) np;
                continue;
            }
            if (magic != MAGIC && magic != MAGIC_MOE) { fprintf(stderr, "f53q: bad magic %08x\n", hdr[0]); break; }
            if (!recv_all(fd, hdr + 4, sizeof hdr - 16, spin_us)) break;
            const int k = hdr[0] & 0xffff, ntok = hdr[1];
            if (k < 1 || k > KMAX || ntok < 1 || ntok > TMAX) { fprintf(stderr, "f53q: bad header %08x %d\n", hdr[0], ntok); break; }
            if (!recv_all(fd, x.data(), size_t(ntok) * D * 4, spin_us)) break;
            const double t0 = now_us();
            Pair pr[KMAX]; int kk = 0; int map[KMAX];
            for (int i = 0; i < k; i++) {
                const int g = hdr[4 + 2 * i], t = hdr[5 + 2 * i];
                const bool ok = g >= 0 && g < NLAYER * NEXP && t >= 0 && t < ntok && by_gid[(size_t) g];
                if (ok) { pr[kk] = { by_gid[(size_t) g], lay_gid[(size_t) g], t, out.data() + size_t(i) * D }; map[i] = kk++; } else { map[i] = -1; nnan++; }
            }
            pool->moe = magic == MAGIC_MOE;
            nmoe += magic == MAGIC_MOE;
            if (kk) pool_run(pool, x.data(), ntok, pr, kk);
            const double dt_us = now_us() - t0;
            tc += dt_us;
            tlat[nreq % tlat.size()] = (float) (dt_us / std::max(kk, 1));
            for (int i = 0; i < k; i++) if (map[i] < 0) memcpy(out.data() + size_t(i) * D, nanrow.data(), D * 4);
            if (!send_all(fd, out.data(), size_t(k) * D * 4)) break;
            nreq++; npairs += (uint64_t) k;
            if (nreq % 20000 == 0) {
                rusage ru{}; getrusage(RUSAGE_SELF, &ru);
                fprintf(stderr, "f53q: %llu requests, %.2f pairs per request, compute %.0f us per request, %llu NaN rows, minor faults %ld major %ld since start\n",
                        (unsigned long long) nreq, (double) npairs / nreq, tc / nreq, (unsigned long long) nnan, ru.ru_minflt - ru0.ru_minflt, ru.ru_majflt - ru0.ru_majflt);
            }
        }
        close(fd);
        {
            std::vector<float> v(tlat.begin(), tlat.begin() + std::min<size_t>(nreq, tlat.size()));
            std::sort(v.begin(), v.end());
            if (!v.empty()) fprintf(stderr, "f53q: compute per pair p50 %.0f us p90 %.0f us p99 %.0f us (last %zu requests)\n", v[v.size() / 2], v[v.size() * 9 / 10], v[v.size() * 99 / 100], v.size());
        }
        rusage ru{}; getrusage(RUSAGE_SELF, &ru);
        fprintf(stderr, "f53q: prompt batches %llu (%llu tokens), %llu of them in the MMQ order\n", (unsigned long long) nprompt, (unsigned long long) nptok, (unsigned long long) nmmq);
        fprintf(stderr, "f53q: client gone after %llu requests, %llu in the one-warp MoE order (%.2f pairs per request, compute %.0f us per request, %llu NaN rows; minor faults %ld major %ld since start)\n",
                (unsigned long long) nreq, (unsigned long long) nmoe, nreq ? (double) npairs / nreq : 0.0, nreq ? tc / nreq : 0.0, (unsigned long long) nnan, ru.ru_minflt - ru0.ru_minflt, ru.ru_majflt - ru0.ru_majflt);
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: f53q serve recs idx port | check recs8 gtype dtype frb | bench recs8 gtype dtype k ntok reps\n"); return 1; }
    const char * md = getenv("F53_MUFU");
    mufu_tables mt;
    if (!md || !load_mufu(md, &mt)) { fprintf(stderr, "F53_MUFU must name a directory with the verified GB10 rcp/ex2p/ex2n tables\n"); return 1; }
    const int spin_us = getenv("F53_SPIN_US") ? atoi(getenv("F53_SPIN_US")) : 2000;
    std::vector<int> cpus = parse_cpus(getenv("F53_CPUS"));
    if (!cpus.empty() && cpus[0] >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0], &s); sched_setaffinity(0, sizeof s, &s); }
    std::vector<int> wc(cpus.begin() + (cpus.size() > 1 ? 1 : 0), cpus.end());
    if (cpus.size() <= 1) wc.clear();
    Pool * pool = pool_create(mt, wc, spin_us);
    const std::string cmd = argv[1];
    Layout L;
    if (cmd == "check" && argc >= 6) return layout_arg(argv[3], argv[4], L) ? cmd_check(pool, argv[2], L, argv[5]) : 1;
    if (cmd == "bench" && argc >= 8) return layout_arg(argv[3], argv[4], L) ? cmd_bench(pool, argv[2], L, atoi(argv[5]), atoi(argv[6]), atoi(argv[7])) : 1;
    if (cmd == "checkmmq" && argc >= 6) return layout_arg(argv[3], argv[4], L) ? cmd_checkmmq(pool, argv[2], L, argv[5]) : 1;
    if (cmd == "checkmt" && argc >= 5) return layout_arg(argv[3], argv[4], L) ? cmd_checkmt(pool, argv[2], L, argc >= 6 ? atoi(argv[5]) : 3) : 1;
    if (cmd == "benchmt" && argc >= 5) return layout_arg(argv[3], argv[4], L) ? cmd_benchmt(pool, argv[2], L, argc >= 6 ? atoi(argv[5]) : 50) : 1;
    if (cmd == "dump" && argc >= 8) return layout_arg(argv[3], argv[4], L) ? cmd_dump(pool, argv[2], L, argv[5], atoi(argv[6]), atoi(argv[7])) : 1;
    if (cmd == "serve" && argc >= 5) return cmd_serve(pool, argv[2], argv[3], atoi(argv[4]), spin_us);
    fprintf(stderr, "bad command\n");
    return 1;
}
