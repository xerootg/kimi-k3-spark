// Fast exact x86 implementation of the CUDA Q5_K GEMV (SPEC-q5k.md): AVX2 + AVX-VNNI for the integer dot products
// (exact), fp32 FMAs in the kernel's order per CUDA virtual thread, the kernel's cross-warp and butterfly reduction.
// Vectorized across the 16 virtual threads that share one Q5_K super-block (one lane per thread); rows are
// independent and spread over std::threads.
//
// usage: q5k_fast <dumpdir> <rcp.bin> [total_MiB=1024] [threads=1,4,8] [reps=5] [nwarps=4]
//   builds N row-rotated copies of the dumped matrix (like mmvq-bench2: copy c starts at row (7c) mod m), runs the
//   GEMV over all copies (cold cache: total >> LLC), checks every output float of every copy against the Spark dump,
//   and reports GB/s of weight bytes read.
// build: g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -mavx2 -mfma -mavxvnni -pthread q5k_fast.cpp -o q5k_fast
//   (without -mavxvnni an exact maddubs/madd fallback is used; set CPUSET=0-7 to pin threads to cores)
#include "q5k_exact.h"
#include <immintrin.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <sched.h>
#include <sys/mman.h>

namespace {

// --- the input, prepared once per GEMV and shared by every row
struct YPrep {
    int nb;                               // super-blocks (K/256)
    std::vector<uint8_t> qs;              // [K/32][32] int8, 32-byte aligned rows
    std::vector<float> d8;                // [nb][2][16] per (i, lane t): d8 of y block 8*kbx + 2*(t/4) + i
    std::vector<int32_t> dot2;            // [nb][2][16] per (i, lane t): byte sum of that thread's 8 u values
    float * d8v(int kbx, int i) { return d8.data() + (kbx * 2 + i) * 16; }
    int32_t * dot2v(int kbx, int i) { return dot2.data() + (kbx * 2 + i) * 16; }
};

void prep_y(const std::vector<q5k::Q8_1> & y8, YPrep & P) {
    const int nblk = (int) y8.size(); P.nb = nblk / 8;
    P.qs.assign((size_t) nblk * 32 + 32, 0);
    P.d8.resize((size_t) P.nb * 32); P.dot2.resize((size_t) P.nb * 32);
    for (int b = 0; b < nblk; b++) memcpy(P.qs.data() + (size_t) b * 32, y8[b].qs, 32);
    for (int kbx = 0; kbx < P.nb; kbx++) for (int i = 0; i < 2; i++) for (int t = 0; t < 16; t++) {
        const q5k::Q8_1 & yb = y8[8 * kbx + 2 * (t / 4) + i];
        const int sub = 4 * (t % 4); int s = 0;
        for (int c = 0; c < 4; c++) s += yb.qs[sub + c] + yb.qs[sub + 16 + c];
        P.d8v(kbx, i)[t] = q5k::half_to_float(yb.d);
        P.dot2v(kbx, i)[t] = s;
    }
}

inline __m256i dp4a8(__m256i acc, __m256i a_u8, __m256i b_s8) {
#ifdef __AVXVNNI__
    return _mm256_dpbusd_avx_epi32(acc, a_u8, b_s8);
#else
    // exact: products <= 31*127, pairs <= 7874 fit int16; madd with ones widens to int32
    const __m256i p = _mm256_maddubs_epi16(a_u8, b_s8);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
#endif
}

// lanes s and s+4 of each 128-bit half summed into lanes 0..3 of that half (lane j of the 8 = bytes 4j..4j+3 of a
// 32-byte y block: thread s uses bytes 4s..4s+3 and 16+4s..16+4s+3)
inline __m128i fold_lanes(__m256i v) {
    return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

// Standard Q5_K scale/min decode for the 8 sub-blocks (identical to the CUDA aux[] formulas in SPEC-q5k.md 3.2)
inline void decode_scales(const uint8_t * sc12, int32_t sc[8], int32_t mn[8]) {
    for (int j = 0; j < 4; j++) {
        const int jm = j & 1;
        const uint32_t s0 = q5k::ld16(sc12 + 2 * (jm + 0)), s2 = q5k::ld16(sc12 + 2 * (jm + 2)), s4 = q5k::ld16(sc12 + 2 * (jm + 4));
        uint16_t a0, a1;
        if (j >= 2) { a0 = uint16_t(((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)); a1 = uint16_t(((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)); }
        else        { a0 = uint16_t(s0 & 0x3f3f); a1 = uint16_t(s2 & 0x3f3f); }
        sc[2 * j] = a0 & 0xff; sc[2 * j + 1] = a0 >> 8; mn[2 * j] = a1 & 0xff; mn[2 * j + 1] = a1 >> 8;
    }
}

// One Q5_K super-block of one row: the 16 virtual-thread results r[t] (SPEC 3.2) into out[16].
inline void block_results(const uint8_t * blk, YPrep & P, int kbx, float * out) {
    const __m256i m0f = _mm256_set1_epi8(0x0f), m10 = _mm256_set1_epi8(0x10);
    const __m256i qh = _mm256_loadu_si256((const __m256i *) (blk + 16));
    const uint8_t * yq = P.qs.data() + (size_t) kbx * 256;
    __m128i f[2][4];
    for (int q = 0; q < 4; q++) {
        const __m256i qs = _mm256_loadu_si256((const __m256i *) (blk + 48 + 32 * q));
        for (int i = 0; i < 2; i++) {
            const int sh = 2 * q + i;
            const __m256i lo = _mm256_and_si256(i ? _mm256_srli_epi16(qs, 4) : qs, m0f);
            const __m256i hi = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qh, sh), 4), m10);
            const __m256i v = _mm256_or_si256(lo, hi);
            const __m256i u = _mm256_loadu_si256((const __m256i *) (yq + 32 * sh)); // std::vector storage is not 32-byte aligned
            f[i][q] = fold_lanes(dp4a8(_mm256_setzero_si256(), v, u));
        }
    }
    int32_t sc[8], mn[8]; decode_scales(blk + 4, sc, mn);
    const float d = q5k::half_to_float(q5k::ld16(blk)), dmin = q5k::half_to_float(q5k::ld16(blk + 2));
    const __m256 dv = _mm256_set1_ps(d), dminv = _mm256_set1_ps(dmin), zero = _mm256_setzero_ps();
    for (int h = 0; h < 2; h++) {                     // lanes t = 8h .. 8h+7  (quarters 2h, 2h+1)
        __m256 sd = zero, sm = zero;
        for (int i = 0; i < 2; i++) {
            const __m256i dot1 = _mm256_set_m128i(f[i][2 * h + 1], f[i][2 * h]);
            const __m256i scv = _mm256_setr_epi32(sc[4 * h + i], sc[4 * h + i], sc[4 * h + i], sc[4 * h + i], sc[4 * h + 2 + i], sc[4 * h + 2 + i], sc[4 * h + 2 + i], sc[4 * h + 2 + i]);
            const __m256i mnv = _mm256_setr_epi32(mn[4 * h + i], mn[4 * h + i], mn[4 * h + i], mn[4 * h + i], mn[4 * h + 2 + i], mn[4 * h + 2 + i], mn[4 * h + 2 + i], mn[4 * h + 2 + i]);
            const __m256i dot2 = _mm256_loadu_si256((const __m256i *) (P.dot2v(kbx, i) + 8 * h));
            const __m256 xd = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot1, scv));
            const __m256 xm = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot2, mnv));
            const __m256 d8 = _mm256_loadu_ps(P.d8v(kbx, i) + 8 * h);
            sd = _mm256_fmadd_ps(d8, xd, sd);         // FFMA.FTZ (first with +0 addend)
            sm = _mm256_fmadd_ps(d8, xm, sm);
        }
        const __m256 t = _mm256_mul_ps(dminv, sm);    // FMUL.FTZ
        _mm256_storeu_ps(out + 8 * h, _mm256_fmsub_ps(dv, sd, t));   // FFMA.FTZ d*sd - t
    }
}

// One row, nwarps as the kernel (production 4). Order: SPEC 3.3/3.4.
inline float row_exact(const uint8_t * row, YPrep & P, int nwarps, float * rbuf /* nb*16 */) {
    const int nb = P.nb;
    for (int kbx = 0; kbx < nb; kbx++) block_results(row + q5k::Q5K_BLOCK * kbx, P, kbx, rbuf + 16 * kbx);
    const __m256 zero = _mm256_setzero_ps();
    __m256 acc[4];                                    // lanes 0..31 as 4 vectors
    for (int w = 0; w < nwarps; w++) {
        for (int hl = 0; hl < 2; hl++) {              // hl = l/16: block offset within the warp's pair
            const int kbx0 = 2 * w + hl;
            __m256 tmp0 = zero, tmp1 = zero;          // t = 0..7, 8..15
            for (int kbx = kbx0; kbx < nb; kbx += 2 * nwarps) {
                tmp0 = _mm256_add_ps(_mm256_loadu_ps(rbuf + 16 * kbx), tmp0);       // FADD.FTZ result + tmp
                tmp1 = _mm256_add_ps(_mm256_loadu_ps(rbuf + 16 * kbx + 8), tmp1);
            }
            if (w == 0) { acc[2 * hl] = tmp0; acc[2 * hl + 1] = tmp1; }
            else        { acc[2 * hl] = _mm256_add_ps(acc[2 * hl], tmp0); acc[2 * hl + 1] = _mm256_add_ps(acc[2 * hl + 1], tmp1); }
        }
    }
    // warp_reduce_sum: xor 16, 8, 4, 2, 1 (adds are commutative, so lane 0's tree is the kernel's)
    __m256 a = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));   // xor16 then xor8
    a = _mm256_add_ps(a, _mm256_permute2f128_ps(a, a, 1));                                      // xor4
    a = _mm256_add_ps(a, _mm256_permute_ps(a, _MM_SHUFFLE(1, 0, 3, 2)));                        // xor2
    a = _mm256_add_ps(a, _mm256_permute_ps(a, _MM_SHUFFLE(2, 3, 0, 1)));                        // xor1
    // the kernel's FTZ arithmetic writes a canonical NaN (0x7fffffff); x86 produces 0xffc00000: canonicalize like the oracle
    return q5k::ftz(_mm256_cvtss_f32(a));
}

void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
std::vector<int> parse_cpuset(const char * s) {
    std::vector<int> v; if (!s) return v;
    std::string str(s); size_t p = 0;
    while (p < str.size()) { size_t c = str.find(',', p); std::string tok = str.substr(p, c == std::string::npos ? std::string::npos : c - p);
        size_t d = tok.find('-'); if (d == std::string::npos) v.push_back(atoi(tok.c_str())); else for (int i = atoi(tok.c_str()); i <= atoi(tok.c_str() + d + 1); i++) v.push_back(i);
        if (c == std::string::npos) break; p = c + 1; }
    return v;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s dumpdir rcp.bin [total_MiB=1024] [threads=1,4,8] [reps=5] [nwarps=4]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    const size_t total = (argc > 3 ? atoll(argv[3]) : 1024) << 20;
    std::vector<int> thr_list; { std::string s = argc > 4 ? argv[4] : "1,4,8"; for (size_t p = 0; p < s.size();) { size_t c = s.find(',', p); thr_list.push_back(atoi(s.substr(p, c - p).c_str())); if (c == std::string::npos) break; p = c + 1; } }
    const int reps = argc > 5 ? atoi(argv[5]) : 5;
    const int nwarps = argc > 6 ? atoi(argv[6]) : 4;
    const std::vector<int> cpus = parse_cpuset(getenv("CPUSET"));
    q5k::RcpTable T; if (!q5k::load_rcp(T, argv[2])) { fprintf(stderr, "cannot load %s\n", argv[2]); return 1; }
    std::vector<uint8_t> w, xb, yb;
    if (!q5k::read_file(dir + "/w.bin", w) || !q5k::read_file(dir + "/x.f32", xb) || !q5k::read_file(dir + "/y.f32", yb)) { fprintf(stderr, "cannot read dump\n"); return 1; }
    const int64_t k = xb.size() / 4, m = yb.size() / 4, nb = k / 256, rb = nb * q5k::Q5K_BLOCK;
    if (w.size() != (size_t) (m * rb)) { fprintf(stderr, "not a Q5_K dump\n"); return 1; }
    const float * yref = (const float *) yb.data();
    std::vector<q5k::Q8_1> y8; q5k::quantize_row((const float *) xb.data(), k, y8, T);
    YPrep P; prep_y(y8, P);

    // N row-rotated copies in one big huge-page-backed region
    const int n = (int) std::max<size_t>(2, total / w.size());
    const size_t region = (size_t) n * w.size();
    uint8_t * W = (uint8_t *) mmap(nullptr, region + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (W == MAP_FAILED) { perror("mmap"); return 1; }
    W = (uint8_t *) (((uintptr_t) W + (2u << 20) - 1) & ~(uintptr_t) ((2u << 20) - 1));
    madvise(W, region, MADV_HUGEPAGE);
    for (int c = 0; c < n; c++) { const int64_t sh = (c * 7) % m; memcpy(W + (size_t) c * w.size(), w.data() + sh * rb, (m - sh) * rb); memcpy(W + (size_t) c * w.size() + (m - sh) * rb, w.data(), sh * rb); }
    std::vector<float> out((size_t) n * m);
    printf("%s: k=%lld m=%lld copies=%d (%.2f GiB of Q5_K) nwarps=%d %s\n", dir.c_str(), (long long) k, (long long) m, n, region / 1073741824.0, nwarps,
#ifdef __AVXVNNI__
           "avx-vnni vpdpbusd");
#else
           "avx2 maddubs fallback");
#endif
    for (int nthr : thr_list) {
        double best = 1e30, sum = 0;
        for (int r = 0; r < reps; r++) {
            std::atomic<int64_t> next{0};
            const int64_t chunk = 256;                 // rows per grab
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            for (int t = 0; t < nthr; t++) th.emplace_back([&, t] {
                if (!cpus.empty()) pin(cpus[t % cpus.size()]);
                std::vector<float> rbuf(16 * nb);
                for (;;) {
                    int64_t r0 = next.fetch_add(chunk); if (r0 >= (int64_t) n * m) break;
                    for (int64_t i = r0; i < std::min<int64_t>((int64_t) n * m, r0 + chunk); i++) out[i] = row_exact(W + (size_t) i * rb, P, nwarps, rbuf.data());
                }
            });
            for (auto & t : th) t.join();
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::min(best, s); sum += s;
        }
        // exactness: every float of every copy against the dump (copy c row r = dump row (r + 7c) mod m)
        int64_t ndiff = 0; int maxulp = 0;
        static int64_t ndiff_total = 0;
        for (int c = 0; c < n; c++) { const int64_t sh = (c * 7) % m; for (int64_t r = 0; r < m; r++) {
            const float a = out[(size_t) c * m + r], b = yref[(r + sh) % m];
            if (q5k::bits(a) != q5k::bits(b)) { ndiff++; maxulp = std::max(maxulp, q5k::ulp_diff(a, b)); } } }
        printf("threads %2d: best %7.1f ms  mean %7.1f ms  %6.2f GB/s (best)  %6.2f GB/s (mean)  exact: %lld of %lld floats differ%s\n",
               nthr, best * 1e3, sum / reps * 1e3, region / best / 1e9, region / (sum / reps) / 1e9, (long long) ndiff, (long long) n * m,
               ndiff ? (std::string("  MAX ULP ") + std::to_string(maxulp)).c_str() : "  (bit-exact)");
        ndiff_total += ndiff;
        if (ndiff_total && nthr == 14) { fprintf(stderr, "NOT EXACT: %lld differing floats over the thread sweep\n", (long long) ndiff_total); return 1; }
    }
    return 0;
}
