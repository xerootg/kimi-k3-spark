// DRAM ceiling references for the exact-kernel bandwidth question:
//   stream : multithreaded streaming read (sum of 64-bit words) over a cold working set
//   gemvf32: plain, non-exact fp32 GEMV (AVX2 FMA, 8 accumulators per row, rows over threads) over the same bytes
// usage: bw <total_MiB> <threads=1,4,8> [reps=5] [k=4096]      (CPUSET=0-7 pins threads)
// build: g++ -O3 -std=c++17 -mavx2 -mfma -pthread bw.cpp -o bw
#include <immintrin.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <sched.h>
#include <sys/mman.h>

static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
static std::vector<int> parse_list(const char * s) {
    std::vector<int> v; if (!s) return v; std::string str(s); size_t p = 0;
    while (p < str.size()) { size_t c = str.find(',', p); std::string tok = str.substr(p, c == std::string::npos ? std::string::npos : c - p);
        size_t d = tok.find('-'); if (d == std::string::npos) v.push_back(atoi(tok.c_str())); else for (int i = atoi(tok.c_str()); i <= atoi(tok.c_str() + d + 1); i++) v.push_back(i);
        if (c == std::string::npos) break; p = c + 1; }
    return v;
}
template <class F> static double run(int nthr, const std::vector<int> & cpus, int64_t units, int64_t chunk, F f) {
    std::atomic<int64_t> next{0};
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < nthr; t++) th.emplace_back([&, t] {
        if (!cpus.empty()) pin(cpus[t % cpus.size()]);
        for (;;) { int64_t a = next.fetch_add(chunk); if (a >= units) break; f(a, std::min(units, a + chunk)); }
    });
    for (auto & t : th) t.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
int main(int argc, char ** argv) {
    const size_t total = (argc > 1 ? atoll(argv[1]) : 1024) << 20;
    std::vector<int> thr = parse_list(argc > 2 ? argv[2] : "1,4,8");
    const int reps = argc > 3 ? atoi(argv[3]) : 5;
    const int64_t k = argc > 4 ? atoll(argv[4]) : 4096;
    const std::vector<int> cpus = parse_list(getenv("CPUSET"));
    uint8_t * W = (uint8_t *) mmap(nullptr, total + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    W = (uint8_t *) (((uintptr_t) W + (2u << 20) - 1) & ~(uintptr_t) ((2u << 20) - 1));
    madvise(W, total, MADV_HUGEPAGE);
    for (size_t i = 0; i < total / 4; i++) ((float *) W)[i] = 1.0f + (i % 13) * 0.01f;
    std::vector<float> x(k, 0.5f);
    const int64_t rows = total / (k * 4);
    std::vector<float> out(rows);
    std::vector<uint64_t> sink(65536); // one entry per 8 MiB chunk: no two workers share an entry
    for (int nthr : thr) {
        double bs = 1e30, bg = 1e30;
        for (int r = 0; r < reps; r++) {
            // streaming read: 1 MiB units
            const int64_t units = total >> 20;
            bs = std::min(bs, run(nthr, cpus, units, 8, [&](int64_t a, int64_t b) {
                __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
                const __m256i * p = (const __m256i *) (W + (a << 20)); const __m256i * e = (const __m256i *) (W + (b << 20));
                for (; p < e; p += 4) { s0 = _mm256_add_epi64(s0, _mm256_load_si256(p)); s1 = _mm256_add_epi64(s1, _mm256_load_si256(p + 1)); s2 = _mm256_add_epi64(s2, _mm256_load_si256(p + 2)); s3 = _mm256_add_epi64(s3, _mm256_load_si256(p + 3)); }
                s0 = _mm256_add_epi64(_mm256_add_epi64(s0, s1), _mm256_add_epi64(s2, s3));
                sink[(a >> 3) & 65535] += _mm256_extract_epi64(s0, 0) + _mm256_extract_epi64(s0, 1);
            }));
            // fp32 GEMV
            bg = std::min(bg, run(nthr, cpus, rows, 256, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) {
                    const float * w = (const float *) W + r * k;
                    __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
                    for (int64_t i = 0; i < k; i += 32) {
                        c0 = _mm256_fmadd_ps(_mm256_load_ps(w + i), _mm256_loadu_ps(x.data() + i), c0);
                        c1 = _mm256_fmadd_ps(_mm256_load_ps(w + i + 8), _mm256_loadu_ps(x.data() + i + 8), c1);
                        c2 = _mm256_fmadd_ps(_mm256_load_ps(w + i + 16), _mm256_loadu_ps(x.data() + i + 16), c2);
                        c3 = _mm256_fmadd_ps(_mm256_load_ps(w + i + 24), _mm256_loadu_ps(x.data() + i + 24), c3);
                    }
                    __m256 c = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
                    __m128 h = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
                    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h); out[r] = _mm_cvtss_f32(h);
                }
            }));
        }
        printf("threads %2d: stream read %6.2f GB/s   fp32 GEMV (k=%lld) %6.2f GB/s   (best of %d, %.2f GiB)\n", nthr, total / bs / 1e9, (long long) k, total / bg / 1e9, reps, total / 1073741824.0);
    }
    printf("sink %llu %g\n", (unsigned long long) sink[0], out[0]);
    return 0;
}
