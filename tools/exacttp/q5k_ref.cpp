// Scalar portable reference for the CUDA Q5_K GEMV (SPEC-q5k.md); checks a Spark dump bit for bit.
// usage: q5k_ref <dumpdir> <rcp.bin> [nwarps=4] [threads=8]
// build: g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -pthread q5k_ref.cpp -o q5k_ref
#include "q5k_exact.h"
#include <thread>
#include <atomic>
#include <map>
#include <chrono>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s dumpdir rcp.bin [nwarps=4] [threads=8]\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    const int nwarps = argc > 3 ? atoi(argv[3]) : 4;
    const int nthr = argc > 4 ? atoi(argv[4]) : 8;
    q5k::RcpTable T; if (!q5k::load_rcp(T, argv[2])) { fprintf(stderr, "cannot load %s\n", argv[2]); return 1; }
    std::vector<uint8_t> w, xb, yb;
    if (!q5k::read_file(dir + "/w.bin", w) || !q5k::read_file(dir + "/x.f32", xb) || !q5k::read_file(dir + "/y.f32", yb)) { fprintf(stderr, "cannot read dump\n"); return 1; }
    const int64_t k = xb.size() / 4, m = yb.size() / 4, nb = k / 256;
    const bool q6 = w.size() == (size_t) (m * nb * q5k::Q6K_BLOCK);
    const int64_t rb = q6 ? q5k::Q6K_BLOCK * nb : q5k::Q5K_BLOCK * nb;
    if (!q6 && w.size() != (size_t) (m * nb * q5k::Q5K_BLOCK)) { fprintf(stderr, "w.bin size %zu is neither Q5_K (%lld) nor Q6_K (%lld)\n", w.size(), (long long) (m * nb * q5k::Q5K_BLOCK), (long long) (m * nb * q5k::Q6K_BLOCK)); return 1; }
    const float * x = (const float *) xb.data(); const float * yref = (const float *) yb.data();
    std::vector<q5k::Q8_1> y8; q5k::quantize_row(x, k, y8, T);
    std::vector<float> out(m);
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < nthr; t++) th.emplace_back([&] {
        for (;;) { int64_t r = next.fetch_add(64); if (r >= m) break;
            for (int64_t i = r; i < std::min(m, r + 64); i++) out[i] = q5k::gemv_row(w.data() + i * rb, (int) nb, y8.data(), nwarps, q6); }
    });
    for (auto & t : th) t.join();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int64_t ndiff = 0; std::map<int, int64_t> hist; int shown = 0;
    for (int64_t i = 0; i < m; i++) {
        if (q5k::bits(out[i]) != q5k::bits(yref[i])) {
            ndiff++; int u = q5k::ulp_diff(out[i], yref[i]); hist[u > 8 ? 9 : u]++;
            if (shown++ < 8) fprintf(stderr, "row %lld: ref %08x (%g) cuda %08x (%g) ulp %d\n", (long long) i, q5k::bits(out[i]), out[i], q5k::bits(yref[i]), yref[i], u);
        }
    }
    printf("%s (%s): k=%lld m=%lld nwarps=%d  rows differing: %lld of %lld  (%.1f ms, %d threads)\n", dir.c_str(), q6 ? "Q6_K" : "Q5_K", (long long) k, (long long) m, nwarps, (long long) ndiff, (long long) m, ms, nthr);
    for (auto & h : hist) printf("  ulp %s%d: %lld\n", h.first == 9 ? ">" : "", h.first == 9 ? 8 : h.first, (long long) h.second);
    return ndiff ? 3 : 0;
}
