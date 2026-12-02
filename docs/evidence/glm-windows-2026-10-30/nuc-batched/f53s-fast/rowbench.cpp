// rowbench: one row kernel on one cpu, plus a random-input bit comparison of fast_row3 against fast_row2.
// Build from the checkout root (same flags as f53s, plus -I.):
//   g++ -O3 -std=c++17 -pthread -static -march=x86-64-v3 -mavxvnni -mgfni -fno-tree-loop-distribute-patterns \
//       -ffp-contract=off -fno-fast-math -Itools/bitexact -I. docs/evidence/glm-windows-2026-10-30/nuc-batched/f53s-fast/rowbench.cpp -o rowbench
// usage: rowbench <cpu> [mode]   modes: 2/3 = IQ2_XS fast_row2/fast_row3, 12/13 = IQ3_XXS, 7/17 = float part only
#define main f53s_main
#include "tools/glm53/flash/f53s.cpp"
#undef main
#include <random>
// the float part alone (integer sums replaced by a load): the floor no integer kernel can go below
template <int ty, int nb, int ng = 16> static float floor_row(const uint8_t * r, const RowInput * y) {
    __m256 p[ng];
    for (auto & v : p) v = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const auto * w = r + b * blockbytes(ty);
        __m256i sum = _mm256_srai_epi32(_mm256_loadu_si256((const __m256i *) (w + 2)), 12);
        auto d = clean(_mm256_mul_ps(_mm256_set1_ps(half(u16(w))), y->scale[b]));
        p[b % ng] = clean(_mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sum), p[b % ng]));
    }
    return _mm_cvtss_f32(_mm256_castps256_ps128(reduce_groups<ng>(p)));
}
template <class F> static double tm(F f, int n) { double t0 = now_us(); for (int i = 0; i < n; i++) f(i); return (now_us() - t0) / n; }
int main(int argc, char ** argv) {
    int cpu = argc > 1 ? atoi(argv[1]) : 0; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
    const size_t big = size_t(512) << 20;
    uint8_t * R = (uint8_t *) aligned_alloc(4096, big);
    std::mt19937_64 g(1); for (size_t i = 0; i < big / 8; i++) ((uint64_t *) R)[i] = g() & 0x3bff3bff3bff3bffull; // finite halves
    static RowInput in; static Q8 src[D / 32];
    for (int n = 0; n < D / 32; n++) { for (int i = 0; i < 32; i++) src[n].q[i] = int8_t(g() % 255 - 127); src[n].d = uint16_t(0x2000 + g() % 0x1000); }
    prepare(in, src, NBG);
    long bad = 0;
    for (int i = 0; i < 20000; i++) {
        const uint8_t * r17 = R + size_t(i) * NBG * 74, * r18 = R + size_t(i) * NBD * 98;
        bad += bits(fast_row2<17, NBG>(r17, &in)) != bits(fast_row3<17, NBG>(r17, &in));
        bad += bits(fast_row2<17, NBG, 4>(r17, &in)) != bits(fast_row3<17, NBG, 4>(r17, &in));
        bad += bits(fast_row2<18, NBD>(r18, &in)) != bits(fast_row3<18, NBD>(r18, &in));
        bad += bits(fast_row2<18, NBD, 4>(r18, &in)) != bits(fast_row3<18, NBD, 4>(r18, &in));
    }
    printf("random rows: 20000 x 4 (IQ2_XS/IQ3_XXS, both orders), fast_row3 vs fast_row2: %ld differ\n", bad);
    volatile float sink = 0;
    const int n = 2000000;
    const int modes[] = { 2, 3, 7, 12, 13, 17 };
    for (int mode : modes) {
        if (argc > 2 && atoi(argv[2]) != mode) continue;
        double t = tm([&](int i) {   // 64 rows, L2-resident (the kernels are compute bound: streaming rows costs the same)
            const uint8_t * r17 = R + size_t(i % 64) * NBG * 74, * r18 = R + size_t(i % 64) * NBD * 98;
            switch (mode) { case 2: sink = fast_row2<17, NBG>(r17, &in); break; case 3: sink = fast_row3<17, NBG>(r17, &in); break;
                            case 7: sink = floor_row<17, NBG>(r17, &in); break; case 12: sink = fast_row2<18, NBD>(r18, &in); break;
                            case 13: sink = fast_row3<18, NBD>(r18, &in); break; case 17: sink = floor_row<18, NBD>(r18, &in); break; } }, n);
        printf("cpu %d mode %d: %.1f ns per row\n", cpu, mode, t * 1e3);
    }
    return 0;
}
