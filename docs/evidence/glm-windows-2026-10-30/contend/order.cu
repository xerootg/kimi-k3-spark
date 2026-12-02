// order: does the achieved bandwidth of a DRAM-bound read kernel depend on what was allocated before its buffer?
// Variants: spine first; after a touched 64 GiB cudaMalloc; after a 64 GiB registered host bank (mmap+THP). usage: order [GiB]
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void rd(const uint4 * __restrict__ p, size_t n, unsigned * out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0xdeadbeef) atomicAdd(out, 1);
}
static float bw(const uint4 * p, size_t bytes, unsigned * out, int reps) {
    std::vector<float> t; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int r = 0; r < reps; ++r) { CK(cudaEventRecord(a)); rd<<<48*8, 256>>>(p, bytes/16, out); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms); }
    std::sort(t.begin(), t.end()); return bytes / (t[t.size()/2] * 1e-3) / 1e9;
}
int main(int argc, char ** argv) {
    const size_t gib = argc > 1 ? atoll(argv[1]) : 64, big = gib << 30, sb = 512u << 20;
    unsigned * out; CK(cudaMalloc(&out, 4));
    uint4 * s0; CK(cudaMalloc(&s0, sb)); CK(cudaMemset(s0, 1, sb));
    printf("spine allocated first                      : %.0f GB/s\n", bw(s0, sb, out, 40));
    uint4 * dbig; CK(cudaMalloc(&dbig, big)); CK(cudaMemset(dbig, 2, big)); CK(cudaDeviceSynchronize());
    printf("same spine, after %zu GiB cudaMalloc touched : %.0f GB/s\n", gib, bw(s0, sb, out, 40));
    uint4 * s1; CK(cudaMalloc(&s1, sb)); CK(cudaMemset(s1, 1, sb));
    printf("spine allocated after the %zu GiB cudaMalloc: %.0f GB/s\n", gib, bw(s1, sb, out, 40));
    // read of the big buffer itself, sampled at four offsets
    for (size_t off = 0; off < big; off += big / 4) { printf("  big buffer at %2zu GiB                      : %.0f GB/s\n", off >> 30, bw(dbig + off/16, sb, out, 20)); }
    CK(cudaFree(dbig));
    printf("spine first, big freed                     : %.0f GB/s\n", bw(s0, sb, out, 40));
    void * hraw = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (hraw == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(hraw, big, MADV_HUGEPAGE); memset(hraw, 3, big); CK(cudaHostRegister(hraw, big, cudaHostRegisterDefault));
    uint4 * hbig; CK(cudaHostGetDevicePointer((void **) &hbig, hraw, 0));
    printf("spine first, %zu GiB host bank registered   : %.0f GB/s\n", gib, bw(s0, sb, out, 40));
    uint4 * s2; CK(cudaMalloc(&s2, sb)); CK(cudaMemset(s2, 1, sb));
    printf("spine allocated after the host bank        : %.0f GB/s\n", bw(s2, sb, out, 40));
    printf("  host bank itself at 0                    : %.0f GB/s\n", bw(hbig, sb, out, 20));
    return 0;
}
