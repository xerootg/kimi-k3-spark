// contend: does a concurrent stream of reads from cudaMalloc memory slow an unrelated kernel more than the same
// stream from registered host memory? spine = a 27 MB cudaMalloc buffer read by a bandwidth-bound kernel (like one
// Q6_K spine GEMV); streamer = a kernel on another stream looping over a big buffer. usage: contend <GiB> [reps]
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
__global__ void rd(const uint4 * __restrict__ p, size_t n, unsigned * out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0xdeadbeef) atomicAdd(out, 1);
}
// a fixed number of passes (no stop flag: a persistent kernel that fills the GPU would starve the timed kernel and
// never see the flag); half the SMs so the spine kernel can co-schedule
__global__ void stream_loop(const uint4 * __restrict__ p, size_t n, int passes, unsigned * out) {
    unsigned acc = 0;
    for (int k = 0; k < passes; ++k) {
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { uint4 v = p[i]; acc ^= v.x; }
    }
    if (acc == 0xdeadbeef) atomicAdd(out, 1);
}
static float time_spine(const uint4 * spine, size_t n, unsigned * out, cudaStream_t s, int reps) {
    std::vector<float> t;
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s)); rd<<<48*8, 256, 0, s>>>(spine, n, out); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
    }
    std::sort(t.begin(), t.end()); return t[t.size()/2];
}
int main(int argc, char ** argv) {
    const size_t gib = argc > 1 ? atoll(argv[1]) : 64; const int reps = argc > 2 ? atoi(argv[2]) : 60;
    const size_t spine_bytes = 512u << 20, big = gib << 30;   // 512 MB: larger than the 24 MB L2, DRAM-bound like the real spine
    uint4 * spine; CK(cudaMalloc(&spine, spine_bytes)); CK(cudaMemset(spine, 1, spine_bytes));
    unsigned * out; CK(cudaMalloc(&out, 4)); CK(cudaMemset(out, 0, 4));
    cudaStream_t s1, s2; CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    const size_t n = spine_bytes / 16;
    printf("spine alone: %.1f us (%.0f GB/s)\n", 1e3 * time_spine(spine, n, out, s1, reps), spine_bytes / (time_spine(spine, n, out, s1, reps) * 1e-3) / 1e9);
    // streamers: device big, device 1 GiB, host-registered big (mmap + THP, like the production bank)
    uint4 * dbig; CK(cudaMalloc(&dbig, big)); CK(cudaMemset(dbig, 2, big));
    void * hraw = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (hraw == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(hraw, big, MADV_HUGEPAGE); memset(hraw, 3, big); CK(cudaHostRegister(hraw, big, cudaHostRegisterDefault));
    uint4 * hbig; CK(cudaHostGetDevicePointer((void **) &hbig, hraw, 0));
    struct cfg { const char * name; const uint4 * p; size_t bytes; } cfgs[] = {
        { "device streamer, full", dbig, big }, { "device streamer, 1 GiB", dbig, 1ull << 30 }, { "host-bank streamer, full", hbig, big }, { "host-bank streamer, 1 GiB", hbig, 1ull << 30 } };
    for (auto & c : cfgs) {
        // streamer alone first: its own bandwidth and the pass count that lasts ~3 s
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, s2)); stream_loop<<<24, 256, 0, s2>>>(c.p, c.bytes / 16, 1, out); CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float one; CK(cudaEventElapsedTime(&one, a, b));
        const int passes = std::max(1, (int) (3000.0f / one));
        CK(cudaEventRecord(a, s2)); stream_loop<<<24, 256, 0, s2>>>(c.p, c.bytes / 16, passes, out);
        usleep(20000);
        float ms = time_spine(spine, n, out, s1, reps);
        CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float tot; CK(cudaEventElapsedTime(&tot, a, b));
        printf("spine with %-26s: %.1f us (%.0f GB/s); streamer alone %.0f GB/s, during %.0f GB/s avg\n", c.name, 1e3 * ms, spine_bytes / (ms * 1e-3) / 1e9,
               c.bytes / (one * 1e-3) / 1e9, (double) c.bytes * passes / (tot * 1e-3) / 1e9);
    }
    // copy "streamers": H2D cudaMemcpyAsync from pinned staging in 8 MB records (how the device bank is filled), flat
    // out and at the production miss rate (~30 records per 53 ms token = one every 1.8 ms)
    const size_t rec = 8060928; void * stage; CK(cudaHostAlloc(&stage, rec * 64, cudaHostAllocDefault)); memset(stage, 4, rec * 64);
    for (int paced = 0; paced < 2; ++paced) {
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        const int ncopies = paced ? 1700 : 6000; // ~3 s either way
        CK(cudaEventRecord(a, s2));
        // issue copies on s2; paced: a host thread would sleep between them, approximated here by spacing with dummy
        // delay kernels of ~1.8 ms (clock64 spin) between copies
        for (int i = 0; i < ncopies; ++i) {
            CK(cudaMemcpyAsync((char *) dbig + (size_t) (i % 64) * rec, (char *) stage + (size_t) (i % 64) * rec, rec, cudaMemcpyHostToDevice, s2));
            if (paced) { /* spacer */ rd<<<1, 32, 0, s2>>>(spine, (size_t) 3500000, out); }
        }
        usleep(20000);
        float ms = time_spine(spine, n, out, s1, reps);
        CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float tot; CK(cudaEventElapsedTime(&tot, a, b));
        printf("spine with %-26s: %.1f us (%.0f GB/s); copies %.1f GB/s avg over %.1f s\n", paced ? "paced H2D record copies" : "flat-out H2D record copies",
               1e3 * ms, spine_bytes / (ms * 1e-3) / 1e9, (double) rec * ncopies / (tot * 1e-3) / 1e9, tot * 1e-3);
    }
    return 0;
}
