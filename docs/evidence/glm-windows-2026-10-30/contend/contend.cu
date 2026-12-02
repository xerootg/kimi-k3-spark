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
#include <atomic>
#include <thread>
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
// scattered streamer: every block reads one 2 MiB page chosen by a hash of (pass, block), so the footprint is the
// whole buffer and the GPU touches ~thousands of distinct pages per pass, like the expert bank in production
__global__ void stream_scatter(const uint4 * __restrict__ p, size_t npages, int passes, unsigned * out) {
    unsigned acc = 0; const size_t page = (2u << 20) / 16;
    for (int k = 0; k < passes; ++k) {
        for (size_t b = blockIdx.x; b < npages; b += gridDim.x) {
            size_t h = (b * 2654435761u + (size_t) k * 40503u) % npages;
            const uint4 * q = p + h * page;
            for (size_t i = threadIdx.x; i < page; i += blockDim.x) { uint4 v = q[i]; acc ^= v.x; }
        }
    }
    if (acc == 0xdeadbeef) atomicAdd(out, 1);
}
// returns the median; mean and p90 of the same samples go to *mean/*p90 (a rare but slow read, e.g. one that
// overlaps a paced copy, moves the mean and the p90 but not the median)
static float time_spine(const uint4 * spine, size_t n, unsigned * out, cudaStream_t s, int reps, float * mean = nullptr, float * p90 = nullptr) {
    std::vector<float> t;
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s)); rd<<<48*8, 256, 0, s>>>(spine, n, out); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    if (mean) { double sum = 0; for (float v : t) sum += v; *mean = (float) (sum / t.size()); }
    if (p90) { *p90 = t[std::min(t.size() - 1, (size_t) (t.size() * 0.9))]; }
    return t[t.size()/2];
}
int main(int argc, char ** argv) {
    const size_t gib = argc > 1 ? atoll(argv[1]) : 64; const int reps = argc > 2 ? atoi(argv[2]) : 60;
    const size_t spine_bytes = 512u << 20, big = gib << 30;   // 512 MB: larger than the 24 MB L2, DRAM-bound like the real spine
    uint4 * spine; CK(cudaMalloc(&spine, spine_bytes)); CK(cudaMemset(spine, 1, spine_bytes));
    unsigned * out; CK(cudaMalloc(&out, 4)); CK(cudaMemset(out, 0, 4));
    cudaStream_t s1, s2; CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    const size_t n = spine_bytes / 16;
    { float mean, p90; float ms = time_spine(spine, n, out, s1, reps, &mean, &p90); printf("spine alone: median %.1f us (%.0f GB/s), mean %.1f us, p90 %.1f us\n", 1e3 * ms, spine_bytes / (ms * 1e-3) / 1e9, 1e3 * mean, 1e3 * p90); }
    // streamers: device big, device 1 GiB, host-registered big (mmap + THP, like the production bank)
    uint4 * dbig; CK(cudaMalloc(&dbig, big)); CK(cudaMemset(dbig, 2, big));
    void * hraw = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (hraw == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(hraw, big, MADV_HUGEPAGE); memset(hraw, 3, big); CK(cudaHostRegister(hraw, big, cudaHostRegisterDefault));
    uint4 * hbig; CK(cudaHostGetDevicePointer((void **) &hbig, hraw, 0));
    struct cfg { const char * name; const uint4 * p; size_t bytes; bool scatter; } cfgs[] = {
        { "device streamer, full", dbig, big, false }, { "device streamer, 1 GiB", dbig, 1ull << 30, false },
        { "host-bank streamer, full", hbig, big, false }, { "host-bank streamer, 1 GiB", hbig, 1ull << 30, false },
        { "device scatter 2MiB pages, full", dbig, big, true }, { "host-bank scatter 2MiB pages, full", hbig, big, true } };
    for (auto & c : cfgs) {
        // streamer alone first: its own bandwidth and the pass count that lasts ~3 s
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        auto launch = [&](int passes) { if (c.scatter) stream_scatter<<<24, 256, 0, s2>>>(c.p, c.bytes / (2u << 20), passes, out); else stream_loop<<<24, 256, 0, s2>>>(c.p, c.bytes / 16, passes, out); };
        CK(cudaEventRecord(a, s2)); launch(1); CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float one; CK(cudaEventElapsedTime(&one, a, b));
        const int passes = std::max(1, (int) (3000.0f / one));
        CK(cudaEventRecord(a, s2)); launch(passes);
        usleep(20000);
        float ms = time_spine(spine, n, out, s1, reps);
        CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float tot; CK(cudaEventElapsedTime(&tot, a, b));
        printf("spine with %-26s: %.1f us (%.0f GB/s); streamer alone %.0f GB/s, during %.0f GB/s avg\n", c.name, 1e3 * ms, spine_bytes / (ms * 1e-3) / 1e9,
               c.bytes / (one * 1e-3) / 1e9, (double) c.bytes * passes / (tot * 1e-3) / 1e9);
    }
    // copy "streamers": H2D cudaMemcpyAsync of 8 MB records from pinned staging (how the device bank is filled), issued
    // by a host thread at a fixed cadence while the spine is timed: flat out, and 0.8 GB/s (one record per ~10 ms,
    // the B9 window's measured decode-read rate of 0.77 GB/s), and 4 GB/s
    const size_t rec = 8060928; void * stage; CK(cudaHostAlloc(&stage, rec * 64, cudaHostAllocDefault)); memset(stage, 4, rec * 64);
    const double rates[] = { 0.0, 0.8, 4.0 };
    for (double rate : rates) {
        std::atomic<bool> go{true}; std::atomic<long> ncop{0};
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, s2));
        std::thread copier([&] {
            const double gap_us = rate > 0 ? rec / (rate * 1e9) * 1e6 : 0;
            struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
            for (long i = 0; go.load(); ++i) {
                CK(cudaMemcpyAsync((char *) dbig + (size_t) (i % 64) * rec, (char *) stage + (size_t) (i % 64) * rec, rec, cudaMemcpyHostToDevice, s2));
                ncop++;
                if (rate > 0) {
                    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
                    const double due = (i + 1) * gap_us, el = (t.tv_sec - t0.tv_sec) * 1e6 + (t.tv_nsec - t0.tv_nsec) / 1e3;
                    if (due > el) usleep((useconds_t) (due - el));
                } else if (i % 8 == 7) { CK(cudaStreamSynchronize(s2)); }
            }
        });
        usleep(50000);
        float mean, p90; float ms = time_spine(spine, n, out, s1, reps * 5, &mean, &p90);   // 5x the reads so that copies land under many of them
        go = false; copier.join(); CK(cudaEventRecord(b, s2)); CK(cudaEventSynchronize(b));
        float tot; CK(cudaEventElapsedTime(&tot, a, b));
        printf("spine with H2D record copies at %4.1f GB/s target: median %.1f us (%.0f GB/s), mean %.1f us (%.0f GB/s), p90 %.1f us; copies %.2f GB/s achieved over %.1f s\n", rate,
               1e3 * ms, spine_bytes / (ms * 1e-3) / 1e9, 1e3 * mean, spine_bytes / (mean * 1e-3) / 1e9, 1e3 * p90, (double) rec * ncop / (tot * 1e-3) / 1e9, tot * 1e-3);
    }
    return 0;
}
