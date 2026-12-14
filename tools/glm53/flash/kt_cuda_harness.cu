// Bit-exact CUDA reference and verification harness for IQ3_KT (154) and IQ4_KT (155) expert rows.
// Includes ../kt_trellis.h unchanged inside __device__ kernels and compares GPU output bytes against host reference
// (selftest) or emits deterministic 64-bit FNV-1a digests over 8 expert records to match f53q AVX2/AVX-VNNI bit for bit.
//
// Build:
//   nvcc -O3 -std=c++17 --ftz=true --prec-div=true --prec-sqrt=true tools/glm53/flash/kt_cuda_harness.cu -o kt_cuda_harness
// Run:
//   ./kt_cuda_harness selftest
//   ./kt_cuda_harness rowdigest <recs8.bin> <gate_type> <down_type>
#include "../kt_trellis.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static inline uint32_t host_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

#ifndef __CUDA_ARCH__
static inline float host_val(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}
#endif

struct KtQ8 {
    int8_t q[32];
    uint16_t d;
    uint16_t s;
};

struct KtMmqY {
    int8_t q[32];
    float d;
};

static constexpr int kMmqNsm = 48;
static constexpr int kMmqMaxP = 17;
struct KtMmqPlan {
    int n = 0;
    int k0[kMmqMaxP]{};
    int k1[kMmqMaxP]{};
};

__host__ __device__ static inline float kt_ftz_canon(float x) {
#ifdef __CUDA_ARCH__
    uint32_t u = __float_as_uint(x);
    uint32_t a = u & 0x7fffffffu;
    if ((u & 0x7f800000u) == 0u) return __uint_as_float(u & 0x80000000u);
    if (a > 0x7f800000u) return __uint_as_float(0x7fffffffu);
    return x;
#else
    uint32_t u = host_bits(x);
    uint32_t a = u & 0x7fffffffu;
    if ((u & 0x7f800000u) == 0u) return host_val(u & 0x80000000u);
    if (a > 0x7f800000u) return host_val(0x7fffffffu);
    return x;
#endif
}

__device__ static inline float kt_add_dev(float a, float b) {
    return kt_ftz_canon(__fadd_rn(kt_ftz_canon(a), kt_ftz_canon(b)));
}

__device__ static inline float kt_mul_dev(float a, float b) {
    return kt_ftz_canon(__fmul_rn(kt_ftz_canon(a), kt_ftz_canon(b)));
}

__device__ static inline float kt_fma_dev(float a, float b, float c) {
    return kt_ftz_canon(__fmaf_rn(kt_ftz_canon(a), kt_ftz_canon(b), kt_ftz_canon(c)));
}

__device__ static inline float kt_row_scale_dev(int ty, const uint8_t * row) {
    const float d = kt_ldf32(row);
    return ty == KT_IQ3 ? kt_mul_dev(d, KT_IQ3_FACTOR) : kt_ftz_canon(d);
}

template <int nwarps>
__global__ void kt_cuda_mmvq_kernel(
    int ty, const uint8_t * __restrict__ rows, size_t row_stride, int ncols, int nrows,
    const KtQ8 * __restrict__ y, float * __restrict__ dst) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const uint8_t * r    = rows + (size_t)row * row_stride;
    const float rw       = kt_row_scale_dev(ty, r);
    const uint8_t * blks = r + 4;
    const size_t bb      = kt_block_bytes(ty);
    const int nb         = ncols / KT_QK;
    const int tid        = 32 * (int)threadIdx.y + (int)threadIdx.x;
    const int bpi        = 4 * nwarps;

    float tmp = 0.0f;
    for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
        const int j        = tid & 7;
        const KtQ8 & yb    = y[8 * kbx + j];
        const int32_t I    = kt_dot32_scaled(ty, blks + (size_t)kbx * bb, j, yb.q);
        const float dy     = kt_fp16_to_fp32(yb.d);
        tmp                = kt_fma_dev(kt_mul_dev(rw, dy), __int2float_rn(I), tmp);
    }

    if constexpr (nwarps > 1) {
        __shared__ float smem[nwarps > 1 ? nwarps - 1 : 1][32];
        if (threadIdx.y > 0) {
            smem[threadIdx.y - 1][threadIdx.x] = tmp;
        }
        __syncthreads();
        if (threadIdx.y > 0) return;
        for (int w = 1; w < nwarps; ++w) {
            tmp = kt_add_dev(tmp, smem[w - 1][threadIdx.x]);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, tmp, off);
        tmp = kt_add_dev(tmp, peer);
    }
    if (threadIdx.x == 0) dst[row] = tmp;
}

__device__ static float kt_mmq_piece_dev(
    int ty, const uint8_t * row, size_t bb, const KtMmqY * y, int k0, int k1) {
    const float rw       = kt_row_scale_dev(ty, row);
    const uint8_t * blks = row + 4;
    float sum            = 0.0f;
    for (int kb = k0; kb < k1; ++kb) {
        for (int j = 0; j < 8; ++j) {
            const KtMmqY & yy = y[8 * kb + j];
            const int32_t I   = kt_dot32_scaled(ty, blks + (size_t)kb * bb, j, yy.q);
            sum               = kt_fma_dev(kt_mul_dev(rw, yy.d), __int2float_rn(I), sum);
        }
    }
    return sum;
}

__global__ void kt_cuda_mmq_kernel(
    int ty, const uint8_t * __restrict__ rows, size_t row_stride, int nrows,
    const KtMmqY * __restrict__ y, const KtMmqPlan * __restrict__ plans, float * __restrict__ dst) {
    const int row = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row >= nrows) return;
    const KtMmqPlan plan = plans[row / 128];
    const uint8_t * r = rows + (size_t)row * row_stride;
    const size_t bb   = kt_block_bytes(ty);
    const float head  = kt_mmq_piece_dev(ty, r, bb, y, plan.k0[0], plan.k1[0]);
    if (plan.n == 1) {
        dst[row] = head;
        return;
    }
    float fix = 0.0f;
    for (int i = 1; i < plan.n; ++i) {
        fix = kt_add_dev(fix, kt_mmq_piece_dev(ty, r, bb, y, plan.k0[i], plan.k1[i]));
    }
    dst[row] = kt_add_dev(head, fix);
}

#include <cmath>
static inline float host_add(float a, float b) { return kt_ftz_canon(kt_ftz_canon(a) + kt_ftz_canon(b)); }
static inline float host_mul(float a, float b) { return kt_ftz_canon(kt_ftz_canon(a) * kt_ftz_canon(b)); }
static inline float host_fma(float a, float b, float c) { return kt_ftz_canon(std::fmaf(kt_ftz_canon(a), kt_ftz_canon(b), kt_ftz_canon(c))); }
static inline float host_row_scale(int ty, const uint8_t * row) {
    const float d = kt_ldf32(row);
    return ty == KT_IQ3 ? host_mul(d, KT_IQ3_FACTOR) : kt_ftz_canon(d);
}

static float host_ref_mmvq(int ty, const uint8_t * row, int ncols, const KtQ8 * y, int nwarps) {
    const float rw       = host_row_scale(ty, row);
    const uint8_t * blks = row + 4;
    const size_t bb      = kt_block_bytes(ty);
    const int nb         = ncols / KT_QK;
    const int bpi        = 4 * nwarps;
    float lane[32];
    for (int l = 0; l < 32; ++l) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            const int tid = 32 * w + l;
            float tmp     = 0.0f;
            for (int kbx = tid / 8; kbx < nb; kbx += bpi) {
                const int j     = tid & 7;
                const KtQ8 & yb = y[8 * kbx + j];
                const int32_t I = kt_dot32_scaled(ty, blks + (size_t)kbx * bb, j, yb.q);
                tmp             = host_fma(host_mul(rw, kt_fp16_to_fp32(yb.d)), (float)I, tmp);
            }
            acc = w == 0 ? tmp : host_add(acc, tmp);
        }
        lane[l] = acc;
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < off; ++l) lane[l] = host_add(lane[l], lane[l + off]);
    }
    return lane[0];
}

static float host_ref_mmq(int ty, const uint8_t * row, const KtMmqY * y, const KtMmqPlan & P) {
    auto piece = [&](int k0, int k1) {
        const float rw       = host_row_scale(ty, row);
        const uint8_t * blks = row + 4;
        const size_t bb      = kt_block_bytes(ty);
        float sum            = 0.0f;
        for (int kb = k0; kb < k1; ++kb) {
            for (int j = 0; j < 8; ++j) {
                const KtMmqY & yy = y[8 * kb + j];
                const int32_t I   = kt_dot32_scaled(ty, blks + (size_t)kb * bb, j, yy.q);
                sum               = host_fma(host_mul(rw, yy.d), (float)I, sum);
            }
        }
        return sum;
    };
    const float head = piece(P.k0[0], P.k1[0]);
    if (P.n == 1) return head;
    float fix = 0.0f;
    for (int i = 1; i < P.n; ++i) fix = host_add(fix, piece(P.k0[i], P.k1[i]));
    return host_add(head, fix);
}

static KtMmqPlan make_mmq_plan(int T, int nch, int z, int it, int jt, int nrows, int bpn) {
    static const int Js[] = { 8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128 };
    int best = 8, nb = 0x7fffffff;
    for (int J : Js) {
        if (nb <= 1) break;
        const int n = (T + J - 1) / J;
        if (n < nb) { nb = n; best = J; }
    }
    KtMmqPlan P;
    const int64_t ntx    = (T + best - 1) / best;
    const int64_t ntiles = ntx * (nrows / 128) * nch;
    const int64_t waves  = (ntiles + kMmqNsm - 1) / kMmqNsm;
    if (100 * ntiles / (kMmqNsm * waves) >= 90) {
        P.n = 1; P.k0[0] = 0; P.k1[0] = bpn;
        return P;
    }
    const int64_t total = ntiles * bpn;
    const int64_t ti    = ((int64_t)it * nch + z) * ntx + jt;
    const int64_t t0    = ti * bpn, t1 = t0 + bpn;
    auto kbc            = [&](int b) { return (int64_t)b * total / kMmqNsm; };
    int E               = 0;
    while (!(kbc(E) < t1 && kbc(E + 1) >= t1)) ++E;
    if (kbc(E) <= t0) { P.n = 1; P.k0[0] = 0; P.k1[0] = bpn; return P; }
    P.k0[0] = (int)(kbc(E) - t0); P.k1[0] = bpn; P.n = 1;
    int64_t stop = kbc(E);
    for (int b = E - 1;; --b) {
        const int64_t k = kbc(b);
        if (k == stop) continue;
        P.k0[P.n] = (int)((k > t0 ? k : t0) - t0);
        P.k1[P.n] = (int)(stop - t0);
        P.n++;
        if (k <= t0) break;
        stop = k;
    }
    return P;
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

static void fill_deterministic_y(int ncols, KtQ8 * q8, KtMmqY * ym, uint64_t seed) {
    const int nsub = ncols / 32;
    for (int s = 0; s < nsub; ++s) {
        const int e = (s % 9) - 5; // 2^-5 .. 2^3 (exact normal FP16)
        const uint16_t hd = encode_fp16_normal(0, e, (s * 137) & 1023);
        q8[s].d = hd;
        q8[s].s = 0;
        ym[s].d = kt_fp16_to_fp32(hd);
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = (i == 0 && (s % 11 == 0)) ? -128 : (int)((splitmix64(seed) % 255) - 127);
            q8[s].q[i] = (int8_t)v;
            ym[s].q[i] = (int8_t)v;
            sum += v;
        }
        (void)sum;
    }
}

static uint64_t fnv1a_bytes(uint64_t h, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ (uint64_t)p[i]) * 1099511628211ULL;
    }
    return h;
}

#define CUDA_CHECK(call) do {                                                                     \
    cudaError_t err__ = (call);                                                                   \
    if (err__ != cudaSuccess) {                                                                   \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,                \
                cudaGetErrorString(err__));                                                       \
        exit(1);                                                                                  \
    }                                                                                             \
} while (0)

static int check_equal(const char * tag, const float * gpu, const float * ref, int n) {
    int diff = 0;
    for (int i = 0; i < n; ++i) {
        const uint32_t a = host_bits(gpu[i]), b = host_bits(ref[i]);
        if (a != b) {
            if (diff < 5) {
                fprintf(stderr, "%s mismatch [%d]: gpu=0x%08x (%.9g) ref=0x%08x (%.9g)\n",
                        tag, i, a, gpu[i], b, ref[i]);
            }
            diff++;
        }
    }
    return diff;
}

static int run_gpu_compare(
    int ty, const uint8_t * h_rows, size_t rb, int ncols, int nrows,
    const KtQ8 * h_q8, const KtMmqY * h_ym, int mmq_T, int mmq_nch, int mmq_z, uint64_t & digest) {
    const int nsub   = ncols / 32;
    const int ntiles = nrows / 128;
    std::vector<KtMmqPlan> h_plans(ntiles);
    for (int it = 0; it < ntiles; ++it) {
        h_plans[it] = make_mmq_plan(mmq_T, mmq_nch, mmq_z, it, 0, nrows, ncols / 256);
    }
    uint8_t * d_rows    = nullptr;
    KtQ8 * d_q8         = nullptr;
    KtMmqY * d_ym       = nullptr;
    KtMmqPlan * d_plans = nullptr;
    float * d_out       = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rows, (size_t)nrows * rb));
    CUDA_CHECK(cudaMalloc(&d_q8, (size_t)nsub * sizeof(KtQ8)));
    CUDA_CHECK(cudaMalloc(&d_ym, (size_t)nsub * sizeof(KtMmqY)));
    CUDA_CHECK(cudaMalloc(&d_plans, (size_t)ntiles * sizeof(KtMmqPlan)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)nrows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_rows, h_rows, (size_t)nrows * rb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q8, h_q8, (size_t)nsub * sizeof(KtQ8), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ym, h_ym, (size_t)nsub * sizeof(KtMmqY), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plans, h_plans.data(), (size_t)ntiles * sizeof(KtMmqPlan), cudaMemcpyHostToDevice));

    std::vector<float> h_gpu(nrows), h_ref(nrows);
    int errs = 0;

    // 1. 4-warp MMVQ (0x4E440000)
    kt_cuda_mmvq_kernel<4><<<nrows, dim3(32, 4, 1)>>>(ty, d_rows, rb, ncols, nrows, d_q8, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, (size_t)nrows * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < nrows; ++r) h_ref[r] = host_ref_mmvq(ty, h_rows + (size_t)r * rb, ncols, h_q8, 4);
    errs += check_equal("mmvq_4w", h_gpu.data(), h_ref.data(), nrows);
    digest = fnv1a_bytes(digest, h_gpu.data(), (size_t)nrows * 4);

    // 2. 1-warp MoE MMVQ (0x4E450000 / 0x4E460000)
    kt_cuda_mmvq_kernel<1><<<nrows, dim3(32, 1, 1)>>>(ty, d_rows, rb, ncols, nrows, d_q8, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, (size_t)nrows * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < nrows; ++r) h_ref[r] = host_ref_mmvq(ty, h_rows + (size_t)r * rb, ncols, h_q8, 1);
    errs += check_equal("mmvq_1w", h_gpu.data(), h_ref.data(), nrows);
    digest = fnv1a_bytes(digest, h_gpu.data(), (size_t)nrows * 4);

    // 3. MMQ (0x4E470000), per-tile stream-k / tiled plans
    kt_cuda_mmq_kernel<<<ntiles, 128>>>(ty, d_rows, rb, nrows, d_ym, d_plans, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, (size_t)nrows * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < nrows; ++r) h_ref[r] = host_ref_mmq(ty, h_rows + (size_t)r * rb, h_ym, h_plans[r / 128]);
    errs += check_equal("mmq", h_gpu.data(), h_ref.data(), nrows);
    digest = fnv1a_bytes(digest, h_gpu.data(), (size_t)nrows * 4);

    cudaFree(d_rows);
    cudaFree(d_q8);
    cudaFree(d_ym);
    cudaFree(d_plans);
    cudaFree(d_out);
    return errs;
}

static int cmd_selftest() {
    uint64_t seed = 0x51a7c0deULL;
    int total_errs = 0;
    for (int ty : { KT_IQ3, KT_IQ4 }) {
        for (int ncols : { 4096, 2048 }) {
            const int nrows    = 256;
            const size_t rb    = kt_row_bytes(ty, ncols);
            std::vector<uint8_t> rows((size_t)nrows * rb);
            for (auto & b : rows) b = (uint8_t)(splitmix64(seed) & 0xff);
            for (int r = 0; r < nrows; ++r) {
                uint8_t * row = rows.data() + (size_t)r * rb;
                float scale   = 0.002f * (float)((r % 17) + 1);
                if (r == 0) scale = 0.0f;
                if (r == 1) scale = -0.0f;
                if (r == 2) scale = 1e-35f;      // normal scale that yields subnormal products with tiny y.d
                if (r == 3) scale = 1e-40f;      // raw subnormal row_d
                if (r == 4) {
                    const uint32_t qnan = 0x7fc01234u;
                    memcpy(row, &qnan, 4);
                    continue;
                }
                if (r == 5) {
                    const uint32_t neg_zero = 0x80000000u;
                    memcpy(row, &neg_zero, 4);
                    continue;
                }
                memcpy(row, &scale, 4);
            }
            std::vector<KtQ8> q8(ncols / 32);
            std::vector<KtMmqY> ym(ncols / 32);
            fill_deterministic_y(ncols, q8.data(), ym.data(), seed ^ (uint64_t)ty * 97ULL + (uint64_t)ncols);
            uint64_t digest = 14695981039346656037ULL;
            total_errs += run_gpu_compare(ty, rows.data(), rb, ncols, nrows, q8.data(), ym.data(), 64, 288, 0, digest);
            total_errs += run_gpu_compare(ty, rows.data(), rb, ncols, nrows, q8.data(), ym.data(), 16, 8, 3, digest);
        }
    }
    printf("kt_cuda_harness selftest: %s (%d differing values)\n", total_errs ? "FAILED" : "passed", total_errs);
    return total_errs ? 2 : 0;
}

static int cmd_rowdigest(const char * recs_path, int gt, int dt) {
    if (!kt_is_trellis(gt) || !kt_is_trellis(dt)) {
        fprintf(stderr, "kt_cuda_harness: expected KT types 154/155, got %d/%d\n", gt, dt);
        return 1;
    }
    const int D = 4096, F = 2048, NE = 8;
    const size_t rbg = kt_row_bytes(gt, D), rbd = kt_row_bytes(dt, F);
    const size_t gsz = (size_t)F * rbg, dsz = (size_t)D * rbd, rec = 2 * gsz + dsz;

    FILE * f = fopen(recs_path, "rb");
    if (!f) { perror(recs_path); return 1; }
    fseek(f, 0, SEEK_END);
    const long fsz = ftell(f);
    rewind(f);
    if ((size_t)fsz != (size_t)NE * rec) {
        fprintf(stderr, "recs8 size %ld != expected %zu\n", fsz, (size_t)NE * rec);
        fclose(f);
        return 1;
    }
    std::vector<uint8_t> R((size_t)NE * rec);
    if (fread(R.data(), 1, R.size(), f) != R.size()) {
        fprintf(stderr, "short read\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    std::vector<KtQ8> q8d(D / 32), q8f(F / 32);
    std::vector<KtMmqY> ymd(D / 32), ymf(F / 32);
    fill_deterministic_y(D, q8d.data(), ymd.data(), 0x1122334455667788ULL);
    fill_deterministic_y(F, q8f.data(), ymf.data(), 0x8877665544332211ULL);

    uint64_t digest = 14695981039346656037ULL;
    int errs        = 0;
    for (int e = 0; e < NE; ++e) {
        const uint8_t * base = R.data() + (size_t)e * rec;
        errs += run_gpu_compare(gt, base,           rbg, D, F, q8d.data(), ymd.data(), 16, 8, e, digest);
        errs += run_gpu_compare(gt, base + gsz,     rbg, D, F, q8d.data(), ymd.data(), 16, 8, e, digest);
        errs += run_gpu_compare(dt, base + 2 * gsz, rbd, F, D, q8f.data(), ymf.data(), 16, 8, e, digest);
    }
    printf("kt_cuda_harness rowdigest %d/%d: digest=0x%016llx, errs=%d\n",
           gt, dt, (unsigned long long)digest, errs);
    return errs ? 2 : 0;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    if (argc >= 5 && strcmp(argv[1], "rowdigest") == 0) return cmd_rowdigest(argv[2], atoi(argv[3]), atoi(argv[4]));
    fprintf(stderr, "usage: kt_cuda_harness selftest | rowdigest <recs8.bin> <gate_type> <down_type>\n");
    return 1;
}
