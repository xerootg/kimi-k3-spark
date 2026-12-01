// exacttp dump: one quantized matrix (k x m, type T) times one f32 vector through the CUDA backend's
// production path (quantize_q8_1 + mul_mat_vec_q), with the inputs and the output written to files so a
// portable implementation can be checked for bit identity.
//
// usage: dump <type> <k> <m> <seed> <outdir>
// writes: <outdir>/w.bin (ggml blocks, row-major, m rows of ggml_row_size(type,k) bytes)
//         <outdir>/x.f32  (k floats, the un-quantized input vector)
//         <outdir>/y.f32  (m floats, the CUDA result)
//         <outdir>/meta.txt
// The env the kernel dispatch reads (GGML_CUDA_BATCH_INVARIANT, GGML_CUDA_BI_FUSE) is recorded in meta.txt;
// production (2026-12-01) runs with both set to 1.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <strings.h>

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) { const char * n = ggml_type_name((ggml_type) t); if (n && strcasecmp(n, s) == 0) return (ggml_type) t; }
    fprintf(stderr, "unknown type %s\n", s); exit(1);
}
static void wr(const std::string & p, const void * d, size_t n) {
    FILE * f = fopen(p.c_str(), "wb"); if (!f) { perror(p.c_str()); exit(1); }
    if (fwrite(d, 1, n, f) != n) { perror("fwrite"); exit(1); } fclose(f);
}
int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s type k m seed outdir\n", argv[0]); return 1; }
    const ggml_type type = parse_type(argv[1]);
    const int64_t k = atoll(argv[2]), m = atoll(argv[3]);
    const unsigned seed = (unsigned) atoi(argv[4]);
    const std::string out = argv[5];
    const size_t wbytes = ggml_row_size(type, k) * m;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "no cuda backend\n"); return 1; }
    ggml_init_params ipw = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_init_params ipg = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true };
    ggml_context * ctxw = ggml_init(ipw);
    ggml_context * ctxg = ggml_init(ipg);
    ggml_tensor * w = ggml_new_tensor_2d(ctxw, type, k, m);
    ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctxw, be);
    ggml_tensor * x = ggml_new_tensor_1d(ctxg, GGML_TYPE_F32, k);
    ggml_cgraph * gf = ggml_new_graph_custom(ctxg, 8, false);
    ggml_tensor * y = ggml_mul_mat(ctxg, w, x);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t bufg = ggml_backend_alloc_ctx_tensors(ctxg, be);
    std::mt19937 rng(seed); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> f(k * m); for (auto & v : f) v = nd(rng);
    // a few rows with a wide dynamic range so the fp32 steps see cancellation and tiny/large partials
    for (int64_t r = 0; r < m; r += 97) for (int64_t c = 0; c < k; c++) f[r * k + c] *= (c % 3 == 0) ? 1e-3f : ((c % 7 == 0) ? 40.0f : 1.0f);
    std::vector<uint8_t> q(wbytes);
    std::vector<float> imatrix(k, 1.0f);
    ggml_quantize_chunk(type, f.data(), q.data(), 0, m, k, ggml_quantize_requires_imatrix(type) ? imatrix.data() : nullptr);
    std::vector<float> xv(k); for (auto & v : xv) v = nd(rng);
    // exercise the quantizer's edge: one all-zero q8 block, one block with a single big value
    for (int i = 32; i < 64; i++) xv[i] = 0.0f;
    xv[64] = 300.0f;
    ggml_backend_tensor_set(x, xv.data(), 0, k * sizeof(float));
    ggml_backend_tensor_set(w, q.data(), 0, wbytes);
    ggml_backend_graph_compute(be, gf); ggml_backend_synchronize(be);
    std::vector<float> yv(m);
    ggml_backend_tensor_get(y, yv.data(), 0, m * sizeof(float));
    // run twice more: the result must be deterministic run to run
    for (int r = 0; r < 2; r++) {
        ggml_backend_graph_compute(be, gf); ggml_backend_synchronize(be);
        std::vector<float> y2(m); ggml_backend_tensor_get(y, y2.data(), 0, m * sizeof(float));
        if (memcmp(y2.data(), yv.data(), m * sizeof(float)) != 0) { fprintf(stderr, "NONDETERMINISTIC\n"); return 2; }
    }
    wr(out + "/w.bin", q.data(), wbytes);
    wr(out + "/x.f32", xv.data(), k * sizeof(float));
    wr(out + "/y.f32", yv.data(), m * sizeof(float));
    uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < m * sizeof(float); i++) { h ^= ((uint8_t *) yv.data())[i]; h *= 1099511628211ull; }
    const char * bi = getenv("GGML_CUDA_BATCH_INVARIANT"); const char * bf = getenv("GGML_CUDA_BI_FUSE");
    FILE * mf = fopen((out + "/meta.txt").c_str(), "w");
    fprintf(mf, "type=%s k=%lld m=%lld seed=%u wbytes=%zu rowbytes=%zu digest=%016llx GGML_CUDA_BATCH_INVARIANT=%s GGML_CUDA_BI_FUSE=%s\n",
            ggml_type_name(type), (long long) k, (long long) m, seed, wbytes, ggml_row_size(type, k), (unsigned long long) h, bi ? bi : "(unset)", bf ? bf : "(unset)");
    fclose(mf);
    printf("%s k=%lld m=%lld digest %016llx -> %s\n", ggml_type_name(type), (long long) k, (long long) m, (unsigned long long) h, out.c_str());
    ggml_backend_buffer_free(bufw); ggml_backend_buffer_free(bufg); ggml_backend_free(be);
    return 0;
}
