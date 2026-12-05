// GPU reference rows for GLM-5.3-Flash UD-Q4_K_XL routed experts at prompt-batch widths, computed by the production
// ggml CUDA kernels the way the model builds them (mul_mat_id gate, mul_mat_id up, swiglu_clamp 10, mul_mat_id down).
// Above MMVQ_MAX_BATCH_SIZE tokens a mul_mat_id runs the MMQ tile kernels. Their tile width and stream-k K split
// follow the launch (T tokens, 8 expert channels here); a token's row also depends on its expert's channel and on its
// column tile (its rank among the expert's tokens / the tile width), not on other tokens' values. Each token picks K of
// the 8 records with a skewed distribution (record 0 most, record 7 least), so experts get different token counts;
// the counts are written with each case (ranks are not: launches that split K and have several column tiles cannot be
// checked from these dumps, see f53q checkmmq).
// Companion of flashrow_q4.cpp (the decode-width dumper); same record file format (extract_q4.py / mkown_q4.py).
// usage: flashrow_mmq <recs8.bin> <gate/up type> <down type> <out.bin> <T tokens> <K used> <ncases> [skew] [S]
//        types: ggml numbers, 12 Q4_K, 13 Q5_K, 14 Q6_K; skew >= 0 (0 = uniform picks, default 1.5); S = tokens
//        written per case (default 64; the rows of the other tokens are computed but not written, since a token's
//        row depends on its own input and its place in the launch, not on the other tokens' inputs)
// out.bin: int32 ncases, S, K, 8, T; per case: cnt[8] i32 (tokens of each record), then S sampled tokens, each:
//          tok i32, x[4096] f32, ids[K] i32 (index into the 8 records), out[K][4096] f32
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage: %s recs8 gtype dtype out T K ncases [skew]\n", argv[0]); return 1; }
    const int D = 4096, F = 2048, NE = 8;
    const ggml_type gt = (ggml_type) atoi(argv[2]), dt = (ggml_type) atoi(argv[3]);
    const int T = atoi(argv[5]), K = atoi(argv[6]), ncases = atoi(argv[7]);
    const double skew = argc > 8 ? atof(argv[8]) : 1.5;
    const int S = std::min(T, argc > 9 ? atoi(argv[9]) : 64);
    if (K < 1 || K > NE || T < 1 || S < 1) { fprintf(stderr, "K must be 1..8, T >= 1, S >= 1\n"); return 1; }
    const size_t gsz = ggml_row_size(gt, D) * F, usz = gsz, dsz = ggml_row_size(dt, F) * D;
    FILE * st = fopen(argv[1], "rb");
    if (!st) { perror("recs8"); return 1; }
    std::vector<uint8_t> G(NE * gsz), U(NE * usz), Dn(NE * dsz);
    for (int e = 0; e < NE; e++) {
        if (fread(&G[e * gsz], 1, gsz, st) != gsz || fread(&U[e * usz], 1, usz, st) != usz ||
            fread(&Dn[e * dsz], 1, dsz, st) != dsz) { fprintf(stderr, "read rec %d\n", e); return 1; }
    }
    if (fgetc(st) != EOF) { fprintf(stderr, "recs8 is longer than 8 records of these types\n"); return 1; }
    fclose(st);

    ggml_backend_t be = ggml_backend_cuda_init(0);
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * wg = ggml_new_tensor_3d(ctx, gt, D, F, NE);
    ggml_tensor * wu = ggml_new_tensor_3d(ctx, gt, D, F, NE);
    ggml_tensor * wd = ggml_new_tensor_3d(ctx, dt, F, D, NE);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K, T);
    ggml_tensor * g = ggml_mul_mat_id(ctx, wg, x, ids);
    ggml_tensor * u = ggml_mul_mat_id(ctx, wu, x, ids);
    ggml_tensor * h = ggml_swiglu_clamp(ctx, g, u, 10.0f);
    ggml_tensor * o = ggml_mul_mat_id(ctx, wd, h, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(wg, G.data(), 0, G.size());
    ggml_backend_tensor_set(wu, U.data(), 0, U.size());
    ggml_backend_tensor_set(wd, Dn.data(), 0, Dn.size());

    FILE * out = fopen(argv[4], "wb");
    if (!out) { perror(argv[4]); return 1; }
    int hdr[5] = { ncases, S, K, NE, T };
    fwrite(hdr, 4, 5, out);
    std::mt19937 rng(4242);
    std::vector<float> xv((size_t) D * T), ov((size_t) D * K * T), ov2((size_t) D * K * T);
    std::vector<int32_t> iv((size_t) K * T);
    std::vector<double> w(NE);
    for (int e = 0; e < NE; e++) w[e] = std::pow(0.5, skew * e); // record 0 the most popular
    const float scales[] = { 0.02f, 0.1f, 0.3f, 1.0f, 2.0f, 5.0f, 20.0f };
    for (int c = 0; c < ncases; c++) {
        const float s = scales[c % 7];
        std::normal_distribution<float> nd(0.f, s);
        for (auto & v : xv) v = nd(rng);
        if (c % 11 == 5) for (int i = 0; i < D; i += 3) xv[i] = 0.0f;                  // zeros
        if (c % 13 == 7) xv[rng() % D] = 300.0f;                                        // an outlier
        std::vector<int> cnt(NE, 0);
        for (int t = 0; t < T; t++) {
            // K distinct records, weighted without replacement
            std::vector<double> ww = w;
            for (int k = 0; k < K; k++) {
                std::discrete_distribution<int> dd(ww.begin(), ww.end());
                const int e = dd(rng);
                iv[t * K + k] = e;
                cnt[e]++;
                ww[e] = 0.0;
            }
        }
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }
        ggml_backend_tensor_get(o, ov.data(), 0, ov.size() * 4);
        if (c < 2) {   // determinism: the same graph again gives the same bits
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }
            ggml_backend_tensor_get(o, ov2.data(), 0, ov2.size() * 4);
            if (memcmp(ov.data(), ov2.data(), ov.size() * 4)) { fprintf(stderr, "nondeterministic GPU result\n"); return 1; }
        }
        fwrite(cnt.data(), 4, NE, out);
        // the sample: the first tokens plus an even spread over the rest, so every record's rows appear
        std::vector<int> pick;
        for (int i = 0; i < S; i++) pick.push_back(i < S/2 ? i : (int) ((int64_t) i * T / S));
        std::sort(pick.begin(), pick.end());
        pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
        while ((int) pick.size() < S) pick.push_back(pick.back() + 1 < T ? pick.back() + 1 : pick.front());
        for (int t : pick) {
            const int32_t ti = t;
            fwrite(&ti, 4, 1, out);
            fwrite(&xv[(size_t) t * D], 4, D, out);
            fwrite(&iv[(size_t) t * K], 4, K, out);
            fwrite(&ov[(size_t) t * K * D], 4, (size_t) K * D, out);
        }
        fprintf(stderr, "case %d: tokens per record", c);
        for (int e = 0; e < NE; e++) fprintf(stderr, " %d", cnt[e]);
        fprintf(stderr, "\n");
    }
    fclose(out);
    fprintf(stderr, "wrote %d cases, T=%d, K=%d, types %s/%s\n", ncases, T, K, ggml_type_name(gt), ggml_type_name(dt));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}
