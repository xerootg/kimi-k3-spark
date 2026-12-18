// GPU reference rows for GLM-5.3-Flash routed experts, computed by the production ggml CUDA kernels the way the model
// builds them (mul_mat_id gate, mul_mat_id up, swiglu_clamp 10, mul_mat_id down; the CUDA backend fuses gate+up+GLU
// when adjacent), for checking f53q bit for bit. Any gate/up and down types (ggml numbers): UD-Q4_K_XL 12/13, 13/14,
// 12/14; UD-Q2_K_XL 17/18, 17/23, 18/23. The row order is the environment's: GGML_CUDA_BATCH_INVARIANT=1
// GGML_CUDA_BI_FUSE=1 for the one-warp MoE kernel (production), GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1 for
// the four-warp kernel. Same program as docs/evidence/glm-windows-2026-10-30/nuc-q4/flashrow_q4.cpp plus `synth`.
//
// usage: flashrow <recs8.bin> <gate/up type> <down type> <out.bin> <T tokens> <ncases>
//          8 records gate|up|down from one file (mkown / extract); out.bin: int32 ncases, T, 8; per case: x[T][4096] f32,
//          ids[T][8] i32 (index into the 8 records), out[T][8][4096] f32; `f53q check` reads it
//        flashrow synth <gate/up type> <down type> <T tokens> <ncases>
//          synthetic records and exactly quantisable activations (synth_rows.h); prints the FNV-1a digest of every
//          gate, up and down row (each matrix its own MUL_MAT_ID, the down rows on their own activations), which
//          test_kt.cpp Gate E recomputes offline
// Build (on the GPU box, against a llama.cpp build tree):
//   g++ -O2 -std=c++17 -ffp-contract=off flashrow.cpp -I<tree>/ggml/include -L<tree>/build/bin -lggml -lggml-base \
//       -lggml-cuda -Wl,-rpath,<tree>/build/bin -o flashrow
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "synth_rows.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int D = 4096, F = 2048, NE = 8;

static bool compute(ggml_backend_t be, ggml_cgraph * gf) {
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return false; }
    return true;
}

static int cmd_synth(ggml_type gt, ggml_type dt, int T, int ncases) {
    if (synth::block_bytes(gt) == 0 || synth::block_bytes(dt) == 0) { fprintf(stderr, "synth: types %d/%d not covered\n", (int) gt, (int) dt); return 1; }
    const size_t gsz = synth::gate_bytes(gt), dsz = synth::down_bytes(dt), rec = synth::record_bytes(gt, dt);
    if (gsz != ggml_row_size(gt, D) * F || dsz != ggml_row_size(dt, F) * D) { fprintf(stderr, "synth: block sizes disagree with ggml\n"); return 1; }
    std::vector<uint8_t> R(NE * rec), G(NE * gsz), U(NE * gsz), Dn(NE * dsz);
    synth::records(gt, dt, R.data(), synth::SEED ^ (uint64_t(gt) << 8) ^ uint64_t(dt));
    for (int e = 0; e < NE; e++) {
        memcpy(&G[e * gsz], &R[e * rec], gsz);
        memcpy(&U[e * gsz], &R[e * rec + gsz], gsz);
        memcpy(&Dn[e * dsz], &R[e * rec + 2 * gsz], dsz);
    }
    ggml_backend_t be = ggml_backend_cuda_init(0);
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + 3 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * wg = ggml_new_tensor_3d(ctx, gt, D, F, NE);
    ggml_tensor * wu = ggml_new_tensor_3d(ctx, gt, D, F, NE);
    ggml_tensor * wd = ggml_new_tensor_3d(ctx, dt, F, D, NE);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
    ggml_tensor * xh = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, F, NE, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NE, T);
    ggml_tensor * g = ggml_mul_mat_id(ctx, wg, x, ids);
    ggml_tensor * u = ggml_mul_mat_id(ctx, wu, x, ids);
    ggml_tensor * o = ggml_mul_mat_id(ctx, wd, xh, ids);
    ggml_cgraph * gg = ggml_new_graph(ctx), * gu = ggml_new_graph(ctx), * go = ggml_new_graph(ctx);   // one MUL_MAT_ID each: no fusion
    ggml_build_forward_expand(gg, g);
    ggml_build_forward_expand(gu, u);
    ggml_build_forward_expand(go, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(wg, G.data(), 0, G.size());
    ggml_backend_tensor_set(wu, U.data(), 0, U.size());
    ggml_backend_tensor_set(wd, Dn.data(), 0, Dn.size());
    uint64_t s = synth::SEED, hg = synth::FNV0, hu = synth::FNV0, ho = synth::FNV0;
    std::vector<float> xv((size_t) D * T), hv((size_t) F * NE * T), gv((size_t) F * NE * T), uv((size_t) F * NE * T), ov((size_t) D * NE * T);
    std::vector<int32_t> iv((size_t) NE * T);
    for (int c = 0; c < ncases; c++) {
        synth::acts(xv.data(), D * T, s);
        for (int t = 0; t < T; t++) synth::perm8(&iv[t * NE], s);
        synth::acts(hv.data(), F * NE * T, s);
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_tensor_set(xh, hv.data(), 0, hv.size() * 4);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        if (!compute(be, gg) || !compute(be, gu) || !compute(be, go)) return 1;
        ggml_backend_tensor_get(g, gv.data(), 0, gv.size() * 4);
        ggml_backend_tensor_get(u, uv.data(), 0, uv.size() * 4);
        ggml_backend_tensor_get(o, ov.data(), 0, ov.size() * 4);
        hg = synth::fnv1a(hg, gv.data(), gv.size() * 4);
        hu = synth::fnv1a(hu, uv.data(), uv.size() * 4);
        ho = synth::fnv1a(ho, ov.data(), ov.size() * 4);
    }
    printf("flashrow synth %d/%d T=%d cases=%d: gate 0x%016llx up 0x%016llx down 0x%016llx\n", (int) gt, (int) dt, T, ncases,
           (unsigned long long) hg, (unsigned long long) hu, (unsigned long long) ho);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 6 && std::string(argv[1]) == "synth")
        return cmd_synth((ggml_type) atoi(argv[2]), (ggml_type) atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
    if (argc < 7) { fprintf(stderr, "usage: %s recs8 gtype dtype out T ncases | synth gtype dtype T ncases\n", argv[0]); return 1; }
    const ggml_type gt = (ggml_type) atoi(argv[2]), dt = (ggml_type) atoi(argv[3]);
    const int T = atoi(argv[5]), ncases = atoi(argv[6]);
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
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, NE, T);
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
    int hdr[3] = { ncases, T, NE };
    fwrite(hdr, 4, 3, out);
    std::mt19937 rng(4242);
    std::vector<float> xv((size_t) D * T), ov((size_t) D * NE * T), ov2((size_t) D * NE * T);
    std::vector<int32_t> iv((size_t) NE * T);
    const float scales[] = { 0.02f, 0.1f, 0.3f, 1.0f, 2.0f, 5.0f, 20.0f };
    for (int c = 0; c < ncases; c++) {
        const float s = scales[c % 7];
        std::normal_distribution<float> nd(0.f, s);
        for (auto & v : xv) v = nd(rng);
        if (c % 11 == 5) for (int i = 0; i < D; i += 3) xv[i] = 0.0f;                  // zeros
        if (c % 13 == 7) xv[rng() % D] = 300.0f;                                        // an outlier
        for (int t = 0; t < T; t++) {
            std::vector<int> p = { 0, 1, 2, 3, 4, 5, 6, 7 };
            std::shuffle(p.begin(), p.end(), rng);
            for (int k = 0; k < NE; k++) iv[t * NE + k] = p[k];
        }
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * 4);
        if (!compute(be, gf)) return 1;
        ggml_backend_tensor_get(o, ov.data(), 0, ov.size() * 4);
        if (c == 0) {   // determinism: the same graph again gives the same bits
            if (!compute(be, gf)) return 1;
            ggml_backend_tensor_get(o, ov2.data(), 0, ov2.size() * 4);
            if (memcmp(ov.data(), ov2.data(), ov.size() * 4)) { fprintf(stderr, "nondeterministic GPU result\n"); return 1; }
        }
        fwrite(xv.data(), 4, xv.size(), out);
        fwrite(iv.data(), 4, iv.size(), out);
        fwrite(ov.data(), 4, ov.size(), out);
    }
    fclose(out);
    fprintf(stderr, "wrote %d cases, T=%d, types %s/%s\n", ncases, T, ggml_type_name(gt), ggml_type_name(dt));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}
