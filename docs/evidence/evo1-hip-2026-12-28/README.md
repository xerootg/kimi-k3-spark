# evo-1 HIP window, 2026-12-28 (19:40Z to ~01:40Z next day)

Box: evo-1 (gfx1151, ROCm 7.1.52801, Mesa 26.2.4, kernel 7.0.0-48, performance governor, sclk 3000).
Model: GLM-5.3-Flash UD-Q2_K_XL. Fork base cd9381599 (production pin). f53q-warm stayed up; glm53-evo1 stopped.
Raw files: bench/*.jsonl (llama-bench, one json per test), tbo/*.txt (test-backend-ops perf/test), bench/evo-*.out.

## llama-bench, cd9381599, -fa on -b 2048 -ub 2048, interleaved HIP/Vulkan (r1 and r2 agree to 0.1)

| depth | HIP pp / tg | Vulkan pp / tg |
|---|---|---|
| 0 | 223.8 / 17.30 | 278.4 / 18.91 |
| 8192 | 165.0 / 16.21 | 203.0 / 18.30 |
| 32768 | 84.7 / 14.05 | 104.2 / 17.82 |

HIP -fa off at 32k: 2.45 tg (not viable).

## Root cause 1: sparse (top-k) flash attention was GCN-only on HIP
fattn.cu `tile_shall_use_sparse` gated on GCN; fattn-tile.cuh compiled the sparse variant only under GCN.
GLM DSA layers (11 of 45; head 512/512, 64 q heads on 1 kv head, top-k 2048) ran the dense kernel over the whole KV.
Per op (test-backend-ops perf, hsk=512 nb=1 n_kv_max=2048 kv=49152, us): HIP dense 478/886, HIP sparse 114/183, Vulkan 51/74.
Fix: xerootg/llama.cpp#43. llama-bench: 32k tg 14.05 -> 15.55, 32k pp 84.7 -> 123.6; depth 0 unchanged.
Lower thresholds (sparse from 4k) measured: 4k 16.67 vs 16.63, 8k 15.79 vs 16.23, 16k 15.71 vs 15.45: crossover near 16k, GCN rule kept.

## Root cause 2 (review finding): HIP tile/vec launches were not batch-invariant
Non-stream-K parallel_blocks search depends on stream count and batch KV length. Fixed in #43 (AMD only):
fixed block count (selection size / constant). One block per tile first: 32k tg 15.9 -> 13.6; fixed count: 15.89.
Server (4 slots, production fusion env, batch invariance on): quicksort md5 980acb7d36 at C1 x2 and all 4 C4 streams
(C4 agg 41.9 tok/s, 10.6-11.1 per stream); 24k-prompt stream ac5ab4829f alone, next to a 40k stream, alone again.
HIP does not match the Spark CUDA gold ce2fc95752 (different kernels; not claimed).

## Production fusion knobs on HIP (GGML_CUDA_FUSE_KDA/GDN_STATE/HC, Q8_REUSE, BATCH_INVARIANT, BI_FUSE)
tg: depth 0 17.30 -> 17.49; 32k 15.55 -> 15.84/15.90. pp 32k 124.9.

## Remaining HIP vs Vulkan per-op gaps (test-backend-ops perf, hip us / vk us)
- GATED_DELTA_NET (KDA, 34 layers): decode T=1 1.5-1.7x slower; prefill T>=2048 4-5.5x slower (HIP prefill loss).
- MUL_MAT_ID (MoE): n=1 1.2-1.4x; n=8 3-4x (RDNA3 mmvq cap 4 -> sync fallback); n>=32 1.5-3.8x (MMQ without MFMA).
- TOP_K k=2048: 3-7x slower (42-130 us vs 6-28 us) for 8k-32k rows; about 50 us per DSA layer.
- MUL_MAT dense GEMV n=1: iq2_xs/iq3_xxs 1.3x; q5_K/q6_K/q8_0 1.05-1.1x; prefill n=512 q8_0 1.7x, q6_K 1.5x.
- FLASH_ATTN_EXT sparse gather itself: 2-2.5x of Vulkan per op after the fix (tile config tuning).
- GET_ROWS 2x, SSM_CONV 1.5x, SOFT_MAX up to 4.7x (small absolute).
- HIP SOFT_MAX memory-faults in test-backend-ops perf after ne=[65536,16] (HSA_STATUS_ERROR_MEMORY_FAULT). Vulkan
  test-backend-ops perf FLASH_ATTN_EXT hit vk::DeviceLostError (same class as production crashes).

## Production incident found in passing
glm53-evo1 (Vulkan head) crashed 61 times in 10 days (41 on Dec 22): amdgpu comp ring timeout -> device lost ->
ABRT -> restart, every time during prompt processing of 60k-88k prompts. One at 11:49 Dec 28 during the lease drain.
