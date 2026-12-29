# evo-1 HIP window, 2026-12-28 19:40Z to 2026-12-29 02:00Z (last measurement 01:59Z)

Box: evo-1 (gfx1151 APU). Environment in `logs/env.txt` (kernel, GPU clock table, platform profile, HIP and Mesa versions). Model: GLM-5.3-Flash UD-Q2_K_XL. Fork base cd9381599 (production pin).
`f53q-warm` stayed up; `glm53-evo1` was stopped for the window (owner: "just take evo-1").

Files: `*.jsonl` = `llama-bench -o jsonl` (one json per test; fields `backends`, `n_depth`, `n_prompt`, `n_gen`, `avg_ts`),
`server-bench-v*.jsonl` = `bench.py` against a local `llama-server`, `tbo/*.txt` = `test-backend-ops perf|test`,
`logs/evo-*.out` = the driver scripts' stdout (build hashes, test summaries, timestamps),
`logs/vulkan-device-lost-2026-12-28.txt` = journal counts of the Vulkan head's crashes.

Builds by leg (all HIP unless named Vulkan):
- `hip-r1/r2`, `hip-nofa`, `hip-b`, `hip2-b`, `hip3-b`: fork main cd9381599 (unpatched; dense attention everywhere).
- `vk-r1/r2`: Vulkan, cd9381599.
- `hipsp2-a/b`, `tbo/tbo-hipsp-*`: e1d08aadc (sparse on RDNA with the GCN thresholds; the first attempt on 0804eed44 aborted, `logs/evo-sparse.out`).
- `hipsp3-a/b`, `fuse-a/b`, `plain-a`, `bi-only`: b3dcf6455 (sparse from 4k; identical to the GCN rule at depth 0 and 32k).
- `fuse-v4`, `server-bench-v4`: 6cdb54484 (one block per tile under batch invariance, plus a comment commit).
- `fuse-v5`, `server-bench-v5`: 5b45a90eb (fixed parallel-blocks, cap 64).
- `fuse-p16`: 5b45a90eb with the cap edited to 16 (uncommitted experiment, `logs/evo-p16.out`).
- `fuse-v7`, `server-bench-v7`, `tbo/tbo-hipsp7-*`: 566897186 (PR head: cap 16).

## llama-bench, cd9381599, -fa on -b 2048 -ub 2048, HIP and Vulkan interleaved (`hip-r1`, `vk-r1`; `hip-r2`, `vk-r2` repeat tg at d0 and 32k to 0.1)

| depth | HIP pp / tg | Vulkan pp / tg |
|---|---|---|
| 0 | 223.8 / 17.30 | 278.4 / 18.91 |
| 8192 | 165.0 / 16.21 | 203.0 / 18.30 |
| 32768 | 84.7 / 14.05 | 104.2 / 17.82 |

HIP with `-fa off` at 32k: 2.45 tg (`hip-nofa`).

## Root cause 1: sparse (top-k) flash attention was GCN-only on HIP
`fattn.cu` `tile_shall_use_sparse` was gated on GCN and `fattn-tile.cuh` compiled the sparse variant only under GCN.
GLM's DSA layers (11 of 45; head 512/512, 64 query heads on one KV head, top-k 2048) ran the dense kernel over the
whole KV cache. Per op (`tbo/tbo-hip-FLASH_ATTN_EXT.txt`, `tbo/tbo-hipsp3-...`, `tbo/tbo-vk-...`; hsk=512 nb=1
n_kv_max=2048 kv=49152, us): HIP dense 478 / 886 (1 / 2 heads), HIP sparse 114 / 183, Vulkan 51 / 74 (9-12x -> 2.2-2.5x).
Fix: xerootg/llama.cpp#43. `hipsp2-a` vs `hip-b`/`hip-r1`: 32k tg 14.1 -> 15.5, 32k pp 84.7 -> 123.6; depth 0 unchanged (17.3).
Threshold experiment (`hipsp3-a` sparse from 4k vs `hip3-b` dense, unpatched): 4k 16.67 vs 16.63, 8k 15.79 vs 16.23,
16k 15.71 vs 15.45. Sparse loses at 8k and wins at 16k, so the GCN rule (sparse from 16k) stays.

## Root cause 2 (review finding): HIP tile/vec launches were not batch-invariant
The non-stream-K parallel-blocks search depends on the stream count and on the batch's KV length. Fixed in #43 (AMD only)
with a block count from fixed inputs. One block per tile first (`fuse-v4`): 32k tg 13.63. Cap 64 (`fuse-v5`): 16.92 / 15.89.
Cap 16 (`fuse-p16`, r=2): 17.54 / 15.84. PR head (`fuse-v7`): 17.49 / 15.91.
Server (`server-bench-v7.jsonl`; 4 slots, production fusion env, batch invariance on, non-unified KV): quicksort 256
md5 980acb7d36 at C1 twice and on all four C4 streams (C4 aggregate 41.6-41.8 tok/s, 10.5-11.1 per stream);
`bench.py long_prompt(24576, seed=11)` 64 tokens 29989ff6ab alone, next to a 40k stream, and alone again.
`tbo/tbo-hipsp7-FLASH_ATTN_EXT-test-bi.txt`: 4520 OK (run with `GGML_CUDA_BATCH_INVARIANT=1`, see `logs/evo-bi7.out`).
`test-moe-bank-invariant`: OK on cd9381599, 0804eed44, e1d08aadc, 6cdb54484, 5b45a90eb and 566897186 (`logs/evo-bench.out`, `evo-sparse*.out`, `evo-bi*.out`; not run on b3dcf6455 or the p16 experiment).
HIP does not match the Spark CUDA gold ce2fc95752 (different kernels; not claimed).

## Production fusion knobs on HIP (`fuse-a`, `fuse-b`, `plain-a`, `bi-only`; build b3dcf6455)
GGML_CUDA_FUSE_KDA / GDN_STATE / GDN_STATE_MULTI / HC / CONV_STATE, Q8_REUSE, BATCH_INVARIANT + BI_FUSE:
tg depth 0 17.49 / 17.48 (plain leg in the same session 16.54, after a 32k prefill leg); 32k 15.84 / 15.90 (sparse without
the knobs 15.55); pp 32k 124.9. Batch invariance alone (`bi-only`): 17.10 / 15.57.

## Remaining HIP vs Vulkan per-op gaps (`tbo/`, HIP time / Vulkan time)
- GATED_DELTA_NET: median 1.70x over 43 shapes; T=1 rows 1.24-1.74x; head_count=16 prefill rows (T >= 2048) 3.2-5.5x,
  head_count=4 rows about 1.0-1.4x. (GLM's KDA layers are 34 of 45; the perf shapes are generic, not GLM's.)
- MUL_MAT_ID (MoE): median 1.51x; n=1 1.2-1.4x; n=8 iq2_xs 3.3-4.3x (RDNA3 mmvq cap of 4 -> fallback), other types
  about 1-2x; n >= 32 1.5-3.8x (MMQ without MFMA).
- TOP_K: median 5.89x; k=2048 at 8k-32k rows 2.9-7.6x (42-131 us vs 6-28 us).
- MUL_MAT dense GEMV n=1: iq2_xs 1.34x, iq3_xxs 1.31x, q5_K 1.04x, q6_K 1.11x, q8_0 1.06x; n=512 q8_0 1.72x, q6_K 1.54x.
- FLASH_ATTN_EXT sparse gather after the fix: 2.2-2.5x of Vulkan (tile config tuning).
- GET_ROWS median 1.97x, SSM_CONV 1.48x, SOFT_MAX up to 4.70x (small absolute).
- HIP `perf -o SOFT_MAX` memory-faulted after `ne=[65536,16]` (`tbo/tbo-hip-SOFT_MAX.txt`); Vulkan `perf -o FLASH_ATTN_EXT`
  died with `vk::DeviceLostError` (`tbo/tbo-vk-FLASH_ATTN_EXT.txt`).

## Production incident found in passing (`logs/vulkan-device-lost-2026-12-28.txt`)
`glm53-evo1` (Vulkan head) logged 61 "device lost" exits in ten days (41 on Dec 22). The 22 exits with a timing line
just before them were all processing a 60k-88k token prompt. The dmesg lines captured at 19:50Z (in the crash file) show the Dec 28
exit as an amdgpu compute ring timeout and reset; the ring buffer had rotated by the end of the window. The Dec 28 exit happened at 11:49 local, during the lease drain.
