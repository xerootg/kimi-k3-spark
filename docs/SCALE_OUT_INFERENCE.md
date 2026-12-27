# Scale-Out Inference Across Owned Boxes (Design Comparison, 2026-12-26)

Goal: an inference architecture where adding owned hardware raises tokens per second (single stream, multiple streams, or both) for **GLM-5.3-Flash** today and for heavier MoE models later (such as Flash `UD-Q4_K_XL` at 182 GiB and a 2.8T-parameter MoE reading ~44 GB/token), instead of relying on one fast box holding a 100 % cache hit. **Output must remain byte-identical to the single-box reference** ("math is math; a different answer is wrong").

All numbers in the tables and prose below are computed by [tools/scaleout/model_shapes.py](../tools/scaleout/model_shapes.py) directly from this repository's raw evidence (`kw/tokbreak-A2.txt`, `flash-roofline/spine-and-rdbw.txt`, `msab`, `msab2`, `docs/experiments.md` `msab3`, `tools/exacttp/RESULT.md`, `f53q-q2`, `tp/rtt`) plus the 2026-12-19 `evo-1` measurements. The loaned test box (`node-B`) is excluded; every configuration is sized on owned hardware (`Spark`, `evo-1`, `nuc1`, `nuc2`, and hypothetical added evo-class or NUC-class boxes).

---

## 0. Closed Paths (Measured, Do Not Re-Propose)

- **Misses-only remote expert tier (`REMOTE_MULTI`, fork #35):** Wins when the Spark is RAM-starved (`msab2`, bank 60000: distinct 2/3/4 streams 146/182/213 -> 108/143/163 ms, gold), and **loses by 17–32 %** at bank 78000 (`msab3`: 93.4/115.2/135.4 ms without tier vs 115.5/146.2/165.7 ms with tier). It adds RAM capacity for misses, not speed.
- **Resident expert offload (`REMOTE_SINGLE`, fork #1):** Lost 10 % with a NUC partner because the NUC's 0.3–0.4 ms reply misses the Spark's ~0.3 ms per-layer window.
- **Spark single-stream kernel tuning:** Trace A2 (`kw/tokbreak-A2.txt`) reads 9.24 GB/token (6.42 GB active trunk dense + 2.82 GB routed experts) in 53.8 ms wall (55.8 ms kernel sum overlapping across CUDA streams; 171.8 GB/s whole-token, 187.1 GB/s partitionable GEMV average vs 227 GB/s mmvq ceiling). Device bank (`w1`/`w2`), launch diet (`q8`), and MoE prefetch (`moe-vec-k-fast`) are measured and closed.

---

## 1. Metric Definitions & Verified Inputs

Every comparison table uses one fixed definition per column:
- **1 stream (tok/s):** steady-state `1000 / pass_ms` for one active stream.
- **4 distinct streams agg [per-stream]:** aggregate `4 * 1000 / pass_ms` (or sum across replicas/stages) for four **distinct** conversations (distinct prompts -> distinct routed experts, per the `msab` canary rule).
- **Prompt read (tok/s):** sustained prefill rate on a 16k prompt / 2048-token ubatch. For Shape 3, both single-prompt and multi-prompt aggregate rates are shown explicitly.

Parsed raw inputs (`python3 tools/scaleout/model_shapes.py`):
- **Spark** (108 GiB usable RAM, 227 GB/s mmvq ceiling): trace A2 wall 53.8 ms (55.8 ms kernel sum = 29.3 ms dense GEMVs + 17.1 ms routed experts + 9.4 ms owner-only incl. 1.6 ms `output.weight` Q4_K). Prod `msab3` (bank 78000, no remote): 15.6 tok/s (1 stream), 93.4 / 115.2 / 135.4 ms (21.4 / 26.0 / 29.5 tok/s agg for distinct 2/3/4). Cold 19k prefill 235 tok/s (347 warm); live mixed coding prefill ~73 tok/s (30–40 GB/ubatch NVMe floor at ~12 GB/s).
- **evo-1** (180 GiB OS+UMA RAM, **164 GiB GPU-accessible** = 4 GiB UMA + 160 GiB GTT under current `ttm.pages_limit`, 256-bit LPDDR5X-8533, PCIe 10GbE, 53 us 64 B ICMP ping RTT to Spark): holds Flash Q2 (~102 GiB) 100 % resident with zero NVMe reads. Measured 2026-12-19:
  - **Vulkan (`RADV`):** `llama-bench` 18.13 tg (`d0`) / 17.57 tg (`d32k`), `llama-server` 18.95 tg (short) / 18.24 tg (16k) / 17.91 tg (31k) -> **168–175 GB/s** effective whole-token; prefill 255 (`d0`) / 216.9 (16k) / 169.7 (31k) tok/s.
  - **HIP (`ROCm 7.1`, `gfx1151`):** `llama-bench` 17.00 tg (`d0`) / 13.86 tg (`d32k`) / 9.20 tg (`d128k`) -> **157 -> 128 -> 85 GB/s** effective; prefill 236.7 (`d0`) / 167.8 (16k) / 130.2 (31k) tok/s.
- **nuc1 & nuc2** (62 GiB usable RAM each, USB 10GbE): exact `Q5_K` GEMV 73.7 GB/s (14T) / 63.7 GB/s (8T) of 81.8 GB/s streaming (`tools/exacttp/RESULT.md`); exact `f53q` Q2 experts 197 us/pair = 42.6 GB/s (`f53q-q2/README.md`) -> blended 60.3 GB/s decode. 16 KiB TCP RTT to Spark: 118 us stock, 81–86 us tuned (`tp/rtt/NOTES-nuc-usb-driver.txt`); subtracting the 27.8 us 32 KiB wire serialization leaves **90.2 us stock / 55.7 us tuned** wire-free base RTT + USB overhead.
- **Real traffic (26.5 h `msab` audit):** median context 91k, 70 % of tokens generated with 2–4 streams decoding concurrently, prompt passes reading 30–40 GB from NVMe on the Spark.

---

## 2. Side-by-Side Comparison (Script-Generated)

### Table 1: GLM-5.3-Flash UD-Q2_K_XL (Today's 4 Owned Boxes + `2x evo-class` Reference)

| Shape (configuration) | 1 stream (tok/s) | 4 distinct streams agg [per-stream] | Prompt read, 16k / 2048-ub (tok/s) | +1 evo-class box (1s / 4s agg) | +1 NUC-class box (1s / 4s agg) | Fits 2.8T MoE (44 GB/tok)? |
|---|---|---|---|---|---|---|
| **Baseline: Spark alone** (bank 78000, prod `msab3`) | 15.6 | 29.5 [7.4] | 235 cold / 73 live | — | — | No (108 GiB RAM; NVMe wall) |
| **1. Exact TP** (Spark + evo-1 HIP, 10GbE; needs AMD exact kernels) | 21.0 (20.1 @32k) | 41.0 [10.3] | 120 (12.7 GiB wire!) | +4.2 / +8.6 (20G bond star TX) | +1.8 / +4.1 (USB base RTT) | Only w/ RoCE (<10 us): 16.7 1s (10GbE: 8.4) |
| **1b. Exact TP** (all 4 boxes, USB tuned 56 us base) | 23.2 (20.9 stock) | 44.2 [11.1] | <120 (wire-bound) | +1.5 / +0.9 (star TX wall) | +0.1 / -1.4 (star TX wall) | No on 10GbE/USB |
| **2a. Layer Pipeline** (2x evo-class Vulkan, **exact**; needs 2nd evo) | 18.1 | 53.3 [13.3] (2x2) | 412 (16k) / 341 (2k) | +0.0 / +1.2 (+16.6 @6s: 65.0->81.6) | hurts GPU stage (use NUC-only) | **Yes**: 7x evo = 3.8 1s / 24.3 @7s |
| **2b. Layer Pipeline** (Spark + evo-1, **non-exact**; needs cross-ISA) | 18.3 (17.8 HIP) | 54.6 [13.7] (2x2) | 434 (16k) / 379 (2k) | -0.1 / +0.3 (+15.0 @6s: 66.6->81.6) | -4.2 / -12.9 (NUC drag) | Only w/ homogeneous GPU stages |
| **2c. Layer Pipeline** (all 4 boxes, 18/17/5/5 L; non-exact) | 12.2 (NUC drag) | 46.3 [11.6] (4x1) | 189 (NUC CPU wall) | +0.8 / +5.8 | -1.7 / -4.5 | Only w/ matched GPU stages |
| **3. Whole Replicas + Pair** (Spark + evo-1 + nuc1+2) | 18.1 (evo) / 15.6 (Spark) | 49.0 [11.1–15.6] (1(Spark)+3(evo-1); 2+2=48.8) | 217 (1p) / 494 (3p agg) | +0.0 / +12.1 (+15.9 @6s: 60.4->76.3) | +0 alone (pair: +1.0 @6s; 2nd pair +0.0 @6s; +11.0 saturated) | **No** (model > any 1 box) |

### Table 2: Exact TP Reality Check (`EXACT_TENSOR_PARALLEL.md` vs Measured `evo-1`)

| Case | Partner BW (GB/s) | Link model (wire-free base + NIC) | Syncs | Wire (MiB/pass) | Fixed + Compute + Link (ms) | Total (ms) | Speed (tok/s) |
|---|---|---|---|---|---|---|---|
| Old doc projection (Halo 220, 40 us, no wire) | 220 | 40 us ideal | 138 | 6.62 | 9.4 + 23.2 + 5.6 | 38.2 | **26.2** (26.2/s) |
| Spark + evo-1 HIP d0 (1 stream, 10GbE) | 157 | 53 us + 1.18 GB/s | 138 | 6.34 | 9.4 + 25.2 + 12.9 | 47.6 | **21.0** (21.0/s) |
| Spark + evo-1 HIP d32k (1 stream, 10GbE) | 128 | 53 us + 1.18 GB/s | 138 | 6.00 | 9.4 + 27.5 + 12.6 | 49.6 | **20.1** (20.1/s) |
| Spark + evo-1 optimistic 200 GB/s (1s, 10GbE) | 200 | 53 us + 1.18 GB/s | 138 | 6.74 | 9.4 + 22.4 + 13.3 | 45.2 | **22.1** (22.1/s) |
| Spark + 2x evo-1 HIP d0 (1s, 20G bond star TX) | 314 | 53 us + 2.0 GB/s | 138 | 10.77 | 9.4 + 17.3 + 13.0 | 39.7 | **25.2** (25.2/s) |
| Spark + evo-1 + 2 NUCs (1s, USB tuned) | 278 | 56 us + 2.0 GB/s | 138 | 13.87 | 9.4 + 18.7 + 15.0 | 43.1 | **23.2** (23.2/s) |
| Spark + evo-1 + 2 NUCs (1s, USB stock) | 278 | 90 us + 2.0 GB/s | 138 | 13.87 | 9.4 + 18.7 + 19.7 | 47.8 | **20.9** (20.9/s) |
| Spark + evo-1 HIP d0 (4 distinct streams, 10GbE) | 157 | 53 us + 1.18 GB/s | 138 | 25.34 | 13.7 + 53.9 + 29.8 | 97.5 | **41.0** (10.3/s) |
| Spark + evo-1 200 GB/s (1s, 100GbE RoCE 8 us) | 200 | 8 us + 11.5 GB/s | 138 | 6.74 | 9.4 + 22.4 + 1.7 | 33.6 | **29.8** (29.8/s) |

### Table 3: Heavier Models (Flash UD-Q4_K_XL and 2.8T MoE @ 44 GB/token)

| Model & Cluster | GPU RAM vs Weights | Shape 3 (Replicas) | Shape 2 (Pipeline, Vulkan 168 GB/s) | Shape 1 (Exact TP, HIP 157 GB/s) |
|---|---|---|---|---|
| **Flash Q4** (182 GiB, 14.1 GB/tok) on 2x evo-class | 328 GiB (146 GiB KV, 0 NVMe) | Does not fit 1 box (182 > 164 GiB GPU RAM) | **11.9** 1s / **33.6** @4s (2x2, **exact**) | Needs AMD exact kernels + RoCE |
| **Flash Q4** (182 GiB, 14.1 GB/tok) on Spark + evo-1 | 272 GiB (90 GiB KV, 0 NVMe) | Does not fit 1 box | 12.1 1s / 34.4 @4s (non-exact; needs cross-ISA) | Same cross-ISA barrier + 10GbE wall |
| **2.8T MoE** (~1050 GiB, 44 GB/tok) on 7x evo-class | 1148 GiB (98 GiB KV, 0 NVMe) | **Impossible** (6x+ larger than any box) | **3.8** 1s / **24.3** @7s (7x1, **exact**) | 10GbE (1.18 GB/s): 8.4 1s (prefill dead) / **RoCE: 16.7 1s** |

---

## 3. Shape 1 — Split Inside Each Layer (Exact Tensor Parallelism)

### Paper check of `glm5-next.cpp`: sync count and wire volume
Walking `src/models/glm5-next.cpp` (45 trunk layers = 34 KDA + 11 DSA; 3 leading dense FFN + 42 MoE; `n_embd = 4096`, `d_inner_kda = 8192`, `d_attn_dsa = 16384`, `n_ff_dense = 12288`, `top_k = 8`):
- **34 KDA layers (2 RTTs/layer):** (1) owner sends `cur` (16 KiB), partner runs its subset of 64 KDA heads and returns its slice of `gated` (32 KiB total); (2) owner sends its own slice of `gated` (smart delta-send), partner runs its output rows of `wo` and returns its slice (16 KiB total). Replicating the tiny low-rank `ssm_f_a`/`ssm_g_a` (1.1 MB/layer = 38 MB total) avoids an extra RTT.
- **11 DSA layers (2 RTTs/layer):** owner runs `wq_a`, `wkv_a_mqa`, and the indexer (`163.7 MB` across 11 layers = `0.87 ms` total on Spark), sends `qr + kv_cmpr + sel` (~16 KiB), receives partner's slice of `kqv_out` (64 KiB total); second RTT delta-sends `kqv_out` and gathers `wo` rows.
- **3 dense FFN layers (2 RTTs/layer):** `gate/up` -> gather `h` (48 KiB total) -> delta-send `h` -> gather `down` rows (16 KiB total).
- **42 MoE layers (1 RTT/layer):** assigning the whole shared expert to one box per layer avoids an inner sync on `ffn_down_shexp` (splitting `ffn_down_shexp` would raise total syncs to 180). Owner sends `cur_ffn` (16 KiB) + top-8 IDs; partner returns its routed expert rows (`s * 8 * 16 KiB`) plus the shared expert row if assigned.
- **Total:** **138 sync RTTs/token** (139 if `output.weight` Q4_K is split), carrying **6.34 MiB/token** (1 stream), **25.34 MiB/pass** (4 distinct streams), and **12.67 GiB** per 2048-token prefill ubatch on a 2-box Spark + `evo-1` split.

### Checking `EXACT_TENSOR_PARALLEL.md` against `evo-1`'s real numbers
The Dec 1 projection (**26 tok/s** with Halo, **29 tok/s** with Halo + 2 NUCs) assumed 220 GB/s partner speed and 40 us per sync with zero wire serialization. Against `evo-1`'s real numbers:
1. **53 us is 64-byte ICMP ping, not a 16–64 KiB TCP exchange.** At 1.18 GB/s effective 10GbE TCP payload (MTU 1500), 138 syncs carrying 6.34 MiB take `7.31 ms` base RTT + `5.63 ms` half-duplex wire serialization = **12.9 ms/token** (2.3x the old doc's 5.6 ms).
2. **HIP vs Vulkan bandwidth:** Vulkan cannot match GB10 bit-for-bit without rewriting every GLSL shader (zero `GGML_CUDA_BATCH_INVARIANT` support in `ggml-vulkan`). HIP (`ROCm 7.1`, `gfx1151`) is the only realistic AMD path and currently runs Flash at **17.00 tok/s (`d0`) / 13.86 (`d32k`) / 9.20 (`d128k`)**, i.e., **157 -> 128 -> 85 GB/s** effective — far below 220 GB/s, and degrading sharply at coding context lengths.
3. **Result:** Spark + `evo-1` HIP on 10GbE drops from the projected 26.2 tok/s to **21.0 tok/s (`d0`) / 20.1 tok/s (`d32k`)** (22.1 tok/s even if HIP reaches 200 GB/s). Adding `nuc1` + `nuc2` forces unicast star fan-out (`13.87 MiB/token` across Spark's 20G bond) and hits the USB RTT barrier (`56 us` wire-free base tuned / `90 us` stock), yielding **23.2 tok/s tuned / 20.9 tok/s stock** — far short of 29 tok/s, and adding a 3rd NUC to that 4-box cluster adds `+0.1` 1s and **`-1.4 tok/s`** at 4 streams because star TX saturates.
4. **4 distinct streams and prefill:** At 4 distinct streams, wire traffic quadruples to 25.34 MiB/pass (`29.8 ms` link tax), giving **41.0 tok/s agg** (10.3/stream) — **worse than running Spark and `evo-1` as two independent replicas (49.0 tok/s)**. On a 2048-token prompt ubatch, 12.67 GiB across 10GbE takes **11.5 s of pure wire transfer**, collapsing prefill to **120 tok/s** (slower than either box alone).

### Exact kernels missing on AMD (`gfx1151`, HIP and Vulkan)
Inspected on `xerootg/llama.cpp` `main`:
- **`quantize_q8_1` (`quantize.cu`):** GB10 `-use_fast_math` lowers `1/d` to NVIDIA `MUFU.RCP` (23-bit LUT) with FTZ and RZ rounding. AMD `v_rcp_f32` differs by 1 ULP; HIP needs the emulated `rcp.bin` table (or a shared portable IEEE spec on both CUDA and HIP).
- **`Q5_K`, `Q6_K`, `Q8_0`, `Q4_K` dense GEMVs (`mmvq.cu`, `vecdotq.cuh`):** On `gfx1151` (`RDNA3_5`), `get_device_table_id` selects `MMVQ_PARAMETERS_RDNA2`, where `calc_nwarps` returns **`1`** (1 warp = 32 threads/row) vs GB10's **`4`** (128 threads/row, `((w0+w1)+w2)+w3`). `tools/exacttp/RESULT.md` already proved that wrong `nwarps` changes 4,924 of 8,192 rows (60 %) by 1–2 ULP. Even forcing `nwarps=4` on wave32 still diverges on FTZ and SASS FMA contractions (`SPEC-q5k.md`: Q6_K fuses the final add where Q5_K does not).
- **GPU `IQ2_XS`/`IQ3_XXS`/`IQ4_XS` MoE GEMVs:** Only CPU `f53q` (x86 AVX-VNNI, certified on Intel NUCs and Zen 5 `evo-1`) is certified today; HIP `get_mmvq_mmid_max_batch_rdna3` (`mmvq.cu:257-273`) also caps MoE mmvq at batch `4` for `IQ2_XS`/`IQ3_XXS` and `6` for `IQ4_XS` vs GB10's `8`.
- **KDA recurrence (`gated_delta_net.cu`) & `ssm_conv` & `l2_norm`:** Uses `expf`, `log1pf`, `rsqrtf`, `sigmoid` — AMD `v_exp_f32`/`v_rsq_f32` diverge from NVIDIA `MUFU.EX2`/`MUFU.RSQ` and compound across every token in the recurrent state.
- **MLA/DSA sparse attention (`fattn-vec.cuh`, `fattn-tile.cuh`, `fattn.cu`) + `lightning_indexer` + `top_k`:** Multiple `#ifdef GGML_USE_HIP` dispatch/math paths, `bi_split` chunking, and `exp2` precision differences.
- **Norms & mHC (`norm.cu`, `dsv4_hc_*`):** `rms_norm_f32` uses `rsqrtf` + warp reduction tree; `dsv4_hc_comb` Sinkhorn uses softmax/div.
- **Vulkan (`ggml-vulkan`):** Zero `BATCH_INVARIANT` support and completely separate GLSL shaders; nothing is GB10-exact.

### What must be written, exactness proof, and where Shape 1 cannot scale
- **Work required:** Full cross-ISA exact kernel suite on HIP (above), row-ownership graph builder, low-latency framing, and a **stateful KDA head commit/rollback protocol** (unlike stateless experts, a lost reply leaves remote KDA state advanced and diverged). Effort: multiple months.
- **Exactness proof:** Fixed output-row partition + per-op SASS/portable arithmetic spec verified at 0 differing bytes against GB10 dumps (`tools/exacttp/` pattern), followed by full-server gold md5 gates (`ce2fc95752`, `145c14aa8b`, `6cd344fde7`, distinct `msab` prompts).
- **Where it cannot scale:** **Dead on 10GbE** for multi-stream decode and prompt prefill; **dead with USB NUCs**; star unicast TX saturates the owner NIC at 2+ partners (`+0.1 / -1.4` adding a 3rd NUC); owner fixed tail (9.4 ms) imposes a hard Amdahl wall. Shape 1 only pays off with **RDMA/RoCE (<10 us, >=100 GbE)** AND when single-stream latency on a 44 GB/token model is the bottleneck (where 7 evo-class boxes on 100G RoCE at measured HIP 157 GB/s reach **16.7 tok/s** single stream, vs **8.4 tok/s** on single-NIC 10GbE with dead prefill).

---

## 4. Shape 2 — Split by Layer Range (Pipeline Parallelism)

### Mechanism, state locality, and exact wire payload
Box 0 owns `token_embd` + layers `0..k1-1`; Box 1 owns `k1..k2-1`; the last box owns `k_{S-1}..44` + `output_norm` + `output.weight` + sampling, and returns only the 4-byte sampled token ID to Box 0.
- **Boundary payload:** GLM-5.3-Flash uses mHC (`hc = 4`, `glm5-next.cpp:53,753-756`), so the inter-layer residual `inpL` is `[4096, 4]` f32 = **64 KiB/token** (not 16 KiB).
- **Stage cut rule:** Place every cut on a KDA layer boundary (34 of 45 layers). Never cut between a full-indexer DSA layer and its shared-indexer follower, avoiding any need to ship `prev_sel` across the wire.
- **Link cost:** `S - 1` one-way hops + 1 token-ID return instead of 138 RTTs:
  - 2 GPU stages (`23 / 22` layers): **0.109 ms/token** (<0.2 % of a 55 ms token).
  - 4 stages (`18 / 17 / 5 / 5` layers): **0.277 ms/token**.
  - 2048-token prefill ubatch: **128 MiB per cut** = **114 ms** on 10GbE (**101x less wire traffic than Exact TP**), overlapped with compute by chunking each 2048-token ubatch into 4 x 512-token microbatches.
- **State & memory pooling:** Each stage holds **only its own layers' weights, KDA recurrent states, DSA KV caches, and indexer caches**. Zero weight duplication:
  - `2x evo-class` = **328 GiB GPU-accessible RAM** (2 x 164 GiB) -> holds Flash Q2 (102 GiB) **or Flash Q4 (182 GiB)** 100 % resident with **zero NVMe reads** and 146–226 GiB free for KV.
  - `7x evo-class` = **1,148 GiB GPU-accessible RAM** -> holds a **2.8T MoE (~1,050 GiB)** 100 % resident with 98 GiB KV headroom and zero NVMe reads (6x = 984 GiB default GTT / 1,080 GiB OS RAM is too tight for weights + KV).

### Honest throughput, causality bound, and heterogeneous-box trap
In autoregressive decode, a pipeline cycle `T` must satisfy **both** the stage capacity bound (`T >= sum of microbatch stage times`) **and** the autoregressive causality bound (`T >= longest microbatch round-trip latency across all S stages`, because a stream cannot submit token `t+1` to Stage 0 until Stage `S-1` samples token `t`):
- **1 stream:** Strictly serial across all `S` stages. On 2 homogeneous evo-class stages (`2a`, exact), 1-stream stays flat at **18.1 tok/s** (and **18.3 tok/s** on heterogeneous `Spark + evo-1`, `2b`, non-exact). Adding a 3rd GPU stage keeps 1-stream speed flat (`+0.0` / `-0.1`).
- **4 distinct streams (`2x2` microbatches on 2 GPU stages):** Each stage holds half the layers (`23 / 22`) and runs a 2-stream batch in ~37 ms (amortizing dense spine reads across 2 streams). Both stages stay 100 % busy with zero causality bubble -> **53.3 tok/s aggregate (13.3/stream)** on homogeneous `2x evo-class` (`2a`), or **54.6 tok/s (13.7/stream)** on heterogeneous `Spark + evo-1` (`2b`, +85.0 % over Spark alone and +11.6 % over Shape 3).
- **Adding +1 evo-class box (2 -> 3 GPU stages):** At exactly 4 streams, 3 stages cannot partition 4 streams into 3 equal microbatches without hitting the causality bubble, so 4-stream aggregate moves only `+1.2` (`2a`) / `+0.3` (`2b`). At **6 streams (`3x2`)**, all 3 stages fill evenly: like-for-like 6-stream throughput rises from **65.0 -> 81.6 tok/s (+25.6 %)** on homogeneous `2x -> 3x evo-class` (and **66.6 -> 81.6 tok/s, +22.5 %** on `Spark + evo-1 -> +1 evo`), while **16k prefill jumps from 412 -> 611 tok/s** (`2a`) / **434 -> 618 tok/s** (`2b`, 6.0x live Spark).
- **The heterogeneous NUC trap (`2c` in Table 1):** Mixing `nuc1` + `nuc2` into the GPU pipeline (time-balanced `18/17/5/5` layers) **hurts every single metric**: 1-stream drops to **12.2 tok/s** (NUCs read at ~1/3 GPU speed), 4-stream drops from 54.6 to **46.3 tok/s** (4 stages force `4x1` microbatches, losing 2-stream dense amortization), and 16k prefill collapses to **189 tok/s** (CPU GEMM wall). Adding a 3rd NUC drops 4-stream another `-4.5 tok/s`. **Rule: never mix CPU NUCs into a GPU pipeline; pair NUCs only with each other** (`nuc1 + nuc2` = 124 GiB homogeneous 2-stage CPU replica, `23/22` layers: **5.6 tok/s** 1s, **11.0 tok/s** 2s, **42 tok/s** prefill).

### Exactness, work required, and where Shape 2 cannot scale
- **Crucial exactness distinction:**
  - **Homogeneous stages (`N x evo-class`, `N x Spark`, or `nuc1 + nuc2`):** **Bit-exact by construction with ZERO new exact kernels.** Every stage runs the identical compiled binary on identical silicon; only the exact `inpL` f32 tensor crosses the boundary. **Important caveat for today's 4 owned boxes:** because only 1 Spark and 1 `evo-1` are owned today, homogeneous GPU pipelining requires acquiring a **2nd evo-class (or 2nd Spark) box**; today's only homogeneous pipeline on owned boxes is `nuc1 + nuc2`.
  - **Heterogeneous stages (`Spark CUDA + evo-1 HIP/Vulkan`, row `2b`):** **NOT bit-exact today.** Because each stage runs whole layers, heterogeneous pipelining requires *every* layer op to match the single-box arithmetic spec (all the kernels missing in Shape 1, *plus* exact norms, mHC, indexer, and MMQ prefill).
- **Work required (homogeneous pipeline):** Layer-range model loader (load only layers `[L0, L1)` + own KV/KDA state + own disk prompt-cache slice), async stage-to-stage TCP framing for `inpL` (64 KiB/token) and token ID return, microbatch pipeline scheduler in `llama-server` (decode `M x B_mb` + chunked prefill), and coordinated slot/checkpoint lifecycle across stages. Effort: **weeks** (vs months for cross-ISA exact kernels + TP). Note: upstream `ggml-rpc` is **not** sufficient as-is because it synchronizes per-op/per-ubatch without microbatch overlap, lacks the fork's expert-store/elastic-KV/prompt-cache integration, and does not enforce homogeneous batch invariance.
- **Exactness proof:** Run a 1-box reference (or 2-stage loopback on one box) against the multi-box pipeline on the standard gold fixtures (`ce2fc95752`, `145c14aa8b`, `6cd344fde7`) plus 4-stream distinct `msab` prompts; require 0 differing tokens/bytes (md5 identical for both 1 stream and 4 microbatched streams — which requires batch-invariance on the target GPU backend, checked in Experiment 1).
- **Where it cannot scale:** **Cannot speed up a single stream** beyond single-box bandwidth (on a 44 GB/token 2.8T MoE, 7 evo-class boxes decode 1 stream at **3.8 tok/s**, though 7 concurrent streams get **24.3 tok/s aggregate** with zero NVMe). Also couples stage availability: losing 1 box takes down the pipeline (needs a standby or restart/re-slice).

---

## 5. Shape 3 — Whole Replicas + Pairing Behind `glm-router`

### Mechanism and today's 4 boxes
Each box (or small-box pair) runs an independent `llama-server` holding the entire model; `glm-router` routes whole requests using live finish-time placement and prompt-cache affinity:
- **Replica 1 (`Spark`):** bank 78000, no remote (15.6 tok/s 1s; 21.4 tok/s 2s; 29.5 tok/s 4s, measured `msab3`).
- **Replica 2 (`evo-1`):** stop idle `f53q-warm` (+43 GiB freed -> ~68 GiB free for KV, 4 slots on Vulkan): 18.1 tok/s 1s (measured), estimated 27.3 tok/s 2s / 37.5 tok/s 4s (to be verified in Experiment 1).
- **Replica 3 (`nuc1 + nuc2` paired):** 124 GiB combined RAM -> one 2-stage homogeneous CPU replica (5.6 tok/s 1s, 11.0 tok/s 2s, 42 tok/s prefill), used only as overflow past 5+ concurrent streams.

### Performance and marginal gain
- **1 stream:** 18.1 tok/s (routed to `evo-1`) or 15.6 tok/s (`Spark`).
- **4 distinct streams:** Router places 3 on `evo-1` + 1 on `Spark` = **49.0 tok/s agg** (11.1–15.6/stream), or balanced 2 + 2 = **48.8 tok/s agg** (10.7–13.7/stream) — **+65.8 % over Spark alone**, zero engine rewrite. At 6 streams, `Spark + evo-1` alone reaches **59.4 tok/s** and adding `nuc1 + nuc2` lifts that to **60.4 tok/s** (`+1.0 tok/s` marginal gain at 6 streams; the NUC pair contributes its full `+11.0 tok/s` only when GPUs are saturated at 8+ streams).
- **Prompt reading:** 217 tok/s for 1 prompt on `evo-1`; **494 tok/s aggregate** across 3 concurrent prompts (each replica prefills independently).
- **Marginal gain:**
  - **+1 evo-class box:** **+0.0 tok/s** (1 stream), **+12.1 tok/s** at 4 streams (**61.1 tok/s** agg, 13.7–18.1/stream), **+15.9 tok/s** at 6 streams (**76.3 tok/s** agg), +217 tok/s concurrent prefill. Linear throughput scaling, zero link overhead, full fault isolation.
  - **+1 NUC-class box:** **+0 tok/s alone** (62 GiB < 102 GiB model). Must be added in pairs (first pair adds `+1.0` at 6 streams over 2 GPUs; a 2nd pair adds `+0.0` at 6 streams and `+11.0` only at 8+ streams).

### Exactness, work required, and where Shape 3 cannot scale
- **Exactness:** Every replica is deterministic on its own hardware; **same-class replicas** (e.g., `N x evo-1` running identical Vulkan/HIP builds) are **byte-identical to each other**. Today, `Spark` (CUDA Q2) and `evo-1` (Vulkan Q2) do **not** match each other's md5 (`router.yaml` notes this). If cross-replica byte-identity between Spark and `evo-1` is required, it hits the same cross-ISA kernel gap as Shapes 1 and 2; sticking to one hardware class per model pool avoids it.
- **Work required:** Zero engine code for `Spark` + `evo-1` (already live: stop `f53q-warm`, bump `glm53-evo1` to `--parallel 4`, finish-time placement in `llm-router`). Pairing `nuc1 + nuc2` needs Shape 2's minimal 2-stage pipeline.
- **Where it cannot scale (hard walls):**
  1. **Cannot run any model larger than one box's RAM:** Flash `UD-Q4_K_XL` (182 GiB) exceeds `evo-1`'s 164 GiB GPU-accessible RAM (and even its 180 GiB OS+UMA RAM) and `Spark`'s 108 GiB; a 2.8T MoE (~1,050 GiB) is **impossible**.
  2. **Cannot speed up a single stream** beyond one box's DRAM bandwidth.

---

## 6. Recommendation

**Adopt a two-phase scale-out path: Shape 3 today for Flash Q2 on the existing boxes, and Shape 2 (Homogeneous Layer Pipeline) as the scale-out engine architecture once a 2nd evo-class box joins for heavier models. Keep Shape 1 (Exact TP) parked until a sub-10 us / >=100 GbE RDMA interconnect exists.**

1. **Immediate baseline (Shape 3, zero engine build):** Free `f53q-warm` on `evo-1`, give `glm53-evo1` 4 slots, and route by finish time in `glm-router`. That immediately lifts 4-stream Flash Q2 from 29.5 to **49.0 tok/s** on today's boxes (and every added evo-class box scales Flash Q2 linearly at zero link tax).
2. **Engine scale-out architecture (Shape 2, homogeneous GPU pipeline):** Pipeline parallelism is the **only** shape that runs on 10GbE (101x less wire traffic than TP), scales RAM capacity linearly for Flash Q4 (2x evo-class -> **11.9 1s / 33.6 @4s**, 0 NVMe) and a 2.8T MoE (7x evo-class -> **3.8 1s / 24.3 @7s**, 0 NVMe), doubles Flash Q2 prefill (**412 -> 611 tok/s**), and delivers **bit-exact output with zero cross-ISA kernel rewrites** when stages share one hardware class (`N x evo-class`, requiring a 2nd evo-class box; or `nuc1 + nuc2` as a standalone CPU pair).
3. **Why not Shape 1 (Exact TP) now:** On 10GbE, `evo-1`'s real link (12.9 ms/tok) and HIP speed (157 -> 128 GB/s) shrink the single-stream lift to ~20–21 tok/s, lose to Shape 2 and Shape 3 on 4 streams (41.0 vs 53.3 / 49.0 tok/s), collapse prefill to 120 tok/s (12.7 GiB wire), and require months of AMD exact kernel + KDA rollback work. Revisit Shape 1 only if a future box purchase brings **100GbE RoCE / RDMA** and single-stream latency on 44 GB/token models becomes the gating priority (where 7 evo-class boxes reach **16.7 tok/s** single stream).

---

## 7. Cheapest Deciding Measurement per Candidate

No engine code should be written until these three cheap checks run. Each has a clear kill/confirm criterion and carries an md5 gate.

| Candidate | Experiment | Cost & Production Window | Confirms / Kills |
|---|---|---|---|
| **Shape 3 (and shared baseline) — FIRST TO RUN** | **`evo-1` 4-stream distinct `msab` + raw GPU bandwidth + Vulkan batch-invariance check.** Stop idle `f53q-warm` and take a `glm-router` maintenance lease on `glm53-evo1` (Spark and other backends stay up). Run: (a) raw HIP streaming & `mmvq` bandwidth microbench on `evo-1`; (b) `glm53-evo1` Vulkan at `--parallel 4` on the `msab` distinct suite (D1/D2/D3/D4, L2/L4, 16k pp) checking md5 of 1 stream vs 4 streams; (c) 1-stream HIP vs Spark GB10 gold md5 check. | **~30 min on `evo-1` only** under a `glm-router` maintenance lease; **0 downtime** on Spark. | Confirms real `evo-1` 4-stream ceiling (~37.5 tok/s -> ~49 tok/s combined with Spark), pins `evo-1`'s true raw DRAM bandwidth (168 vs 220+ GB/s), and tests whether Vulkan on `evo-1` is batch-invariant across 1 vs 4 streams (prerequisite for Shape 2/3 exactness on Vulkan vs needing HIP). |
| **Shape 2 (Layer Pipeline)** | **64 KiB / 128 MiB stage-boundary TCP loopback + idle `nuc1 + nuc2` 2-stage proof.** (a) Run a 60 s TCP transfer check (`Spark <-> evo-1` and `nuc1 <-> nuc2`) of 64 KiB per hop and 128 MiB streaming to verify the 0.109 ms/tok and 114 ms/ubatch link budget; (b) write a minimal standalone activation-forwarding shim (1–2 h; upstream `ggml-rpc` is excluded) and run a 2-stage layer split on idle `nuc1 + nuc2` comparing output md5 byte-for-byte against 1-box CPU execution. | **1–2 h shim + ~25 min on idle NUCs** (+ 1 min idle-safe TCP test); **0 production downtime**. | Confirms 10GbE pipeline hop budget (<0.2 ms/tok) and proves zero-diff md5 across a live stage boundary with mHC (`hc=4`) and KDA/DSA state split before touching the GPU engine. |
| **Shape 1 (Exact TP)** | **`Spark <-> evo-1` 16–64 KiB TCP RTT (`rrlat -p`) + 1-layer HIP `nwarps=4` exactness & speed probe.** Measure real 16 KiB and 64 KiB spinning TCP RTT (not 64 B ping) between Spark and `evo-1`; on `evo-1`, force `nwarps=4` in HIP `Q5_K`/`Q6_K` `mmvq-bench`, measure GB/s, and diff against the Spark GB10 dumps (`tools/exacttp/`). | **~15 min** (can piggyback on Experiment 1's `evo-1` lease; **0 Spark downtime**). | Kills Shape 1 on 10GbE immediately if 16–64 KiB TCP RTT >= 80 us (confirming >=11–13 ms link tax across 138 syncs) or if forced `nwarps=4` on RDNA 3.5 drops below ~170 GB/s or still diverges on `MUFU.RCP`/FMA. |
