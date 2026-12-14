# Weight compiler: a two-pass weight preprocessing design

Status: agreed design, written section by section with the owner (2026-12-11 to 2026-12-13), amended 2026-12-13 after
the Pass A 2x2 quality ablation on `node-B` to drop Hadamard rotation. The 10-model `node-B` baseline and 2x2 ablation
that back this design are recorded at the end.

## Why

GLM-5.3-Flash is the model the owner wants. On the Spark cluster it decodes at 17.49 tok/s at 2-bit weights
and slower at 4-bit, and the ledger shows the 2-bit run already uses about 73 % of the device memory ceiling with
about 1.1 ms of GPU idle per token (`docs/experiments.md`, lessons doc in `fpga-weight-engine`). Decode is bytes per
token over bus speed. Every past lever that kept the bytes fixed (device bank, predictor, row caps, launch diet) is
exhausted or rejected with evidence. The remaining lever is fewer bytes at the same quality, and a layout that lets
each box read those bytes at its own ceiling.

Two facts from rate-distortion theory and hardware measurement set the target. Block-scaled weights are near-Gaussian
(a bell with fat tails). For a Gaussian source the minimum error at R bits per weight is sigma^2 * 2^(-2R). Scalar uniform
quantization (what Q4_K is) sits about 0.6 bits above that floor at 4 bits. Trellis-coded quantization (QTIP, ik_llama.cpp's
`IQ*_KT`) closes most of the gap via a procedural integer-only LCG spec (`0xCBAC1FED`) over 16-bit seeds, which CPU
and GPU runtimes expand once at startup into a 768 KiB L2-resident codebook (`512 KiB` `iq3_mag` + `256 KiB` `iq4_s8`,
zero extra weight RAM) so hot inference never executes runtime LCG multiplies. Meanwhile, full-row Walsh-Hadamard rotation was tested directly in a 2x2 ablation on `node-B` and dropped:
`IQ3_KT` and `IQ4_KT` already bound weight outliers per 32-weight sub-block with local integer scales (`ls`) inside each
256-weight superblock, whereas a 2048-wide Walsh-Hadamard flattens `ffn_down_exps`'s post-SwiGLU `28.3x` channel
importance concentration down to `1.5x`, blunting `imatrix` bit allocation and raising KLD at both 3.29 and 3.58 bpw.

## Section 1: the split (agreed)

Two passes with different jobs.

**Pass A, "compile"** (offline, hours, once per model and bit budget). The lossy part: importance weighting and
quantization with per-tensor-class bit budgets. It decides the *values*. It is hardware-independent on purpose: a
weight's decoded value must be the same bits on every box, or the Spark and the NUC tier disagree. Output: one canonical
compact store (a bitstream per expert plus metadata) and a reference hash per expert row.

**Pass B, "link"** (load time, seconds to a minute, per box, cached). Lossless re-layout for the target: tier
placement from the routing trace (device bank, host bank, remote CPU tier, NVMe), record stride and alignment per
medium, lane interleave matching the kernel this box will run, optional pre-decode of hot experts into a wider format
when the bus has slack and ALU is short, kernel-variant choice. Cached on local NVMe, keyed by (model hash, box
fingerprint, fork version). The second boot skips it.

Why this split: everything that changes numbers lives in A, so exactness is one contract. B must reproduce A's
reference hashes bit for bit; the existing md5 gold checks extend to that. B tunes to measured facts (bus GB/s per
tier, ALU, memory per tier, routing trace) from a startup probe. The probes exist already (bandwidth probes in
`tools/`), and half of B exists as `tools/glm53/flash/mkown_q4.py` and the expert store in the fork.

Compile versus link: A emits portable object code, B relocates it for the target and never changes semantics.

## Section 2: Pass A, the compile (agreed)

**Input.** bf16 weights, calibration text, a bit budget per tensor class (routed experts, shared expert, attention,
embeddings), a target quality (maximum KL divergence against Q8_0 on a held-out text).

**Steps per weight matrix.**

1. **Scale.** `IQ3_KT` (`154`) and `IQ4_KT` (`155`) store one per-row `fp32` scale (`row_d`) followed by `ncols / 256`
   contiguous 256-weight superblocks (`100` B for `IQ3_KT`, `128` B for `IQ4_KT`), each carrying eight 32-weight sub-block
   integer scales (`ls` in `0..15` for `IQ3_KT`, `ls - 64` in `-64..63` for `IQ4_KT`). K-quants store per-256-weight `fp16`
   `d`/`dmin` plus 6-bit sub-block scales.
2. **Quantize.** A pluggable coder behind one interface: `encode(block) -> bits`, `decode(bits) -> ints`. First
   coders: Q4_K-style uniform (today's baseline, zero risk) and procedural-LCG trellis (`IQ3_KT` / `IQ4_KT`, `0xCBAC1FED`
   multiplicative LCG with unrotated calibration `imatrix` weighting). Later: lattice, ternary. Error is importance-weighted
   so the coder spends bits where calibration says they matter (`ffn_down_exps` post-SwiGLU activations show `28.3x` median
   peak-to-mean channel energy concentration on `blk.10`).
3. **Verify.** Decode every block back through the shared C header (`tools/glm53/kt_trellis.h`), compute deterministic 64-bit
   hashes over `row_d` bits, sub-block scales, and decoded `int8` weights (`kt_fnv1a64_row`), and store one hash per
   expert/row. This is the exactness contract that Pass B and every kernel (CUDA, x86, SYCL, fabric) must match.

**Output.** One store file: a header (architecture, coders used, hashes), then one contiguous record per expert,
`gate | up | down`, byte-aligned, no padding (byte strides measured `+10.3 %`, the 512 KiB stride measured `-1.7 %`).
Plus a routing-trace slot, empty until measured. For GLM-5.3-Flash (`4096 -> 2048 -> 4096`), `IQ*_KT` record sizes are
`9,863,168` B (`154/154`, `UD-IQ3_KT-imat`), `10,780,672` B (`154/155`, `UD-IQ3_4_KT-imat`), and `12,615,680` B
(`155/155`, `UD-IQ4_KT-imat`).

**Why not Hadamard rotation (measured, 2026-12-13).** Before abandoning rotation, pre-flight math checks on a 4-layer
`glm5-next` slice verified the rotation path itself was exact: `F16` with `4096/2048` random-sign Walsh-Hadamard
rotations matched unrotated `F16` (`Mean KLD 0.000050 +- 0.000006`, `Median 0.000029`; negative control with inverse
disabled gave `0.125846`), and rotated on-the-fly `imatrix` weights matched direct `imatrix` on pre-rotated weights with
`cos = 1.00000000` (`rel_err = 8.96e-05` on `ffn_down_exps`). Yet in full-model WikiText-2 runs (2x2 table below),
full-row Hadamard *hurt* KLD at both bit budgets (`0.1751 -> 0.1917` at 3.29 bpw and `0.1499 -> 0.1531` at 3.58 bpw).
Measuring the calibration `imatrix` on `blk.10` explained why: `2048`-wide Walsh-Hadamard smeared `ffn_down_exps`'s
post-SwiGLU `28.3x` median channel peak-to-mean ratio down to `1.5x` (`3.0x -> 2.8x` on `ffn_up_exps`), removing the
importance gradient `imatrix` relies on while `IQ*_KT`'s 32-weight local scale already bounds weight outliers. Dropping
Hadamard wins on both quality and runtime simplicity (zero 12-stage or 11-stage FWHT butterfly kernels needed).

**Budget per tensor class, not per model.** Attention and the shared expert are read every token on every box; give
them 6 to 8 bits (`Q8_0`/`F32` spine = `9.16 GiB`), the cost is small. Routed experts are about 95 % of the bytes;
splitting `4-bit IQ4_KT` on `ffn_down_exps` and `3-bit IQ3_KT` on `gate/up` (`UD-IQ3_4_KT-imat`, `130.6 GiB` loaded,
`3.58` bpw) is where the quality-per-byte frontier sits. The compile tool prints a bytes-per-token estimate so the decode
cost is visible before quantizing.

**Reuse.** Trellis encode and decode from ik_llama.cpp (MIT), without rotation. The node-B 2x2 ablation below confirms
split `4-bit IQ4_KT` on `ffn_down_exps` + `3-bit IQ3_KT` on `gate/up` with `Q8_0`/`F32` spine beats whole-model 4-bit
`IQ4_KT` on Median KLD and Top-1 while saving `17.5 GiB`.

**Languages (C header + Rust CLI; the fork does not sync back upstream, so upstream style is not a constraint).**
The canonical spec is one dependency-free C99 / C++17 / CUDA header (`tools/glm53/kt_trellis.h`: shifts, adds, `0xCBAC1FED`
32-bit LCG generator) that also expands the 65,536-seed 768 KiB L2 codebook once at startup for CUDA kernels, x86 `f53q`, SYCL, Arm, and
host verification tools. One source for every target is how exactness is kept by construction. The compile and link
tools (file I/O, hashing, trace parsing, layout) can call that header directly over C ABI / FFI.

**Why not deduplicate.** Measured on 2 GB of Flash UD-Q4_K_XL expert bytes (2026-12-11): 0.0 % duplicate blocks at
16, 32, 144 (one Q4_K block) and 4096 byte granularity. Quantized weights are already near their entropy; a
dictionary of exact repeats finds nothing. The structured form of the idea is vector quantization: a shared
dictionary of short weight vectors with an index per vector. That dictionary costs a random gather per weight group,
which fights streaming. Trellis coding is vector quantization with a procedural dictionary (the LCG), so it keeps the
"indirection" without the gather. That is why it is the first non-baseline coder.

## Section 3: Pass B, the link (agreed)

**Input.** Pass A's portable store (`.k3obj`: header, contiguous `gate | up | down` expert bitstreams, per-expert row
hashes, optional routing-trace slot) plus the node's tier config (device bank budget, host hugepage RAM budget, remote
CPU worker endpoints and RAM budgets, local NVMe cache directory).

1. **Startup hardware probe (`< 5 s`, cached per hardware + kernel fingerprint).** Measures actual box rates rather
   than spec sheets:
   - sequential and gather read GB/s per local memory tier (device bank, host RAM),
   - local NVMe random-record read GB/s (`io_uring` vs `pread` queue depth),
   - single-core and all-core integer decode GB/s for each coder in the store,
   - remote CPU worker RTT and sustained `us/pair`.

   Re-runs only when kernel, driver, memory topology, or worker roster changes.
2. **Tier placement from the routing trace.** Ranks `(layer, expert)` records by measured activation frequency
   from the routing-trace slot (falling back to uniform per-layer round-robin on a cold trace until recorded).
   Packs greedily down the latency hierarchy: hottest records in the device bank (after KV and workspace reserve),
   next in the local 2 MiB-hugepage host bank, next partitioned into disjoint warm RAM sets across remote CPU
   workers proportional to each worker's measured `1 / us_per_pair`, and the cold tail on local NVMe. Emits a
   static resident index table (`(layer, expert) -> (tier, byte_offset, record_len, layout_tag)`) so token-time
   dispatch needs no hash lookup.
3. **Per-medium lossless record layout.** Keeps RAM and device-bank records **byte-aligned with no page
   padding** (byte strides measured `+10.3 %` on the Spark cluster versus `-1.7 %` for 512 KiB record-padded
   strides). Aligns to 4 KiB blocks *only* for NVMe-resident cold records when the probe selects direct I/O.
   Within each record, permutes bitplanes and fp16 scale headers into the exact lane order of the box's kernel
   (`warp-32` for CUDA, `ymm` 256-bit AVX2/AVX-VNNI for NUC `f53q`, `zmm` 512-bit for server AVX-512,
   128-bit NEON for Arm) so runtime kernels stream coalesced loads with zero bit-shuffle instructions.
4. **Pre-decode / widen rule.** Widens hot records in a tier at link time (for example, 3-bit trellis -> lossless
   4-bit or 8-bit integer tiles plus original fp16 scales) **only when both** conditions from the probe hold:
   `coder_decode_GB_s < 0.85 * tier_bus_GB_s` (the tier is ALU-bound on decode rather than bus-bound) **and** the
   extra bytes per expert still yield `>= 3 %` projected net token/s gain after accounting for fewer resident hot
   experts. Widening calls the shared C `decode(bits) -> ints` reference before lossless repacking, keeping
   dot-product inputs bit-identical.
5. **Link cache & invalidation.** Writes `<cache_dir>/<link_key>.k3lnk.tmp`, calls `fsync`, and atomically renames
   to `<link_key>.k3lnk`, keyed by
   `blake3(pass_a_manifest_hash, bucketed_hw_probe, tier_budgets_and_workers, kernel_layout_abi_version)`. Probe
   rates are bucketed into 5 % bands so minor run-to-run jitter never causes spurious relinks. Warm boots map and
   pin `.k3lnk` directly in `< 1 s`.
6. **Exactness check (link time & load time).** At link time, every re-laid-out or widened expert record is decoded
   back through the shared C reference header and verified against Pass A's per-expert row hash before `.k3lnk`
   is committed; any mismatch aborts. On cached boots, load checks header magic, `link_key`, file size, and a
   deterministic 64-expert spot check (`< 1 ms`), with `--verify-store` available for a full sweep.

**Packaging (agreed).** Pass B runs as a standalone `weight-link` CLI (invoked manually or in `ExecStartPre` /
Kubernetes `initContainer`). `llama-server` never embeds or runs Rust link tooling at startup: it maps a verified
`.k3lnk` file in `< 1 s` and fails fast with the exact `weight-link` command to run if the cache file is missing or
its `link_key` is stale.

## Section 4: portability (agreed)

1. **Two-stage exactness contract (free integer dot, fixed float tree).** Following `f53s` and `f53q`, each expert
   row splits into two parts:
   - **Integer decode and `int8` dot (`sumi` and `I`):** Unpacking quantized weights via the shared C header
     (`tools/glm53/kt_trellis.h`: startup-expanded 768 KiB L2 codebook replacing runtime `0xCBAC1FED` LCG multiplies) and dotting each
     32-weight sub-block against `q8_1` `int8` activations (`sumi`), then multiplying by the sub-block integer scale
     (`I = sumi * ls` for `IQ3_KT` with `ls in 0..15`, `I = sumi * (ls - 64)` for `IQ4_KT` with `ls - 64 in -64..63`,
     `|I| < 2^26`), is exact associative integer arithmetic. Every target computes `sumi` and `I` using its fastest
     native instructions (`__dp4a` on CUDA, 256-bit AVX2 / AVX-VNNI `vpdpbusd` on NUC `f53q`, `zmm` VNNI on AVX-512
     servers, `vdotq_s32` on Arm NEON, `dp4a` on SYCL, DSP trees on FPGA).
   - **Float scale, clamped SwiGLU, and reduction:** Floating-point ops reproduce the canonical CUDA sequence statement
     for statement: FTZ on every `fadd`/`fmul`/`fma`, canonical NaN `0x7fffffff`, `-ffp-contract=off` on host compilers,
     verified `F53_MUFU` (`rcp`/`ex2`) tables for `swiglu_clamp(limit 10)` and `quantize_q8_1`, and the reduction tree
     selected by the wire protocol's launch-order magic. For `IQ3_KT`/`IQ4_KT`, there are `8` virtual threads per
     256-weight superblock (`j = 0..7`, one 32-weight sub-block each), effective row scale `rw = mul(row_d, 1.01f)` for
     `IQ3_KT` or `ftz(row_d)` for `IQ4_KT`, decode step `p_t = fma(mul(rw, half(y.d)), float(I), p_t)`, `4`-warp sum
     `((w0 + w1) + w2) + w3` (`0x4E440000`, `bpi = 16`) or 1-warp MoE (`0x4E450000`/`0x4E460000`, `bpi = 4`), and 5-step
     warp butterfly `16, 8, 4, 2, 1`. MMQ prefill (`0x4E470000`) sums `sum = fma(mul(rw, yy.d), float(I), sum)` for
     `j = 0..7` across each stream-k piece `[k0, k1)`.
2. **Per-target status and adaptation.**
   - **CUDA (`GB10` on Spark, `node-B`):** Uses `tools/glm53/kt_trellis.h` in `__device__` kernels (`kt_cuda_harness.cu`)
     preserving both 4-warp, 1-warp MoE, and MMQ reduction orders bit-exactly against `f53q`.
   - **x86 NUC CPU tier (`nuc1`, `nuc2`, `f53q`):** Targets hybrid P+E cores (`-march=x86-64-v3 -mavxvnni -mgfni`, 256-bit
     `ymm`; plus pure-AVX2 fallback when AVX-VNNI is absent; no AVX-512 on the NUCs). Replaces runtime LCG multiplies with L2
     lookups from the 768 KiB static codebook (`_mm256_set_epi64x` + SWAR sign for `IQ3_KT`; `_mm256_i32gather_epi32` at `T=1`
     vs scalar 8-load `_mm256_set_epi32` at `T>1` for `IQ4_KT`), reuses `f53q`'s `mlock`ed record pool, zero-allocation worker
     loop, MXCSR (measured on a 12-thread x86 AVX-VNNI host, synthetic 8-record pool: `927 us/pair` / `10.65 GB/s` on `154/154/154`,
     `1,004 us/pair` / `10.74 GB/s` on `154/154/155`, `1,136 us/pair` / `11.10 GB/s` on `155/155/155`, `T=64` `1,830 tok/s/rec`, `0` clean redos, `2,902` `checkmt` rows with `0` differing bytes),
     unchecked fast path, MMQ prefill, and multi-token decode-once batching across up to 16 tokens while matching CUDA
     bit for bit.
   - **Arm CPU (`GB10` and Arm host cores):** `ik_llama.cpp` has no NEON trellis decoder today; adding a 128-bit NEON
     `vdotq_s32` specialization over `kt_trellis.h` removes scalar fallback and enables local CPU-assisted expert rows on
     Arm hosts.
   - **SYCL (NUC iGPU) and fabric (`fpga-weight-engine`):** Neither has an existing trellis decoder, but the procedural LCG
     unpack uses only shifts and multiplies with zero memory gathers or lookup tables, mapping directly onto SYCL
     sub-groups (`dp4a`) and streaming FPGA DSP pipelines.
   - **No runtime Hadamard transform across tiers.** Dropped after the 2026-12-13 ablation: inputs `x` and `h_e` stay
     unrotated, eliminating all 12-stage CUDA and 11-stage cross-tier FWHT kernels.

## Measured baseline and Pass A 2x2 ablation on node-B (2026-12-13)

WikiText-2 (`wiki.test.raw`, 100 chunks x 512 tokens, KL divergence against `Q8_0` `q8_base.kld`) measured on `node-B`
(managed memory speeds like-for-like; `IQ2_KT` was dropped because 2-bit without imatrix collapses):

| Quant | Loaded Size | Eff. bpw | PPL (100x512) | Mean KLD | Median KLD | Top-1 | Managed `tg128 / tg512` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` (base) | 310.2 GiB | ~8.50 | 3.2345 +- 0.0413 | 0.0000 | 0.0000 | 100.0 % | - |
| `UD-Q4_K_XL` | 181.9 GiB | 4.98 | 3.2943 (+0.0599) | 0.0554 +- 0.0009 | 0.0132 | 92.4 % | 20.8 / 21.8 (30.2 CPU exps) |
| `IQ4_KT` (no imat, whole) | 148.1 GiB | 4.05 | 3.4674 (+0.2329) | 0.1464 +- 0.0020 | 0.0396 | 87.1 % | 27.9 / 31.5 |
| `UD-IQ3_4_KT-imat` (split `4b/3b`, `Q8_0` spine) | 130.6 GiB | 3.58 | 3.5228 (+0.2883) | 0.1499 +- 0.0022 | 0.0360 | 87.2 % | 38.1 / 41.0 |
| `UD-IQ3_4_KT-had-imat` (split + `4096/2048` Had) | 130.6 GiB | 3.58 | 3.5728 (+0.3384) | 0.1531 +- 0.0023 | 0.0373 | 87.1 % | 37.5 / 38.6 |
| `UD-IQ3_KT-imat` (`Q8_0` spine) | 120.3 GiB | 3.29 | 3.6099 (+0.3755) | 0.1751 +- 0.0025 | 0.0428 | 86.1 % | 47.5 / 47.8 |
| `UD-IQ3_KT-had-imat` (`Q8_0` spine + Had) | 120.3 GiB | 3.29 | 3.6460 (+0.4115) | 0.1917 +- 0.0028 | 0.0468 | 85.6 % | 43.6 / 45.5 |
| `IQ3_KT-imat` (whole) | 117.0 GiB | 3.20 | 3.7757 (+0.5413) | 0.2334 +- 0.0031 | 0.0676 | 83.9 % | 47.1 / 50.3 |
| `IQ3_KT` (no imat, whole) | 121.1 GiB | 3.31 | 3.9117 (+0.6773) | 0.2751 +- 0.0035 | 0.0846 | 82.1 % | 42.9 / 42.2 |
| `UD-Q2_K_XL` (Spark prod) | 98.8 GiB | 2.71 | 4.5748 (+1.3403) | 0.4299 +- 0.0051 | 0.1290 | 77.6 % | 64.1 / 64.9 |

**Pass A 2x2 ablation summary** (`Q8_0`/`F32` `9.16 GiB` spine, `wiki.train.raw` 100x512 imatrix):

| Routed Expert Budget | Transform | Loaded Size | Mean KLD | Median KLD | Top-1 |
|---|---|---:|---:|---:|---:|
| Uniform `3b` (`IQ3_KT` all) | Unrotated | 120.3 GiB | **0.1751** | **0.0428** | **86.1 %** |
| Uniform `3b` (`IQ3_KT` all) | Full-row `4096/2048` Hadamard | 120.3 GiB | 0.1917 | 0.0468 | 85.6 % |
| Split `4b` `down` / `3b` `gate+up` (`UD-IQ3_4_KT`) | Unrotated | 130.6 GiB | **0.1499** | **0.0360** | **87.2 %** |
| Split `4b` `down` / `3b` `gate+up` (`UD-IQ3_4_KT`) | Full-row `4096/2048` Hadamard | 130.6 GiB | 0.1531 | 0.0373 | 87.1 % |

Findings driving Pass A and Pass B:

1. **Protecting the `9.16 GiB` non-expert spine matters.** Keeping `hc_*`, `ssm_*`, `attn_q`, dense `blk.0..2`, and
   shared experts at `Q8_0`/`F32` (matching `UD-Q4_K_XL` at `+3.3 GiB` over whole-model `IQ3_KT-imat`) cuts
   `IQ3_KT-imat` Mean KLD by 25 % (`0.2334 -> 0.1751`) and Median KLD by 37 % (`0.0676 -> 0.0428`, matching 4-bit
   `IQ4_KT`'s `0.0396`) with zero `tg128` speed loss (`47.5` tok/s).
2. **Viable Spark + 1 NUC and Spark + 2 NUC resident targets.** Against Spark's `UD-Q2_K_XL` (`98.8 GiB`, Mean KLD
   `0.4299`, PPL `+1.3403`), `UD-IQ3_KT-imat` (`120.3 GiB`) eliminates 59 % of Mean KLD while fitting 100 % resident
   across Spark plus one NUC (`111.1 GiB` routed experts in `78 + 42 GiB`). Stepping up to split `UD-IQ3_4_KT-imat`
   (`130.6 GiB`, `121.4 GiB` routed experts) cuts Mean KLD another 14 % (`0.1751 -> 0.1499`), eliminates 65 % of
   `UD-Q2_K_XL`'s Mean KLD and 79 % of its PPL loss (`+1.3403 -> +0.2883`), beats `148.1 GiB` whole `IQ4_KT` on Median
   KLD (`0.0360` vs `0.0396`) and Top-1 (`87.2 %` vs `87.1 %`) while saving `17.5 GiB`, and fits 100 % resident across
   Spark + 2 NUCs (or `>= 128 GiB` host bank) at `3.58` bpw.
3. **Separate bit budgets without Hadamard.** Unrotated `imatrix` weighting plus splitting `ffn_down_exps` (`IQ4_KT`)
   from `gate/up` (`IQ3_KT`) outperforms full-row Hadamard at every tested bit budget and removes all runtime Hadamard
   kernels across tiers.
