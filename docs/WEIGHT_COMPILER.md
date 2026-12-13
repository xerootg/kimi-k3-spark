# Weight compiler: a two-pass weight preprocessing design

Status: agreed design, written section by section with the owner (2026-12-11 to 2026-12-13). The node-B trellis
baseline that this design builds on is recorded at the end.

## Why

GLM-5.3-Flash is the model the owner wants. On the Spark cluster it decodes at 17.49 tok/s at 2-bit weights
and slower at 4-bit, and the ledger shows the 2-bit run already uses about 73 % of the device memory ceiling with
about 1.1 ms of GPU idle per token (`docs/experiments.md`, lessons doc in `fpga-weight-engine`). Decode is bytes per
token over bus speed. Every past lever that kept the bytes fixed (device bank, predictor, row caps, launch diet) is
exhausted or rejected with evidence. The remaining lever is fewer bytes at the same quality, and a layout that lets
each box read those bytes at its own ceiling.

Two facts from rate-distortion theory set the target. Block-scaled weights are near-Gaussian (a bell with fat tails).
For a Gaussian source the minimum error at R bits per weight is sigma^2 * 2^(-2R). Scalar uniform quantization
(what Q4_K is) sits about 0.6 bits above that floor at 4 bits. Trellis-coded quantization (QTIP, ik_llama.cpp's
`IQ*_KT`) closes most of the gap with an integer-only decoder that needs no codebook in memory. Rotating each weight
matrix by a random-sign Hadamard before quantizing removes the fat tails, so the coder works on a clean bell.

## Section 1: the split (agreed)

Two passes with different jobs.

**Pass A, "compile"** (offline, hours, once per model and bit budget). The lossy part: rotation, importance
weighting, quantization. It decides the *values*. It is hardware-independent on purpose: a weight's decoded value must
be the same bits on every box, or the Spark and the NUC tier disagree. Output: one canonical compact store (a
bitstream per expert plus metadata) and a reference hash per expert row.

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

1. **Rotate.** Multiply on the input side by a fixed random-sign Hadamard. The seed is stored in the metadata. This
   flattens outliers into a clean bell. The inverse is applied to activations at runtime: once per layer per token on
   the shared `gate/up` input (where the GLM graph already has this op and the plain-experts fast path must learn
   it), plus per active expert on the 2048-wide SwiGLU activation before `down_exps` (see Section 4). Exact: an
   integer sign pattern, same bits everywhere.
2. **Scale.** Per block of 256 weights, one fp16 scale, as K-quants do. This keeps the "exponent" per block.
3. **Quantize.** A pluggable coder behind one interface: `encode(block) -> bits`, `decode(bits) -> ints`. First
   coders: Q4_K-style uniform (today's baseline, zero risk) and trellis (QTIP / KT bitshift trellis, integer LCG,
   2 to 4 bits). Later: lattice, ternary. Error is importance-weighted so the coder spends bits where calibration says
   they matter (the imatrix mechanism, already standard).
4. **Verify.** Decode every block back, hash the integer rows, store one hash per expert. This is the exactness
   contract that Pass B and every kernel (CUDA, x86, SYCL, fabric) must match.

**Output.** One store file: a header (architecture, coders used, rotation seeds, hashes), then one contiguous record
per expert, `gate | up | down`, byte-aligned, no padding (byte strides measured +10.3 %, the 512 KiB stride measured
-1.7 %). Plus a routing-trace slot, empty until measured.

**Budget per tensor class, not per model.** Attention and the shared expert are read every token on every box; give
them 6 to 8 bits, the cost is small. Routed experts are about 95 % of the bytes; 3-bit trellis there is where the win
lives. The compile tool prints a bytes-per-token estimate so the decode cost is visible before quantizing.

**Reuse.** Trellis encode and decode from ik_llama.cpp (MIT), rotation from QuaRot. The node-B baseline below
confirms 3-bit trellis with a `Q8_0`/`F32` spine and motivates separate bit budgets for `ffn_down_exps` versus
`gate/up`.

**Languages (C header + Rust CLI; the fork does not sync back upstream, so upstream style is not a constraint).**
The decoder is one header of C (shift, add, multiply, 16-entry lookup) compiled unchanged into the CUDA kernels, the
x86 tier, SYCL and the host tools. One source for every target is how exactness is kept by construction. The compile
and link tools (file I/O, hashing, trace parsing, layout) are Rust, calling that header over FFI. Nothing of this
needs to live in llama.cpp's own source tree beyond the kernels that read the store.

**Why not deduplicate.** Measured on 2 GB of Flash UD-Q4_K_XL expert bytes (2026-12-11): 0.0 % duplicate blocks at
16, 32, 144 (one Q4_K block) and 4096 byte granularity. Quantized weights are already near their entropy; a
dictionary of exact repeats finds nothing. The structured form of the idea is vector quantization: a shared
dictionary of short weight vectors with an index per vector. That dictionary costs a random gather per weight group,
which fights streaming. Trellis coding is vector quantization with a procedural dictionary (the LCG), so it keeps the
"indirection" without the gather. That is why it is the first non-baseline coder.

## Section 3: Pass B, the link (agreed)

**Input.** Pass A's portable store (`.k3obj`: header, rotation seeds, contiguous `gate | up | down` expert
bitstreams, per-expert row hashes, optional routing-trace slot) plus the node's tier config (device bank budget,
host hugepage RAM budget, remote CPU worker endpoints and RAM budgets, local NVMe cache directory).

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
   - **Integer decode and `int8` dot (`sumi`):** Unpacking quantized weights via the shared C header
     (`decode(bits) -> int8`: 32-bit shift, LCG multiply-add, 16-entry LUT) and dotting each 32-weight sub-block
     against `q8_1` `int8` activations is exact associative integer arithmetic. Every target computes `sumi` using
     its fastest native instruction (`__dp4a` on CUDA, 256-bit `vpdpbusd` plus `gf2p8affineqb` on NUC
     AVX2/AVX-VNNI/GFNI, `zmm` VNNI on AVX-512 servers, `vdotq_s32` on Arm NEON, `dp4a` on SYCL, DSP trees on FPGA).
   - **Float scale, clamped SwiGLU, and reduction:** Floating-point ops reproduce the primary GPU (`GB10`) sequence
     statement for statement: FTZ on every `fadd`/`fmul`/`fma`, `-ffp-contract=off` on host compilers, verified
     `F53_MUFU` (`rcp`/`ex2`) tables for `swiglu_clamp(limit 10)` and `quantize_q8_1`, and the reduction tree
     selected by the wire protocol's launch-order magic (`0x4E440000` four-warp decode, `0x4E450000`/`0x4E460000`
     one-warp batch-invariant MoE, `0x4E470000` MMQ prefill).
2. **Per-target status and adaptation.**
   - **CUDA (`GB10` on Spark, `node-B`):** Adapts `ik_llama.cpp`'s MIT 32-lane warp trellis unpack to Pass B's
     contiguous byte-aligned `.k3lnk` records, preserving both 4-warp and 1-warp reduction orders.
   - **x86 NUC CPU tier (`nuc1`, `nuc2`, extending `f53q`):** Targets hybrid P+E cores (`-march=x86-64-v3 -mavxvnni -mgfni`,
     256-bit `ymm`; no AVX-512 on the NUCs, optional `zmm` build for server x86). Reuses `f53q`'s `mlock`ed
     record pool, zero-allocation worker loop, and multi-token decode-once batching (unpacking an expert's bitstream
     once across a run of up to 16 tokens while matching single-token output bit for bit).
   - **Arm CPU (`GB10` and Arm host cores):** `ik_llama.cpp` has no NEON trellis decoder today; adding a
     128-bit NEON `vdotq_s32` specialization over the shared C header removes scalar fallback and enables local
     CPU-assisted expert rows on Arm hosts.
   - **SYCL (NUC iGPU) and fabric (`fpga-weight-engine`):** Neither has an existing trellis decoder, but the
     procedural LCG unpack uses only register/SLM/LUT-RAM shifts, multiplies, and a 16-entry table with zero random
     memory gathers, mapping directly onto SYCL sub-groups (`dp4a`) and streaming FPGA DSP pipelines.
3. **Hadamard activation transform across tiers (agreed).** Both `gate/up` and `down_exps` inputs are rotated:
   - For `ffn_gate_exps` and `ffn_up_exps`, every routed expert in a layer shares one 4096-wide input `x` per token:
     the Spark applies the 12-stage inverse Walsh-Hadamard transform once on GPU before sending `x` over the wire,
     so remote tiers do zero transform work on `x` and cannot drift.
   - For `ffn_down_exps`, each active expert produces its own 2048-wide SwiGLU activation `h_e` locally on whichever
     tier owns that expert. Every tier runs the same exact 11-stage FTZ float Walsh-Hadamard butterfly (with the
     stored deterministic sign pattern) on `h_e` before `quantize_q8_1(h_e)` (`< 1 us` per expert pair on NUC AVX2),
     giving `down_exps` full post-SwiGLU outlier suppression at 3 to 4 bit trellis.

## Measured baseline on node-B (2026-12-13)

WikiText-2 (`wiki.test.raw`, 100 chunks x 512 tokens, KL divergence against `Q8_0` `q8_base.kld`) measured on
`node-B`:

| Quant | Loaded Size | Eff. bpw | PPL (100x512) | Mean KLD | Median KLD | Top-1 | Managed `tg128 / tg512` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` (base) | 310.2 GiB | ~8.50 | 3.2345 +- 0.0413 | 0.0000 | 0.0000 | 100.0 % | - |
| `UD-Q4_K_XL` | 181.9 GiB | 4.98 | 3.2943 (+0.0599) | 0.0554 +- 0.0009 | 0.0132 | 92.4 % | 20.8 / 21.8 (30.2 CPU exps) |
| `IQ4_KT` (no imat, whole) | 148.1 GiB | 4.05 | 3.4674 (+0.2329) | 0.1464 +- 0.0020 | 0.0396 | 87.1 % | 27.9 / 31.5 |
| `UD-IQ3_KT-imat` (`Q8_0` spine) | 120.3 GiB | 3.29 | 3.6099 (+0.3755) | 0.1751 +- 0.0025 | 0.0428 | 86.1 % | 47.5 / 47.8 |
| `IQ3_KT-imat` (whole) | 117.0 GiB | 3.20 | 3.7757 (+0.5413) | 0.2334 +- 0.0031 | 0.0676 | 83.9 % | 47.1 / 50.3 |
| `IQ3_KT` (no imat, whole) | 121.1 GiB | 3.31 | 3.9117 (+0.6773) | 0.2751 +- 0.0035 | 0.0846 | 82.1 % | 42.9 / 42.2 |
| `UD-Q2_K_XL` (Spark prod) | 98.8 GiB | 2.71 | 4.5748 (+1.3403) | 0.4299 +- 0.0051 | 0.1290 | 77.6 % | 64.1 / 64.9 |

Findings driving Pass A and Pass B:

1. **Protecting the `9.16 GiB` non-expert spine matters.** Keeping `hc_*`, `ssm_*`, `attn_q`, dense `blk.0..2`, and
   shared experts at `Q8_0`/`F32` (matching `UD-Q4_K_XL` at `+3.3 GiB` over whole-model `IQ3_KT-imat`) cuts
   `IQ3_KT-imat` Mean KLD by 25 % (`0.2334 -> 0.1751`) and Median KLD by 37 % (`0.0676 -> 0.0428`, matching 4-bit
   `IQ4_KT`'s `0.0396`) with zero `tg128` speed loss (`47.5` tok/s).
2. **Viable Spark + 1 NUC resident target.** Against Spark's `UD-Q2_K_XL` (`98.8 GiB`, Mean KLD `0.4299`, PPL
   `+1.3403`), `UD-IQ3_KT-imat` (`120.3 GiB`) eliminates 59 % of Mean KLD and 72 % of PPL loss while fitting
   100 % resident across Spark plus one NUC (`111.1 GiB` routed experts in `78 + 42 GiB` expert banks, plus
   `9.16 GiB` spine on Spark).
3. **Separate bit budgets for `ffn_down_exps` vs `gate/up` plus Hadamard rotation.** `UD-IQ3_KT-imat`'s remaining
   gap to `UD-Q4_K_XL` (`0.0554` at `181.9 GiB`) comes from uniform `3.125` bpw across all three expert projections
   without rotation, versus `UD-Q4_K_XL`'s `4.90` bpw (`Q5_K`/`Q6_K` on `ffn_down_exps` and `Q4_K`/`Q5_K` on
   `gate/up`). Pass A therefore splits bit budgets per projection class and applies input rotation before trellis
   coding.
