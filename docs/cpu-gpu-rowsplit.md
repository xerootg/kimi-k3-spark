# CPU + GPU row split with streamed weights (dense decode on a small-GPU box)

Status: design, approved section by section on 2026-12-08. Nothing below is implemented yet; every number is
either measured (with the log location) or marked **(est.)**.

Test box: x86 desktop, i7-12700 (8 P-cores + 4 E-cores, AVX2 + AVX-VNNI, no AVX-512), 2 x 16 GB DDR5-4800
(JEDEC sticks; PMIC voltage locked at 1.10 V, so no memory overclock), RTX 3050 6 GB (GA107, sm_86, PCIe 4.0 x8,
168 GB/s VRAM), NVMe Gen3 x4. Model: Qwen3.8-27B (hidden 5120, FFN 17408, 64 layers: three linear-attention
(GDN) layers then one full-attention layer, repeating).

## 1. Goal and budget

**Goal:** single-stream decode from 295 ms/token to under 100 ms/token (over 10 tok/s) at quality close to Q6_K,
with output that is md5-identical to a reference configuration.

**Where the time goes today** (Q6_K, 12 layers on the GPU, 8 threads; per-node CPU timing, median of 12 tokens):

| Block | ms / token | share |
|---|---|---|
| FFN down / up / gate (CPU) | 55 + 55 + 54 = 164 | 55% |
| Linear-attention projections (in-proj, z gate, out) | 60 | 20% |
| Full-attention Q/K/V/out | 16 | 5% |
| Copies, reshapes, norms, GDN state | 20 | 7% |
| GPU layers + output head (remainder, serial after the CPU) | 35 | 12% |

Decode is DRAM-read bound: the CPU reads its ~18 GB per token at ~61-65 GB/s, close to the practical ceiling of
DDR5-4800 dual channel. More threads (6 to 16), raising PL1 from 65 to 125 W, and taking the E-cores offline did
not change tok/s.

**Measured headroom:** CPU triad alone 54.8 GB/s; pinned host-to-device copies alone 12.2 GB/s; both at once
50.5 + 11.9 = 62.4 GB/s, i.e. **+14% total DRAM throughput** when the PCIe link streams while the CPU computes.
The link is idle during decode today, and the GPU sits idle for 260 of every 295 ms.

**Levers (they stack):**

| Lever | Removes | est. ms / token |
|---|---|---|
| Today, Q6_K | | 295 (measured) |
| 1. Fewer bytes: IQ4_XS (14.4 GB) | ~35% of the bytes read | ~185 **(est.)** |
| 2. AVX-VNNI kernels for the dense FFN (from `tools/glm53/cpu` g53c) | the compute bound ggml-cpu hits at low bit widths | keeps lever 1 at the roofline |
| 3. CPU + GPU row split with double-buffered streaming | serial GPU time; adds ~12 GB/s of DRAM reads through PCIe | ~150 **(est.)** |
| 4. MTP (measured 1.7x on this box with Q6_K) | | **~90 (est.)** |

**Gate for every step:** a fixed-seed generation must be md5-identical before and after; kernels must match the
existing exact references; quality is KL divergence against Q6_K logits.

## 2. Mechanics

**Data layout.** ggml stores a weight matrix row-contiguous, so a range of output rows is a contiguous byte range of
the tensor. The split is three views of one tensor: rows `[0, r_res)` resident in VRAM, `[r_res, r_res + r_str)`
streamed, the rest read by the CPU from the mmap. The streamed range lives in pinned (registered) host memory so
DMA is asynchronous; the fork's host bank (patch 0078) already provides registered memory with lookup hooks for MoE
experts and is reused here.

**VRAM ring.** Three slots, each one layer's streamed FFN rows. A fill thread issues `cudaMemcpyAsync` on a copy
stream two layers ahead; the compute stream waits on the slot's "filled" event; the slot is refilled after its
"consumed" event. Weight movement does not depend on activations, so the link runs back to back for the whole token.

**FFN split without changing the arithmetic.**
- gate and up share the input; both use the same row split, so each device computes SwiGLU on its own rows. No sync.
- down is split by output rows as well. Each device needs the whole intermediate vector, so the two halves are
  exchanged once (17408 floats, ~70 KB each way), then the down outputs are joined (5120 floats).
- Every output row is computed entirely on one device, so no summation order changes. A column split would need
  partial sums added together and is rejected for that reason.
- Cost: ~2 syncs per layer at ~20-50 us **(est.)**, about 3-6 ms per token.

**Overlap.** The scheduler runs backend splits in order; CUDA launches return immediately and CPU compute is
synchronous, so emitting the GPU half first makes the halves run concurrently. The join waits on an event.

**Exactness.** If the CPU and GPU kernels round differently, the output depends on the split ratio. The CPU side
therefore has to reproduce CUDA MMVQ's arithmetic bit for bit, which the g53c "CUDA-exact CPU experts" already do
for MoE experts. Levers 2 and 3 are one piece of work: exact, CUDA-matching AVX-VNNI kernels for the dense FFN.

**Hook.** The Qwen3.x graph builder under `src/models/` builds the split FFN when `LLAMA_ROWSPLIT=<resident>,<streamed>`
is set. Ratios are tuned per quant from measured bandwidths.

## 3. Milestones

| # | Milestone | Validation | Stop or pivot if |
|---|---|---|---|
| M0 | Measurements: heat map, DRAM concurrency, quant sweep | logged on the box | (the sweep picks the quant) |
| M1 | Standalone microbenchmark: one real FFN layer split CPU/GPU, GPU half first; then a streamed slice through a 3-slot ring | layer time within 10% of max(CPU part, GPU part) | under half the predicted gain: drop streaming, keep resident overlap |
| M2 | Exact CPU dense GEMV for the chosen quant (from g53c, AVX-VNNI), matching CUDA MMVQ | bitwise equal on 600 random rows of 3 real layers, all input cases (g53c harness pattern) | cannot hold >= 55 GB/s while exact |
| M3 | Model integration, resident split only (`LLAMA_ROWSPLIT`) | fixed-seed generation md5-identical across split ratios; tok/s | md5 differs: back to M2 |
| M4 | Streaming ring through the host bank, fill thread two layers ahead | same md5; >= 10% over M3 | gain under 5%: ship M3 alone |
| M5 | MTP on top, final numbers, KLD vs Q6_K | md5 per configuration; KLD table; `docs/experiments.md` entry | |

Each milestone is its own branch and PR on the fork with the Copilot review loop; kernels get a test harness like
`tools/glm53/cpu/test.sh`; numbers count only with a log in `docs/evidence/`.
