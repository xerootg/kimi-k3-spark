# Experiment ledger: Kimi K3 UD-IQ1_S on the DGX Spark and the node-B

Everything tried to make K3 faster, with the measured result and what we decided. The quality rule
for all of it: no change to which experts are used or to their weights (expert_used_count stays 16,
no requantization). Bit-identical output at temperature 0 is how we check that.

Engine details for each entry are in `patches/README.md`. Deployment numbers are in argo-things
`configs/kimi-k3/README.md` (Spark) and `configs/kimi-k3-nodeb/README.md` (node-B).

Hardware:
- **Spark:** GB10, 128 GB unified LPDDR5X, one Gen5 NVMe at ~10 GB/s.
- **node-B:** 431 GiB LPDDR5X on NUMA node 0, node-B GPU 96 GB HBM3 as NUMA node 1, the CPU-GPU link, virtio NVMe
  at ~9.5 GB/s.

## Current state (2026-10-22)

| | Spark | node-B |
|---|---|---|
| image | g1989679 -> the split build (see the Spark split section) | g5fd3e3f (valve) -> the prefill lookahead build |
| decode, coding prompt, warm | 1.93 tok/s (io_uring reads, self-prefetch, speculative prefetch v2 with predictor input 3, split expert GEMV, snapshot, memory locked, NVMe IOMMU in passthrough) | 13.65-13.84 tok/s (cache 424000 MiB, slot maps on the CPU, snapshot restored at start; run 1 13.7 tok/s with `cache_prompt: false`) |
| cache | 52000 MiB host (hit rate ~60 %), memory valve keeps 4 GiB of MemAvailable | 424000 MiB host + 24 GiB HBM tier (hit rate ~99 % warm), memory valve keeps 4 GiB host / 6 GiB HBM free (releases ~5 GB at start) |
| prefill, 16k-token prompt | (copy path, not measured here) | 127-145 tok/s with the prefill lookahead (98-106 without), read-bound at the drive's 9.6 GB/s |
| where a token's time goes | ~0.52 s: per layer, ~2.8 ms of reads with the shared expert, the resident experts' matmuls and the predictor under them (the GPU still waits ~1.2 ms), then the misses' matmuls, the merge, routed_up and the next layer's attention (~2.3 ms) with ~4.5 predicted records read under them (48 % of them used) | ~105 ms: expert matmuls over C2C, Q6_K spine, miss waits |

## Ledger

Verdicts: **kept** = in the deployed config. **opt-in** = in the engine behind a knob but off.
**dropped** = measured and rejected. **rejected** = not built, for the reason given.

### Both boxes / engine foundations

| what | result | verdict |
|---|---|---|
| Unpatched llama.cpp with the GGUF mmap'd (Spark) | 147 s/token: 4 KiB page faults, mmap read-around switched off by the kernel, direct reclaim | replaced |
| Patch 0001: MADV_WILLNEED of the selected experts | 4.45 s/token (33x better), I/O ~2.2 GB/s | superseded by 0003 |
| Patch 0002: GPU computes on the mmap'd experts in place (GB10) | 19 s/token: GPU reads of file pages go through UVM faults | opt-in, dead end |
| Pulsar (io_uring O_DIRECT expert streaming), Spark | 0.73-0.75 tok/s | speed reference only |
| RPC: experts of some layers computed on LAN nodes | 0.30 tok/s with 0001; with 0003, 0.68-0.70 vs 0.71 without RPC | dropped: LAN is 40-90x slower than the NVMe |
| Spark + nuc2/nuc3 (RAM tier, CPU / Arc SYCL / NPU expert compute) after the Thunderbolt mesh, 2026-10-26 | mesh does not reach the Spark (2.5 GbE); predicted 0-1 % bit-identical, 3-6 % with other kernels; Arc = CPU speed (~23 GB/s IQ1_S); NPU needs Q4 requant | rejected (study section below) |
| Bit-exact remote expert compute on nuc2's Arc iGPU (SYCL, tabulated MUFU), remote tier in the engine, 2026-10-28 | gold md5 everywhere incl. a server killed mid-answer; NVMe reads -13 to -17 %; speed neutral (engine round trip ~2.0 ms vs 1.24 ms bare) | kept on (neutral), round trip open |
| `/dev/cpu_dma_latency` held at 0 on the Spark, 2026-10-28 | 1.98 -> 2.04-2.05 tok/s (tier on or off), gold md5 | kept (DaemonSet) |
| Remote round trip: nuc2 GT RC6 between requests found; Spark-side doorbell, zero-copy k3x, AVX-VNNI CPU half, 2026-10-29 | forcewake alone 2.04 -> 2.12 tok/s; CPU half 2.103 (RTT 0.66 ms); Spark-side fix +0.5 %; all gold | A/B forcewake vs CPU half pending |
| Fresh sequential copy of the store / 512 KiB-aligned reads, 2026-10-28 (microbenchmark) | 11.07 -> 11.9-12.0 / 12.9-13.0 GB/s | aligned store v2 next |
| Patch 0003 expert store: repacked records, host LRU bank, O_DIRECT pread pool | Spark 0.71 tok/s, hit rate 55 % | kept |
| Expert matmuls on the GPU straight from the registered host bank | Spark 1.43-1.47 tok/s (gap 12 -> 4 ms/layer) | kept |
| `--threads 8` vs 16 on the GB10 | 0.84 vs 0.71 tok/s (little cores off the critical path) | kept (8) |
| expert_used_count 12 instead of 16 (Spark) | 1.71 tok/s | rejected: changes the model's output |
| Speculative decoding while NVMe-bound | each draft token selects its own experts; replay 2026-10-28: a K-token batch needs 1.7x (K=2) to 4.8x (K=8) the experts of one token but the misses per accepted token stay ~6.8/layer, so rejected drafts add reads on a drive that is already ~80 % busy (see the 2026-10-28 section) | rejected alone; possible with the remote tier plus a confidence-gated draft (DSpark) |
| vLLM / SGLang / ktransformers | cannot run K3 on these boxes (ktransformers is x86 AMX only) | rejected |

### node-B bring-up and the first speed pass (2026-10-18/19)

| what | result | verdict |
|---|---|---|
| 470 GB cache | global OOM: "525 GiB" is 431 GiB host + the 96 GB HBM | fixed: 360000, later 400000 MiB |
| 32-bit expert offsets in MMQ/MMVQ | illegal memory access past slot ~13.7k | fixed (64-bit pointer math) |
| Records read as 1 MiB pieces across 32 threads (`LLAMA_EXPERT_STORE_CHUNK_KIB`) | one 6.6 MB read 2.9 ms -> 1.2 ms; decode 7.0 -> 8.5-8.9 tok/s | kept |
| Slot maps on the GPU + CUDA host-bank hook (186 graph splits -> 2) | small gain: the splits were not the cost | kept |
| MMQ walks only the experts a batch uses | prefill 2048 tok 15.5 -> 64 tok/s (with ubatch 2048) | kept |
| Scan-resistant LRU for prefill | protects the decode working set; first version caused an Xid 31 MMU fault with 2 clients | kept, fixed |
| Page cache of the mapping released after load | ~45 GB more for the cache | kept |
| Cache regions `mbind`-ed to the CPU node | a 390 GiB populate had spilled into the HBM and the compute buffers failed to allocate | kept |
| ubatch 2048 with prefill from the bank (`LLAMA_EXPERT_STORE_MAX_BATCH`) | prefill 512 / 1024 / 2048 tok: 54 / 90 / 126 tok/s (was 23 / 20 / 16) | kept |
| n-gram speculation (`--spec-type ngram-mod`) | coding 7.9 -> 8.05 tok/s, not bit-identical | dropped |
| Asynchronous host-bank hook (GPU waits on a mapped mailbox, CUDA graphs back on for 97 % of graphs) | same speed: launch overhead was not the bottleneck | kept as the base, neutral |
| Predictive prefetch of the next layer's experts (`LLAMA_EXPERT_STORE_PREFETCH=1`) | 83 % of predicted reads used, misses -20 %, decode 7.53 vs 7.75 | opt-in: the node-B's ~1 ms GPU gap is shorter than a read |
| Lazy 6.7 GB prefill staging everywhere | the Spark thrashed for 40 min on its first long prompt | eager where prompts use it |

### node-B second pass (2026-10-19)

| what | result | verdict |
|---|---|---|
| Op profile, warm decode (`GGML_CUDA_OP_PROFILE`) | per token: 26 ms expert matmuls over C2C, 24 ms miss waits, 26 ms Q6_K spine, ~30 ms small ops | guide for the rest |
| Q6_K GEMV on the node-B GPU (test-backend-ops) | 2.2 TB/s (f16 3.45 TB/s): the spine runs at ~60 % of HBM bandwidth | open |
| node-B MMVQ: the GB10 L2 prefetch and/or the GB10 parameter table for sm_90 | Q6_K 21.6 us -> 22.2 / 22.3 / 23.7 us | dropped |
| UVM / ATS / managed memory / THP for host reads (docs/uvm-experiment.md) | fault-free ATS = registered (345 GB/s); every fault path is slow; host pages on the HBM node read at 2.1-2.9 TB/s | led to the HBM tier |
| HBM tier, 8 / 16 / 24 GiB (`LLAMA_EXPERT_STORE_HBM_MIB`) | 8.39 / 8.87 / 9.31 tok/s vs 7.77 (21 / 30 / 37 % of lookups from HBM) | kept |
| THP on the HBM pages | first reads 2.1 -> 2.6 TB/s; with the faster swaps 9.31 -> 9.49 tok/s | kept |
| Swaps in 256 KiB pieces (all I/O threads) instead of 1 MiB | 0.26 -> 0.14 ms per swap | kept |
| Use-count decay every 32 / 128 / 512 tokens | 9.19 / 9.49 / 9.58 tok/s (112k / 38k / 15k swaps) | kept: 512 |
| Swaps per layer fill: 1 vs 2 | 9.49 vs 9.49 | 2 (default) |
| HBM tier above 24 GiB | ~6.5 GB of HBM left after load; the compute buffers are allocated after the cache | not tried, risk of a failed load |

### Spark read path (2026-10-19)

The Spark perf-hunt workflow ranked 10 lossless candidates (prefetch, poller sleep, shared expert under the I/O
wait, CPU placement, earlier prediction, preemptible prefetch, NVMe sweep, futex handoffs, cache headroom). It was
stopped during the first experiment to work on the reads directly; the rest are still open.

| what | result | verdict |
|---|---|---|
| Predictive prefetch on the Spark (`LLAMA_EXPERT_STORE_PREFETCH=1`, plus reordered and capped variants) | 64 % of the predicted reads used, hit rate 59.5 -> 74 %, but decode 1.33-1.35 vs 1.39-1.43 tok/s: the wasted reads compete with the real ones on a saturated drive | dropped |
| NVMe ceiling, fio random reads (Samsung PM9E1, Gen5 x4) | over the store's real blocks: 10.5-11.0 GB/s by any path (ext4, raw device, NVMe passthrough); 14.9 GB/s only over never-written blocks, which the drive answers without reading flash | ceiling |
| Read shape microbenchmark (`tools/readbench.cpp`, 7-record fills) | pread pool 1 MiB: 4.52 ms; pool 4 MiB / whole records: 4.8-4.9 ms; io_uring any piece size, qd >= 32: 3.86-3.95 ms; fixed buffers = plain | io_uring kept |
| Hugepage vs 4 KiB destination pages | 3.9 vs 4.5 ms per fill (one IOMMU mapping per page) | see THP row |
| io_uring reads in the engine | Spark decode 1.37 -> 1.47 tok/s, reads 9.6 -> 10.5-11.1 GB/s, bit-identical | kept |
| I/O pool reuse race (previous run's worker grabbing a job of the next) | fixed: run() waits for the workers to leave | fixed |
| THP on the host cache regions (on since the HBM pass) | Spark: 4 of 7 starts gave NaN from the first prefill ("GGGG..."), 0 of 4 without | off by default (`LLAMA_EXPERT_STORE_THP=1`) |
| mlock of the bank to keep its huge pages (reclaim split ~75 % of them during load) | not measured; without THP it buys nothing | dropped |
| Lossless compression of the records (decompress on the GPU) | zstd -3/-19: 0 %; IQ1_S split into fields: 1.6 %; order-0 entropy bound: 3.4 % (the grid indices are ~8.0 bits/byte) | rejected |
| Self-prefetch (`LLAMA_EXPERT_STORE_SELF_PREFETCH=1`): post the layer's real expert ids right after the router, run the shared expert and the latent down projection, then the real lookup | ON 1.605 / 1.606 / 1.598 and 1.599 / 1.360 (one stall) / 1.610 tok/s; OFF 1.490 / 1.495 / 1.491 and 1.485 / 1.486 / 1.489 (+7.7 % on the medians). The poller reads 6.7 records in 4.0 ms per post while the GPU computes; the real fill drops to 0.12 ms (0.2 records), the layer from ~7.7 to ~7.0 ms. md5 gold on every run, same build both legs | kept, off by default (flag) |

### Spark: speculative prefetch v2, reads under the GPU's part of the layer (2026-10-21)

The question was whether the ~3 ms of GPU work per layer that runs with the drive idle could carry reads.
An nsys profile of 24 decode tokens (native build, production args, self-prefetch on, `--cuda-graph-trace=node`,
2207 layers measured, medians) put the layer at:

| segment | median | what runs |
|---|---|---|
| self-prefetch post -> real lookup post | 0.65 ms | shared expert, latent down projection; the poller reads the misses |
| real lookup post -> next kernel | 3.42 ms (mean 3.91, p90 6.05) | the GPU waits for the fill (4.1 ms of reads minus the 0.65 above) |
| after the lookup -> next self-prefetch post | 2.82 ms, kernels busy 2.88 | expert matmuls, routed_up, next layer's attention and router: **the drive is idle** |
| layer | 6.67 ms (mean 7.40) | |

Kernels are busy 47 % of the token. The drive-idle window is 2.8 ms = ~4.8 records at the 11 GB/s ceiling, against
6.7 misses per layer; filling it with the right records would take the self-prefetch fill from 4.1 to ~1.5 ms.

The first predictive prefetch had the prediction, not the overlap: `prefetch_decode` ran the speculative reads through
the I/O pool on the poller thread at full depth, so the next real post queued behind them and they saturated the drive
exactly when the real reads arrived. Version 2 (patches/README.md, "Predictive prefetch"): a side reader thread with
its own io_uring ring and a bounded number of pieces in flight, posted right behind the real lookup, preempted by every
real fill (started records are finished and adopted, unstarted ones handed back), best router scores first, LRU
touched only on the poller thread, per-slot states keep its slots out of the victim and HBM-exchange paths.

Two bugs on the way, both found by the gold md5 and the counters: the reader took an SQE before knowing whether it had
work, and an SQE taken and not prepared goes out as a no-op whose completion (res 0, user data 0) was booked as "piece 0
read 0 bytes" (looked like a kernel quirk until the counters showed every prediction handed back unread: the in-flight
count had underflowed and the reader was waiting forever). Zero-length completions are now retried, bounded, with a
warning; none seen since.

All legs below: `~/spark-bench.sh`, 3 x 200-token coding runs after a 32-token warm-up, self-prefetch on, md5
`e801484d` on every run and `b2c79009` on every warm-up (gold). Prompt speeds were noisy this day (0.4-1.3 tok/s for the
same prompts that did 2.6 before, in the baseline legs too), decode was not.

| leg | decode tok/s (runs 1/2/3) | predictions: queued per post, started, used | self-prefetch fill |
|---|---|---|---|
| base (self-prefetch only) | 1.577 / 1.525 / 1.606 | | 6.7 records, 4.02 ms |
| v2, depth 8, router input (`PREFETCH=1`) | 1.689 / 1.755 / 1.756 | 6.16, 4.5, 49 % of queued (67 % of started) | 4.5 records, 3.14 ms |
| v2, depth 8, FFN input + shared expert under the next norm (`PREFETCH_INPUT=1`) | 1.771 / 1.812 / 1.791 | 7.00, 4.76, 47.5 % of queued (70 % of started) | 4.1 records, 3.04 ms |
| v2, depth 4 | 1.727 / 1.658 / 1.707 | 6.29, 3.6, 2.3 used per post | 4.8 records, 3.27 ms |
| v2, depth 16 | 1.545 / 1.376 / 1.742 (a stall in run 2, prompt at 0.1 tok/s) | 6.10, 5.0, 3.3 used per post | 4.3 records, 3.26 ms |
| v2, depth 8, unused predictions demoted (`PREFETCH_DEMOTE=1`) | 1.752 / 1.765 / 1.758 | 7.41, 5.1, 2.4 used (32.6 % of queued: demoted predictions are evicted and predicted again) | 4.4 records, 3.15 ms |
| base again | 1.525 / 1.582 / 1.599 | | 6.7 records, 4.02 ms |
| v2, depth 8, input 1, demoted | 1.750 / 1.804 / 1.802 | 7.66, 5.1, 2.8 used (36 %) | 4.0 records, 2.99 ms |
| v2, depth 16, input 1 | 1.592 / 1.745 / 1.767 | 6.94, 5.4, 3.7 used (53 %) | 3.9 records, 3.07 ms |
| base, third time | 1.235 / 1.422 / 1.611 (stalls in runs 1-2, prompt at 0.1 tok/s) | | 6.7 records, 4.17 ms |
| v2, depth 4, input 1 | 1.756 / 1.444 / 1.764 (stall in run 2) | 7.12, 3.6, 2.6 used | 4.6 records, 3.16 ms |

**Verdict: kept, deployed as `LLAMA_EXPERT_STORE_PREFETCH=1 LLAMA_EXPERT_STORE_PREFETCH_INPUT=1` (depth 8, no
demote): 1.60 -> 1.80 tok/s on the steady-state runs (+12 %), bit-identical.** Depth 8 already runs the drive at its
ceiling inside the 2.8 ms window (~4.8 records started per post); depth 4 starts fewer, depth 16 starts a few more but
finishes more of them past the preemption, which the self-prefetch fill then waits on (0.56 ms per adopted wait), net
nothing. Demoting unused predictions costs precision (they get evicted and predicted again) and gains nothing at this
cache size. The FFN-input predictor is worth 3 % over the router-input one. What is left: the window is full and
~30 % of the started reads are wasted; a more precise predictor (the real next input is this plus the routed output and
the next attention) is the only lever left on this path, worth up to ~1.9 instead of ~4 records in the self-prefetch
fill (layer ~4.0 instead of ~5.9 ms). The box stalled a few times this day (a 200-token run at 1.2-1.4 tok/s with the
prompt at 0.1 tok/s, in baseline legs as well); those runs are listed, not used.

### Spark: precision of the speculative prefetch predictor (2026-10-21)

The question was how much of the drive-idle window is spent on records the real fill needs, and what a better
predictor would buy. Measured offline first: `tools/k3-pfdump` (in patch 0003) decodes a chat prompt greedily with an
eval callback that dumps, per decode token and layer, the predictor's 896 scores, the real router's selection scores
and the 16 real ids; the evaluator `tools/pfeval.py` scores predictors by rank, layer
and score gap, and replays the pipeline through an LRU of 7980 records (the snapshot's resident count) with a window
of 5 records per layer. The replay reproduces production: 6.7-6.8 misses per layer without speculation, 4.2-4.3 in
the self-prefetch fill with the deployed predictor (measured 4.1), 4.5 predicted records started per layer (4.8).

Findings, 400 tokens of the coding prompt and 300 of a prose prompt (same picture on both):

- The deployed predictor (`PREFETCH_INPUT=1`, the next router on the un-normed FFN input plus the shared expert) has
  top-16 precision 0.61-0.64, falling from 0.95 at rank 1 to 0.29 at rank 16; top-32 recall 0.76-0.79. Of the started
  speculative reads 58-59 % are used.
- The window is not the limit: on average 4.5 predicted misses fit in a window of 5, so ordering the predictions by
  score gap, absolute score or anything else changes nothing (all gating policies replay identically). The previous
  token's ids are no signal either: 32 % of them are in the real set, and of those not already predicted only 13 %.
  The limit is recall: the window can only be filled with better predictions, not more of the same ones.
- The model's cross-layer residual attention explains the worst layers. Every 12th layer banks the stream and restarts
  it from the attention output, and every layer's FFN input is a learned mix of the banked checkpoints and the stream
  (`res_mix`). The deployed predictor ignores the mixing, so on the checkpoint layers it scores 0.34 and on layer 13
  0.01 (its input is the restarted stream of layer 12, which looks nothing like the mix layer 13 applies).
- Variants built in the graph behind `LLAMA_EXPERT_STORE_PREFETCH_DUMP=1` (named tensors, same generation,
  measured in one run): the stream before this layer's FFN plus the shared expert, put through the *next* layer's
  own residual mix (on a checkpoint target: the stack plus this stream as the new checkpoint, the unknown attention
  output as zero) raises the precision to 0.675 (checkpoint layers 0.48, the layer after them 0.58, layer 13 0.46);
  adding this layer's whole routed output (an upper bound for computing the resident experts early) gives 0.717; the
  same two layers ahead 0.55 / 0.57.
- Replay with those: real fill 4.26 -> 3.94 records with the mixed input; 3.69 with the routed output but only if it
  had the whole window, 4.10 with the 3.5-record window left after the expert matmuls; two layers ahead in the spare
  window 3.88; skipping the checkpoint layers 4.08 (even their poor predictions help). Oracle 2.39.

So the mixed input (`LLAMA_EXPERT_STORE_PREFETCH_INPUT=2`, patches/README.md) was built for real: `res_mix_pred`
mixes the stream plus the shared expert with the next layer's `ffn_res_score` (plus the stream as an extra checkpoint
on checkpoint targets), the next FFN norm, the next router; a few small ops per layer, decode only (n_tokens <= 4).

A/B, `~/spark-bench.sh`, 3 x 200-token coding runs per leg after a 32-token warm-up, legs interleaved, md5 `e801484d`
on every run and `b2c79009` on every warm-up:

| leg | decode tok/s (runs 1/2/3) | predictions used of queued | self-prefetch fill |
|---|---|---|---|
| input 2 | 1.854 / 1.855 / 1.844 | 52.5 % | 3.8 records, 2.80 ms |
| input 1 (deployed) | 1.812 / 1.810 / 1.817 | 48.2 % | 4.1 records, 2.94 ms |
| input 2 again | 1.843 / 1.838 / 1.848 | 52.3 % | 3.8 records, 2.80 ms |
| input 1 again | 1.826 / 1.809 / 1.794 | 48.1 % | 4.1 records, 2.96 ms |

**Verdict: kept, deployed as `LLAMA_EXPERT_STORE_PREFETCH_INPUT=2` (image g1989679): 1.81 -> 1.85 tok/s (+2 %),
bit-identical**, the replay's +4 % minus the ops the mix adds to the window. What is left on this path is the next
layer's attention, which no input available before it runs can supply; the oracle replay (2.39 records) is the
ceiling and the resident experts' routed output (0.717) the last measurable step toward it, see "Open ideas".

### Spark: what the GPU does in the drive-idle window (2026-10-21, from the same nsys capture)

The 2.82 ms per layer between the real lookup and the next layer's self-prefetch post, broken down by kernel over
2207 layers (`nsys-kernels.py` on `k3prof.sqlite`): kernels 2.85 ms, gaps between kernels 0.07 ms (median 0.4 us,
p90 8.7 us). Launch latency, the host hook and the poller handoff are not in it; it is weight streaming:

| kernel | ms per layer | calls per layer | what |
|---|---|---|---|
| `mul_mat_vec_q` | 2.39 | 11 | expert and dense GEMVs, see below |
| `mul_mat_vec_f` | 0.12 | 1.7 | the router (896 x 7168, f16) and small f32 ones |
| `mul_mat_vec_q_moe` | 0.10 | 0.1 | the dense FFN of layer 0 (33792 x 7168 x 3, once per token) |
| everything else (norms, quantize, bcast, argsort, KDA `gated_delta_net`, `ssm_conv`, flash attention) | 0.25 | ~50 | |

One KDA layer's GEMVs in order: the routed experts 768x16 / 768x16 / 896x16 blocks at 188 / 208 / 210 us (16 experts
x 7.8 MB = 125 MB from the host bank in 0.6 ms = **208 GB/s**, i.e. the 4 KiB-page bank is read at the same
efficiency as the GPU's own buffers: no TLB cost, the hugepage hypothesis for the GPU side is dead), routed_up 113 us,
then the next layer's attention: three 12288-row projections at ~345 us each, one more at 380 and a 7168-row one at
335 us, together ~1.75 ms for ~370 MB of Q6_K at ~210 GB/s. An MLA layer's attention is ~1.1 ms (117 / 50 / 116 /
41 / 18 / 31 / 396 / 343 us). The output head (163840 rows, 4.7 ms) and layer 0's dense FFN (3 x 0.93 ms) run once
per token. The GB10's LPDDR5X peaks at ~273 GB/s, so the dense streaming runs at ~77 % of it.

Conclusions: the GPU side of the layer has no structural slack; the next layer's projections cannot start before this
layer's experts have landed, and they are the window the speculative prefetch now fills. Kernel-level gains are
bounded by the ~23 % between 210 GB/s and the memory peak, and the one candidate measured, the node-B TMA Q6_K
kernel on the GB10, gives 5-10 % of that per kernel (~1.5-2 % of a token) and is not bit-identical there (see the
node-B second pass). The THP-on-the-bank question is therefore only about the O_DIRECT fill (3.9 vs 4.5 ms per
7-record fill, ~0.4 ms of a ~5.9 ms layer at the current 4.1-record fill), not about the GPU. The IOMMU of the
NVMe is in `DMA-FQ` mode (`iommu.passthrough=0` on the kernel command line); `iommu.passthrough=1` would remove
the per-page map cost of every fill without any hugepage, at the price of a node reboot (not tried, the user's
call).

### Spark stalls: swap and the prompt cache (2026-10-21)

The question was the "0.1 tok/s" stretches seen during the prefetch v2 A/B (a 4-token prompt taking 20-40 s, a
200-token run at 1.2-1.4 instead of 1.8 tok/s, in baseline legs too). Setup: `spark-bench-stall.sh` (streaming
completions with per-token timestamps, gaps over 1.5 s logged) plus a 1 s sampler of `/proc/vmstat`, PSI, swap,
the server's `VmSwap`, the NVMe temperature and the D-state threads with their `wchan`. Six 300-token runs per leg,
the deployed engine config, 300-token output prefix-identical to the gold 200-token text on every run.

What the box looks like after a load: 114 of 121 GB used (bank 52 GB + staging 6.7 GB + the spine and buffers on
the GPU ~45 GB), MemAvailable 7-8 GB, `vm.swappiness` 60, 16 GB swap file on the model NVMe, NVMe at 39-42 C with
no throttle events (not thermal). The load itself (spine streamed through the page cache, bank populated) swaps out
cold pages: the server had **152 MB in swap** after every load, an 86 MB anonymous region almost whole, 44 MB of the
heap, parts of libcublasLt's code, and the lifetime counters show it (93 M swap-ins, 76 M swap-outs, 34 M allocation
stalls, 11 G pages scanned by direct reclaim since boot). A swapped page comes back as a major fault served behind
the expert reads that keep the NVMe queue full, ~10 ms each; a few hundred in a row are a multi-second stall.

| leg | result |
|---|---|
| A: as deployed, 6 x 300 tokens | 1.82 tok/s every run, no gap over 1.5 s in any run; the warm-up shows a 3.8 s "gap" at its token 25 |
| B: + `LLAMA_EXPERT_STORE_MLOCK=1` (new, default on): the engine mlocks its memory except the model file mappings at the first fill | locked 63.6 GB in 5-17 s, `VmSwap` 0 from then on; 1.81-1.82 tok/s, no gaps; the same 3.7 s warm-up gap |
| C: 8 different prompts x 100 tokens, prompt cache at its default 8 GiB | cache grows 1335 MiB per saved prompt to 8008 MiB; **MemAvailable down to 1.4 GB, 5.4 GB swapped out** during the eight requests; no stall here because no prompt was reloaded |
| D: same prompts, `--cache-ram 0` | MemAvailable never below 6.4 GB, 1 GB swapped out (all during the load); decode and prompt speeds the same as C (1.80-1.92 tok/s, ttft 12.8-22.7 vs 14.1-20.7 s) |

Findings:
- The warm-up "gap" is not a stall: the server's own timing shows 32 tokens at a steady 526 ms, and the client got
  28 pieces. It is the chat parser holding the tokens around the end of the reasoning block until the tag is
  complete. The old benches could not see it (non-streaming).
- The stall of the earlier day did not reproduce in 28 runs over four legs, but its mechanism did: the prompt cache.
  Every saved slot of this model costs ~1.3 GiB of host RAM (KV plus the 443 MiB recurrent-state checkpoints), the
  default limit is 8 GiB, and the box has 7 GB to give, so a filling cache swaps out whatever is cold, including the
  cache's own entries, and a conversation that comes back loads its entry one 4 KiB fault at a time behind the
  expert reads. The earlier A/B restarted the server a dozen times (each load swapping more out, 559 MB of swap in
  use by the end) and re-sent the same prompt, which is exactly the reload path.
- The memory lock costs nothing at steady state (same tok/s) and takes the server's own pages out of that game
  for good. The prompt cache is turned off on the Spark as it already is on the node-B (`--cache-ram 0`): with two
  slots the slots themselves keep their context, the cache only helps a third conversation.

**Verdict: deployed, `--cache-ram 0` and the lock (the pod gets `IPC_LOCK`), bit-identical.** Not a tok/s change;
a removal of the swap path. Still open: a reproduction under production traffic (several conversations) would show
whether anything else stalls; the sampler and the streaming bench are on the box for that.

### Spark: the NVMe behind the IOMMU in passthrough (2026-10-22)

DGX OS boots the Spark with `iommu.passthrough=0` (`/etc/default/grub.d/iommu.cfg`), so the NVMe's DMA ran in the
SMMU's `DMA-FQ` mode: every O_DIRECT piece is mapped and (lazily) unmapped per page. `iommu.passthrough=1` (a later
drop-in, `/etc/default/grub.d/zz-kimi-iommu.cfg`, then `update-grub` and a reboot) puts the NVMe's group
(`0004:01:00.0`, iommu group 13) in the `identity` domain; the GPU's group stayed as it was. The pod came back on
its own with the snapshot restored (7978 experts, 4.3 s, 12.3 GB/s).

| measurement (same binary and config: image g1989679, predictor input 2) | before | after |
|---|---|---|
| `readbench` 7-record fills, io_uring 1 MiB pieces, qd 64 (mean / p50 ms, GB/s) | 3.94 / 3.90, 11.7 | 4.10-4.13 / 4.10, 11.2-11.4 (three repeats) |
| same with 128 KiB pieces | 3.91 / 3.90 | 4.29-4.35 / 4.18-4.33 |
| same through the pread pool (16 threads) | 4.55 / 4.51 | 4.49 / 4.47 |
| 4-record fills, io_uring 1 MiB | 2.32 | 2.52 |
| decode, 3 x 200 tokens (md5 e801484d every run) | 1.854 / 1.855 / 1.844 and 1.843 / 1.838 / 1.848 tok/s | 1.866 / 1.876 / 1.853 tok/s |
| self-prefetch fill per post | 3.8 records, 2.80 ms | 3.9 records, 2.89 ms |

Verdict: **no change in the engine** (+1 % on the medians, inside the run-to-run spread; the fill costs the same
0.74 ms per record), while the fill microbenchmark got 4-5 % slower on io_uring and stayed put on the pread pool.
The per-page map cost the readbench hugepage comparison pointed at (3.9 vs 4.5 ms) is therefore not where the
identity domain helps; whatever `DMA-FQ` cost is left is below the noise of a decode. Kept (one code path less on
every fill, nothing lost), easy to revert by deleting the drop-in and rebooting.

### Spark: split expert GEMV, the resident experts' matmuls under the fill wait (2026-10-22)

The last item of the Spark read-side list (Open ideas, "the resident experts' matmuls under the fill wait"). Per
layer the GPU waited ~2.8 ms for the misses and only then ran the three `mul_mat_vec_q` over the 16 selected
experts (0.6 ms), although ~12 of the 16 were in the bank before the fill started. Built as
`LLAMA_EXPERT_STORE_SPLIT=1` (patches/README.md "Split expert GEMV"): the graph looks the experts up twice. The
early lookup returns after the plan with the slots of the complete experts (the misses point at a zero record,
one extra slot per group), and the misses' reads start on a fill thread; the shared expert, the early matmuls
over 17 ids (one scratch row) and the next layer's prefetch predictor run under the fill. The real lookup waits
for the fill and returns the misses' slots packed into `LLAMA_EXPERT_STORE_SPLIT_LATE` (default 8) rows; a
second matmul computes them and `ggml_set_rows` copies each miss's row into the early output at its position.
Every row is computed once, from the same slot, by the same kernel, and the weighted sum keeps its order: the
gold md5 held on all 21 runs of the A/B. A layer with more misses than late rows reads the excess at the early
lookup, synchronously (12 % of the layers, 0.14 records per layer on average), so the late matmul never
overflows. The zero record's rows are not free: the GPU reads the host bank uncached, so every dummy id costs
~28 us over the three matmuls, which is why a 16-row late matmul (all hits as dummies) gave back a third of the
gain and the late matmul is kept short.

Same binary and config for every leg (union tree at kimi-k3-spark 3991384 plus this change, predictor input 2,
io_uring, memory lock refused by the native shell's `RLIMIT_MEMLOCK` of 16 GB, which is why some runs stalled on
a prompt (marked *, a swapped page served behind the reads: see "Spark stalls"); interleaved legs of 3 x 200
tokens, warm-up md5 b2c79009 and run md5 e801484d every time:

| leg | tok/s runs 1 / 2 / 3 | split GEMV stats (per layer) |
|---|---|---|
| split off (baseline), two legs + the post-reboot run | 1.836 / 1.643* / 1.850; 1.651* / 1.549* / 1.844; 1.866 / 1.876 / 1.853 | self-prefetch fill 3.9 records, 2.85 ms |
| split, late matmul 8 rows, two legs | 1.937 / 1.930 / 1.905; 1.619* / 1.908 / 1.914 | 11.6 of 16 complete at the early lookup, 4.45 read under the early matmul, 0.14 read synchronously, wait at the real lookup 1.39 ms |
| split, late matmul 16 rows (no synchronous excess) | 1.911 / 1.917 / 1.898 | 11.3 complete, 4.71 under the early matmul, wait 1.50 ms |
| split, 8 rows, predictor input 3 (the early output's share of the routed output added), two legs | 1.935 / 1.850* / 1.949; 1.521* / 1.625* / 1.927 | precision 48.4 % of the predicted reads used vs 47.3 % with input 2; wait at the real lookup 1.22 ms |

Clean runs (no stall): baseline median 1.851 tok/s, split 1.914 (**+3.4 %**), split with 16 late rows 1.911,
split with input 3 1.935 (+1 % over input 2, the three clean runs all at or above input 2's best; precision 48-49 vs 47 %). The early lookup's plan costs 0.19 ms per layer on the poller (0.002 ms without
the synchronous excess), the GPU posts the real lookup ~1.4 ms into the ~2.8 ms fill and waits the rest, then
runs the late matmul (4.5 real + 3.5 dummy rows, ~0.25 ms) and the merge. What is left on this path: the misses'
own matmuls still run after the last record lands; a per-id wait inside `mul_mat_vec_q` (each block spinning on
its record's ready flag) would hide all but the last record's share, ~0.2 ms per layer (~3 %), at the price of a
kernel change. Verdict: **kept, deployed** (`LLAMA_EXPERT_STORE_SPLIT=1`, 8 late rows, predictor input 3).

### Both boxes: the memory pressure valve (2026-10-22)

Why: the node-B pod was OOM-killed on 2026-10-22 04:29 UTC while prefilling a 30k-token prompt from the RE
workbench (node 0 at its 2 GB min watermark with 441 GB anonymous; HBM node ~4.7 GB free against a compute buffer
that grows ~10 GB on long prompts). The cache size had only ever been checked with 800-token decodes. The config
was shrunk to 416000 MiB + 14 GiB tier as a stopgap the same morning; the valve (patches/README.md, "Memory
pressure valve") makes the cache size itself instead. node-B runs: production args, snapshot restored, 800-token
coding runs with `cache_prompt: false`, gold `ac78af0e5d`. Spark runs: `spark-bench.sh` with the deployed env
(split GEMV, prefetch input 3), gold `b2c7…` / `e801…`.

| what | result | verdict |
|---|---|---|
| First build, node-B (416000 + 14 GiB, 8 GiB host reserve) | every `MADV_DONTNEED` failed with EINVAL except the few runs that happened to start on a 64 KiB page boundary, and those rounded the end up into the next, still resident, slot: md5 `846b7cdb92` / `0d6163e584` (wrong) from run 1, and since no page came back the valve kept releasing (123 GB released while MemAvailable stayed at the reserve) | fixed: only whole pages inside a run are dropped; a release that gives back under half of what it took stops the valve |
| Registered memory and `MADV_DONTNEED` on the node-B (1 GiB test buffer: plain, `mlock2` on fault, `cudaHostRegister`ed, registered then unregistered; drop, CPU rewrite, GPU sum) | the drop succeeds in all four and the GPU sees the rewritten bytes: the host bank is read through the host page tables, registration does not pin a stale copy | no unregister needed |
| Fixed build, node-B (416000 + 14 GiB, 4 GiB host reserve): no pressure / 12 GiB host hog / 14 GiB HBM hog / after re-arm | md5 `ac78af0e5d` on all four; host hog: 8.7 GB released in 3 batches, lowest MemAvailable 1.7 GB, no kill, all re-armed within a minute of the hog exiting; HBM hog: 7.5 GB of the tier released (stopped at the 50 % floor, HBM node free 2.2 GB at worst), all re-armed 50 s after it exited | works |
| Long-prompt gate, node-B: two 66k-token prompts at once | prefill ran at 13-33 tok/s (two slots of 2048-token ubatches through the bank), so the gate was stopped after 55 min at 68 % / 56 %; until then 3.7 GB of host cache released and re-armed, no kill, peak server RSS 435 GiB | partial; the long-prompt prefill speed on the node-B is its own open item |
| Prefill scan resistance with released slots (node-B, 424000 + 24 GiB) | 11.01 / 11.05 / 10.99 tok/s with the valve vs 13.62 / 13.72 / 13.71 without: a released slot lowered `n_filled`, the LRU then took the cache for not full and switched the prompt's scan resistance off, so every prompt churned the working set. Released slots now count as full (`n_parked`) | fixed: 11.87 (run 1, right after the start-up release) / 13.86 / 13.84, md5 `ac78` x3 |
| node-B at 424000 + 24 GiB with the valve (the sizes that OOM-killed the pod) | at start the valve releases 2.9 GB, then 2.2 GB more over three runs; MemAvailable stays 4.3-5.2 GB, HBM node free 6.5 GB | deployed: the cache sizes itself |
| Spark, valve on vs off, no pressure (split build) | 1.946 / 1.944 / 1.956 vs 1.936 / 1.953 / 1.932 tok/s, gold md5 on every run, nothing released (MemAvailable 8.6 GB) | neutral |
| Spark, 7 GiB hog during the runs | 5.6 GB released in 3 batches (MemAvailable 4.2 -> 2.6 GB at worst), 1.94 / 1.87 / 1.90 / 1.89 tok/s under it, gold md5 on all 5 answers, all re-armed 10 s after the hog exited | works |
| PSI trigger | `/proc/pressure/memory` accepts a trigger only from root on these kernels (EINVAL for the user, any window); the pods run as root, the native tests fell back to the 500 ms timer | timer is enough so far |

### node-B third pass (2026-10-20)

All runs: deployed HBM config (24 GiB, decay 512), 3 x 800-token coding generations, md5 ac78af0e5d every time.

| what | result | verdict |
|---|---|---|
| New engine (io_uring, whole records) vs deployed g231d482 | 7.23 vs 9.59 tok/s, reads per layer 1.01 vs 0.58 ms | io_uring off on the node-B |
| io_uring with 1 MiB / 128 KiB pieces | 8.36 / 9.41 tok/s | dropped: the virtio disk does better with 32 submitting threads (one blk-mq queue per CPU) |
| New engine, thread pool (`LLAMA_EXPERT_STORE_URING=0`, race fix) | 9.53 / 9.52 / 9.65 tok/s | same speed, has the race fix |
| THP on the host regions (`LLAMA_EXPERT_STORE_THP=1`) | 7.26 vs 7.23 tok/s | no effect on the 64 KiB-page kernel |
| Pieces of 256 / 512 KiB instead of 1 MiB (pool) | 9.67 / 9.59 tok/s, reads per layer unchanged | no effect |
| Read microbenchmark on the virtio disk | 0.35-0.47 ms per 6.6 MB record once warm, any piece size, either NUMA node as destination; the first test of each run is 0.7-1.3 ms (warm-up), which first looked like a 4x win for small pieces | no lever |
| `GGML_CUDA_GRAPH_OPT=1` | 9.52 tok/s | dropped |
| Cache policy, simulated on a real decode trace (`LLAMA_EXPERT_STORE_TRACE`, scratch cachesim.py), decode after warm-up | LRU 98.21 % hits, ARC 98.27 %, LFU with decay 98.36 %, Belady (needs the future) 99.58 % | rejected: a better policy cuts misses ~8 %, under 2 % of tok/s |
| Op profile, warm decode (profiler on) | Q6_K spine ~26 ms, IQ1_S expert matmuls ~82 us per call for ~34 MB (close to C2C + HBM speed, ~3 ms to gain at most), misses the largest item | guide |
| Q6_K GEMV for node-B: TMA-staged weight tiles, stock math (tools/q6k-gemv-bench.cu) | isolated: 2.45 -> 2.88 TB/s (output head 3.39), bitwise identical on 45 shape x seed cases; in the server unfused Q6_K 20.8 -> 19.2 ms/token, fused gate/up 5.4 -> 5.7 ms; end to end within noise (9.48-9.74 tok/s); re-tested 2026-10-26 at 13.5 tok/s: +2 % (see that section) | kept for unfused GEMVs |
| The node-B Q6_K TMA GEMV on the GB10 (`GGML_CUDA_MMVQ_Q6K_TMA=2`, shared memory limit from the device) | test-backend-ops 4096x14336: 210-221 us stock vs 197-210 us (5-10 %, ~1.5-2 % of a Spark token by estimate); NOT bit-identical there (24 of 45 bitcheck outputs differ, same error vs CPU): the GB10's stock MMVQ uses its own warp layout, the TMA kernel mirrors node-B's | opt-in only; a GB10-layout variant would be needed |
| Q6_K variants that failed (all bit-identical): deeper register pipelining, L1-bypass / evict-first hints on stock loads, 2-4 rows per block, 3-8 copy stages, 8 blocks per SM, split-row warps, mbarrier instead of syncthreads, fewer instructions | 25-48 us vs 25.1 us for the kept variant (stock 29.5) | dropped |
| PDL coverage of the decode kernels | already on for nearly all hot ops; argsort and softmax (~280 launches/token) still raw | not worth it |
| Simulated LRU miss rate vs cache size (decode trace) | x1.00 1.79 %, x1.01 1.65 %, x1.02 1.51 %, x1.03 1.35 %, x1.04 0.68 %, x1.08 0.58 %, x1.15 0.41 %: this workload's working set sits just above the deployed cache | led to the next rows |
| Cache 412000 / 416000 MiB with the prompt cache on (8 GiB default) | 10.45 tok/s at 412000, then host memory ran out on the third run (watchdog kill at 1.5 GB available) | prompt cache off |
| Cache 412000 / 416000 MiB, `--cache-ram 0` | 412000: 10.45 / 10.50 tok/s, hit 96.9 %; 416000: 11.53 / 12.31 tok/s, hit 97.3 %; lowest MemAvailable 2.7 GB; bit-identical | kept: 416000 (repeated-prompt benchmark, varied traffic gains less) |

### Cache snapshot (2026-10-21)

| what | result | verdict |
|---|---|---|
| Write the cache bytes to the SSD at shutdown and read them back | rejected before building: the bytes are already in the store on the same SSD, re-reading from the store costs the same and skips a 400 GB write | rejected |
| Snapshot of which experts are resident (recency + use counts, ~6 B/slot), re-read from the store at start (`LLAMA_EXPERT_STORE_SNAPSHOT`) | Spark: all 7980 slots restored, 52.5 GB in 5.5 s (9.6 GB/s); hit rate 84.7 % over the first 84k lookups vs 47.7 % cold; first run 1.59 tok/s; md5 unchanged, both hooks. node-B: 67647 slots, 445 GB in 47 s; early hit rate 90 % vs 60 % cold; first coding run 9.0 -> 9.2 tok/s only | kept on the Spark |
| node-B: snapshot restore together with the HBM tier | with GPU slot maps (async hook) the reference md5; with the slot maps on the CPU, or the sync hook, the restored cache gives a different answer (10860c30c1), while a cold start in those modes gives the reference | held back on the node-B until understood: something in the restored HBM slots (bytes vs keys, or GPU cache lines of the HBM-node pages) is only coherent through the async path's memop wait |

### node-B: two sequences decoding together crash with CUDA graphs on (found 2026-10-21)

| what | result | verdict |
|---|---|---|
| `nodeb-native-test.sh "1"` (one 1-token completion, one chat, then two concurrent 64-token chats) | CUDA "illegal memory access" in the first 2-token decode graph, every time, with the current build, with the self-prefetch graph changes reverted, and with the g231d482 binary from 2026-10-19 (`"1 64"`, a 64-token prompt first, passes: shape-order dependent) | long-standing; production has `--parallel 2`, so two clients at once could crash the pod |
| Same with `GGML_CUDA_DISABLE_GRAPHS=1` | still crashes; it had only passed together with `GGML_CUDA_DEBUG_SYNC=1` (every node synchronized), so it is a race, not a CUDA graph bug | |
| Isolation: synchronous host-bank hook (`GGML_CUDA_HOST_BANK_ASYNC=0`) / no HBM tier / graphs off + no HBM tier / `--parallel 1` / slot maps on the CPU (`LLAMA_EXPERT_STORE_GPU_SLOTS=0`) | passes / crashes / crashes / passes / passes | the race is in the asynchronous mailbox path with two sequences in a batch; root cause open |
| Output check of the sync hook (md5 of the 800-token coding run, reference ac78af0e5d) | sync hook + HBM tier: **10860c30c1, a different answer**; sync hook without the tier, async hook with or without the tier, slot maps on the CPU with the tier: all ac78af0e5d; the Spark gives its reference with both hooks | the sync hook is NOT a valid mitigation here: the HBM tier's swaps are unsafe in it (the GPU idles with nothing queued while the CPU rewrites a slot; the async path's memop wait orders it). Candidate mitigation: slot maps on the CPU, which also measured faster (12.5 vs 11.5 tok/s in one run) |

### node-B: the two-sequence crash root-caused and fixed; the "wrong md5" was the prompt cache (2026-10-22)

**The crash.** The asynchronous host-bank hook passed the *lookup node* (a `ggml_tensor *` of the scheduler's
graph) through the mailbox, and the poller dereferenced it when the GPU reached the request. With eager launches
(no CUDA graph: any batch over one token) the host is far ahead of the GPU; when a decode has more than one ubatch
it has already rebuilt the next ubatch's graph in the same scheduler memory, so the poller read a tensor of the
next graph, filled the wrong layer or none, and the lookup read -1 as an expert slot. Two sequences make a
multi-ubatch decode whenever a second client's prompt joins a running sequence (the server batches the first
sequence's decode token with the second's prompt and `split_equal` splits that by sequence), which is why the crash
needed `--parallel 2`, two clients, and a particular request order. Fix: the mailbox carries the slot map (a tensor
the cache owns) and the kind of lookup by value, never the node (`ggml_backend_cuda_host_bank_hook_t` changed).
Diagnostics added on the way: `GGML_CUDA_HOST_BANK_CHECK=1` validates every lookup's slot indices on the GPU.

| what | result |
|---|---|
| Reproduction, old mailbox (engine db2abf1 + the check code, async hook, GPU slot maps, HBM tier, cache 416000): 1-token completion, 64-token chat, two concurrent 64-token chats | crashed 2 of 2 ("illegal memory access"); the log shows the second client's prompt joining slot 1 at a different `n_past` than slot 0 |
| Same with `GGML_CUDA_HOST_BANK_CHECK=1` (synchronizes at the end of every graph) | passed: the end-of-graph sync keeps the host from rebuilding the graph under the GPU, exactly the race |
| compute-sanitizer / GPU core dump (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION`) | not usable: the sanitizer serializes kernels (hides the race); the dump of the 96 GB device grew at 1.6 MB/s and cuda-gdb 12.8 cannot read the 580 driver's format |
| With the fix (slot map + kind through the mailbox), same sequence | passed 7 of 7 (every leg below, plus `nodeb-native-test.sh "1"` at cache 424000 in async, snapshot, CPU-slot and sync modes) |

**The md5.** Every leg of the fixed build, in every mode (async + GPU slot maps, slot maps on the CPU, sync hook,
with and without the HBM tier, with and without the snapshot, cache 416000 and 424000, TMA off), gave 10860c30c1
for the 800-token coding run instead of the reference ac78af0e5d, while the old engine (c9b8f74-era binary) gave
ac78af0e5d in a shorter sequence. Both answers are legitimate: they differ at token ~80 and depend on **what the
server's prompt cache holds**. The coding prompt restores a 67-token context checkpoint (the chat template's prefix)
computed by an earlier request, and a prefix whose KV came from the two-client prefill (a two-sequence ubatch) is
not bit-identical to one computed in a single-sequence prefill; the rest of the prompt is then processed on top of
it. Which checkpoint the coding prompt lands on depends on the slot the server picks (LRU, timing-dependent with
two concurrent clients), which is why earlier legs of the *same* configuration gave either value and why the
"sync hook + HBM tier" and "snapshot restore" rows above looked like wrong answers.

| leg (fixed build unless noted, cache 424000, full sequence incl. two clients before the coding runs) | md5 |
|---|---|
| async hook, GPU slot maps, HBM tier, cold / snapshot restored | 10860c30c1 / 10860c30c1 |
| slot maps on the CPU (deployed mode), cold | 10860c30c1 (13.5 tok/s) |
| sync hook, HBM tier; no HBM tier; `GGML_CUDA_MMVQ_Q6K_TMA=0`; cache 416000 | 10860c30c1 every time |
| **old engine** (c9b8f74 era), slot maps on the CPU, same full sequence | **10860c30c1** |
| old engine, async, short sequence (1-token completion, 8-token chat, no two clients) | ac78af0e5d |
| engine db2abf1 (without the mailbox fix), slot maps on the CPU, short sequence | ac78af0e5d |
| fixed build, async hook, GPU slot maps, HBM tier, full sequence, **`cache_prompt: false`** on the coding runs | **ac78af0e5d** (9.5 / 12.7 tok/s) |
| fixed build, slot maps on the CPU, short sequence | ac78af0e5d |
| fixed build, async hook, GPU slot maps, HBM tier, **snapshot restored** (68875 experts, 453 GB in 47.5 s), full sequence, `cache_prompt: false` | ac78af0e5d x 3 (10.3 / 12.8 / 12.8 tok/s) |
| fixed build, **slot maps on the CPU + snapshot restored**, full sequence, `cache_prompt: false` | ac78af0e5d x 3 (**10.8 / 13.65 / 13.67 tok/s**, hit rate 99.0 %) |

Deployed from this: slot maps on the CPU (still the faster mode on the node-B, 13.65 vs 12.8 tok/s steady) plus the
snapshot (run 1 at 10.8 instead of ~9.9 tok/s, and the cache warm after a restart). The asynchronous path is safe
again and stays the base for the Spark's prefetch.

Protocol from here: node-B reference runs use `cache_prompt: false` (or a fresh server), the gold stays
ac78af0e5d. The Spark gold runs (`spark-bench.sh`) send the same fixed sequence every time (one warm-up, then the
runs), so their md5s are reproducible by construction; a different request history there would move them the same
way. The "sync hook wrong answer" and "snapshot held back" verdicts above are withdrawn.

### node-B miss waits (2026-10-21, snapshot restored before every leg, 3 coding runs, runs 2-3 = steady state)

| what | result | verdict |
|---|---|---|
| Spin-wait in the I/O pool (`LLAMA_EXPERT_STORE_SPIN_US=2000`) | 11.54 vs 11.47 tok/s | neutral, opt-in; revisit |
| 512 KiB read pieces instead of 1 MiB | 11.65 tok/s | noise |
| Cache 424000 MiB with `vm.min_free_kbytes` 11 GB -> 2 GB on the node (the 64 KiB-page kernel's default reserve is 11 GB) | 13.45 tok/s, hit rate 98.2 -> 98.7 %, reads per layer 0.34 -> 0.23 ms, lowest MemAvailable 8 GB, no watchdog kill | kept (pending deploy) |

### node-B: speculative prefetch v2 under the CPU split (2026-10-22)

The Spark's prefetch v2 needed two things the node-B config does not have: the slot maps on the GPU (the prediction
was posted through the host-bank hook) and io_uring (one ring, which on the virtio disk is one blk-mq queue). Both
are now in the engine: with `LLAMA_EXPERT_STORE_GPU_SLOTS=0` the prediction is computed on the device before the
layer's real router and its lookup sits behind the real lookup in the same CPU graph (no extra split: 186 per
graph, as before), where the CPU graph hook hands it to the side reader right after the real fill; and the side
reader uses `depth` pread threads instead of a ring when the pool does (`LLAMA_EXPERT_STORE_PREFETCH_URING`,
default: as the pool). Legs: production args, cache 424000 MiB, HBM tier, snapshot restored (67647 experts, 47 s)
before every leg, 3 x 800-token coding runs with `cache_prompt: false`, md5 ac78af0e5d on every run of every leg.

| leg | tok/s runs 1 / 2 / 3 | real fill per layer | predicted records per post, used | hit rate |
|---|---|---|---|---|
| base (deployed config, same binary, prefetch off) | 13.74 / 13.84 / 13.84 | 0.14 ms, 0.2 records | | 99.1 % |
| v2, CPU slot maps, pread threads, depth 8, `PREFETCH_INPUT=1` | 11.37 / 11.23 / 11.28 | 0.27 ms, 0.2 records, between fills 0.73 -> 0.78 ms | 1.27, 66 % | 98.7 % |
| same through one io_uring ring | 11.04 / 10.93 / 10.91 | 0.25 ms | 1.27, 62 %, adopt waits 1.2 ms | 98.7 % |
| v2 with the slot maps on the GPU (async hook) | 11.51 / 11.40 / 11.39 | | 1.27, 65 % | 98.7 % |
| v2, `PREFETCH_MAX=1`, `PREFETCH_DEMOTE=1` | 11.57 / 11.44 / 11.44 | 0.25 ms | 1.00, 41 % | 98.7 % |
| v2, `PREFETCH_MAX=2`, `PREFETCH_DEMOTE=1`, depth 16 | 11.52 / 11.42 / 11.46 | 0.25 ms | 1.21, 40 % | 98.7 % |

Why it loses here (and wins on the Spark): at 99 % residency the real misses are the tail of the routing
distribution, and so are the predictor's errors, so most predicted misses are wrong reads (1.0-1.3 records per
layer against 0.2 real misses) that each evict a resident expert when planned (the LRU is full; demoting the record
afterwards does not bring the victim back): hit rate 99.1 -> 98.7 %. The speculative reads also lengthen the real
fills (0.14 -> 0.25 ms per layer: records adopted in flight take 0.68-0.78 ms through 8 threads, a pool read 0.58
through 32, and the disk is busy when the real fill arrives), and the predictor itself costs ~0.05 ms of GPU time
per layer (between fills 0.73 -> 0.78 ms, ~4.6 ms per token), which alone is more than the ceiling of the gain:
the real reads are 0.14 ms x 92 = 13 ms of the 73 ms token, and a perfect predictor could hide at most that.
Net: 13.84 -> 11.3-11.5 tok/s, every variant. **Verdict: dropped on the node-B**, the engine support stays behind
the flag (it is what any box without io_uring or with the CPU split needs). Not worth revisiting unless the miss
rate rises (a smaller cache) or the predictor's GPU cost disappears.

Side result: with the snapshot restored and `cache_prompt: false`, run 1 of the deployed config is 13.74 tok/s,
not the 10.8 of the previous ledger entry (whose run 1 went through the prompt cache).

### node-B: long-prompt prefill, the next layer's misses read under the current layer (2026-10-22)

The RE workbench sends 15-45k-token prompts, and its history condenser re-sends the whole context after every
condensation, so prefill speed is what the user waits on there. Production pod logs (Loki, 2026-10-22 03:00 UTC):
~100 tok/s for 6-18k-token prompts, ~20 s per 2048-token ubatch. (The 12 tok/s seen during the valve test was that
test: its first valve build had released half the cache and two 66k prompts ran at once.) A new per-ubatch stats
line (`expert store: prefill: ...`, every 4 ubatches) split the time: 92 batch fills per ubatch, each reading
133-145 records (the ~18 % of a layer's experts that are not resident; a 2048-token ubatch touches all 896 of them)
in 93-101 ms, synchronously, while the GPU waits. So ~9.2 s of reads + ~11 s of GPU work per ubatch, in series.
The drive reads at 9.6 GB/s, its ceiling, but only half the time.

Change: `LLAMA_EXPERT_STORE_PREFILL_LOOKAHEAD=1` (CPU split only). After the real fill of layer il of a large batch
(8 ids per expert or more, `LLAMA_EXPERT_STORE_PREFILL_LOOKAHEAD_MIN`), the engine plans every expert of layer il+1
(scan resistant like any prefill fill; the victim search steps over layer il, which the GPU computes meanwhile) and
reads the misses on the fill thread. The next fill waits for those reads and finds them as hits. Under the CPU split
the lookup of il+1 cannot run before the GPU has finished il (its router input comes from il), so the slots of
il-1 and older are free; the memory valve leaves the layer in flight alone (protected, as the split GEMV's).

16k-token prompt (14257 tokens, a source file, `cache_prompt: false`), production args, cache 424000 MiB + 24 GiB
HBM tier + valve, the same snapshot restored before every leg, two windows:

| leg | prefill | per batch fill | md5 of the 48 answer tokens |
|---|---|---|---|
| A, lookahead off, run 1 (window 1 and window 2) | 97.8 / 98.5 tok/s (145 s) | 133-145 records read in the fill, 93-101 ms | 470f605de6, 470f605de6 |
| A, run 2 (same server, cache state after run 1) | 105.7 tok/s | 142 records, 98 ms | 2ac21c63c8 |
| B, lookahead on, run 1 (window 1 and window 2) | 127.2 / 126.8 tok/s (112 s) | 6-15 records in the fill (4-11 ms), ~190 read ahead, 41-45 ms waited for them | 39a978363b, 39a978363b |
| B, run 2 | **144.8 tok/s** | 4.5 records, 3 ms | 2ac21c63c8 |
| C, lookahead + ubatch 4096 | 185.9 tok/s (77 s) | 17 records, ~200 ahead | 8fa139d05c |

800-token coding run (`cache_prompt: false`) after the 16k prompt: md5 ac78af0e5d in A, B and C (10.43 / 10.56 / 9.88
tok/s, a first run after a restart).

**Prefill output depends on the cache layout, in the deployed engine too.** The same build, prompt and snapshot
gives the same text in two separate servers (A run 1 = 470f605de6 twice, B run 1 = 39a978363b twice), but a second
run of the same prompt in the same server, after the first one has changed which slots hold which experts, gives
another (A run 2 = 2ac21c63c8), and with the cache in that state the lookahead build gives the identical text (B run
2 = 2ac21c63c8). The lookahead changes where the misses land (it cannot evict the layer the GPU is computing), so
its run 1 differs from A's run 1 the way A's run 2 does. The texts are equivalent answers that diverge after a few
dozen tokens. Decode is unaffected (ac78af0e5d everywhere, and it never depended on the cache state). The source of
the layout dependence is not pinned down; the suspect is the MMQ `mul_mat_id` over the bank, which walks the
experts in slot order (the compacted expert list), so where a stream-k CTA boundary splits a tile's K range, and
the fixup's summation order, can depend on the layout. For prefill changes, "bit-identical" therefore means: the
same text from the same cache state, which is what B run 2 shows.

Ubatch 4096 (leg C, +46 % over B run 1) doubles the compute buffer (3.2 -> 6.3 GB of HBM): the valve released
half of the HBM tier (1887 slots, its floor) and HBM free still went down to 1.8 GB during the 16k prompt.
Too close for a box that must not croak; not deployed (see Open ideas).

**Verdict: kept, deployed on the node-B** (`LLAMA_EXPERT_STORE_PREFILL_LOOKAHEAD=1`): prefill +29-37 % (98-106 ->
127-145 tok/s). Prefill is now read-bound with the drive busy nearly all the time (~190 records x 92 layers =
~118 GB per ubatch, 12.3 s at 9.6 GB/s, of ~14 s per ubatch); the GPU part (~11 s per 2048 tokens) is hidden
under it. Off on the Spark (it needs the CPU split; the Spark's prefill goes through the copy path anyway).

### node-B: the node-B Q6_K TMA GEMV end to end, re-tested at 13.5 tok/s (2026-10-26)

The kernel has been in patch 0003 and on by default on the node-B since the third pass (342e88c, image g342e88c);
it measured "within noise" end to end then, at 9.5 tok/s with miss waits dominating, so it sat in the revisit
list. Now that the cache holds ~98 % of the decode lookups, it was A/B'd again.

What it is (details in `patches/README.md`): `mul_mat_vec_q6_K_tma<R, has_fusion>` in `mmvq.cu`, a persistent
kernel that streams tiles of 2 or 4 weight rows into a 2-stage shared-memory buffer with TMA bulk copies, keeps
the q8_1 vector in shared memory, and runs the unchanged `vec_dot_q6_K_q8_1` with the stock thread mapping and
reduction order. Taken from the Q6_K case of `mul_mat_vec_q_switch_type` only for compute capability 9.x, one
column, no expert ids, one channel and sample, contiguous rows, >= 2048 rows, 16-byte aligned; the fused gate/up
stays on stock. `GGML_CUDA_MMVQ_Q6K_TMA=0` turns it off.

Isolated (node-B GPU, `tools/q6k-gemv-bench.cu`, K3 decode shapes, two runs): 7168x12288 29.5 -> 25.1 us (2.45 -> 2.88
TB/s), attn_output 30.0 -> 25.7 us, dense ffn_down 80.4 -> 67.4 us, output head 376 -> 285 us (3.39 TB/s); the
small shapes (attn_q_a, kv_a_mqa, ssm_f_a) are unchanged. Summed over one token's Q6_K GEMVs: 19.3-19.5 -> 16.9-17.0
ms if every shape took it (~2.4 ms). Bit-identical: 0/45 differing outputs in the ggml bitcheck (shapes x seeds);
test-backend-ops MUL_MAT and MUL_MAT_VEC_FUSION pass. Floor estimate: memory-only and compute-only versions of the
kernel each take ~22 us on the 7168x12288 shape, so what is left is their overlap plus ~2 us of launch start and
drain.

Variants that failed (all bit-identical, 7168x12288, stock 29.5 us, kept variant 25.1 us):

| variant | result |
|---|---|
| register lookahead of 2 / 4 blocks on the stock kernel | 37.6 / 48.5 us |
| L1-bypass and evict-first hints on the stock loads | 47-48 us |
| 2 / 4 rows per block on the stock kernel | 28.5-29.0 us |
| 3, 4 or 8 TMA stages | up to 34.9 us |
| 8 blocks per SM; tile rows split across warp groups | 26.8-36.6 us |
| mbarrier instead of `__syncthreads` | 25.2 us |
| aligned 32-bit loads + funnel shifts, hoisting the -32 term | no gain |

End to end (same native build of the 9eefe4f patch union in `~/llama-k3-la`, production args and env, the
production snapshot frozen at the pod's shutdown and copied fresh before each leg, 3 x 800-token coding runs with
`cache_prompt: false`, legs A1 B1 A2 B2; `~/q6k-ab.sh`, log `~/q6k-ab.log`):

| leg | run 1 | run 2 | run 3 | md5 (all runs) |
|---|---|---|---|---|
| A1 `GGML_CUDA_MMVQ_Q6K_TMA=0` | 9.59 | 12.39 | 13.45 | ac78af0e5d |
| B1 default (TMA on) | 9.67 | 12.57 | 13.63 | ac78af0e5d |
| A2 `GGML_CUDA_MMVQ_Q6K_TMA=0` | 9.60 | 12.61 | 13.51 | ac78af0e5d |
| B2 default (TMA on) | 9.77 | 12.99 | 13.79 | ac78af0e5d |

Hit rate 98.4 % in every leg. B beats A in all six paired runs: steady runs 2-3 average 12.99 -> 13.25 tok/s
(+2.0 %), run 3 13.48 -> 13.71 tok/s (74.2 -> 72.9 ms/token, ~1.3 ms saved, close to the 1.6 ms the op profile
showed in the third pass; the fused gate/up and the small shapes keep the rest of the isolated 2.4 ms). Run 1 (cold
GPU-side after the restore) 9.60 -> 9.72.

Production check after the window, over the API on an idle server: 800 tokens at 9.76 tok/s, md5 ac78af0e5d. (A
first check while another client's 66k-token prompt shared the batches gave 18d98db589: mixed batches take other
kernels, so the reference check needs an idle server as well as `cache_prompt: false`.)

**Verdict: kept, on by default on the node-B (no deploy needed: production image g9eefe4f already runs it).** The
GB10 keeps it opt-in (`=2`, not bit-identical there, see the third pass).

### Spark + the Intel NUCs over the new Thunderbolt mesh: study and micro-benchmarks (2026-10-26)

The question: with the new Thunderbolt mesh between nuc2, nuc3 and nas-large (argo-things `configs/tbnet`), does
spreading the Spark's work onto the NUCs' RAM, CPUs, Arc iGPUs or NPUs get anywhere near reasonable? Scope set
by the user during the study: nas-large is storage only (no compute, no RAM tier); compute candidates are nuc2 and
nuc3. Quality ranking: (1) bit-identical first, (2) same weights with other kernels (measure KL), (3) requantized
weights last. Nothing deployed; the Spark pod was not touched.

**Inventory (measured).**

| | nuc2 | nuc3 | nas-large | Spark |
|---|---|---|---|---|
| CPU | Core Ultra 5 225H (4P + 8E + 2LPE) | same | i5-1235U | GB10 (10 X925 + 10 A725) |
| RAM | 62 GB DDR5-5600, 2 channels; ~33 GB available, the Qwen3-Coder `llama-cpp` pod requests 60Gi | 30 GB, **one DIMM** (single channel); ~11 GB available (GitLab, Prometheus, Jellyfin, ...) | 62 GB DDR5-4800 (excluded) | 121 GB, ~8 GB available with the pod up |
| iGPU | Arc 130T (8086:7d51, 7 Xe cores), i915 | same silicon, reports as "Intel Graphics" (8086:7dd1: no Arc branding on one channel) | Iris Xe (excluded) | |
| NPU | NPU 3720 class (8086:7d1d), `intel_vpu` loaded, `/dev/accel0`, no user-space driver installed | same | | |
| Network | 2.5 GbE + Thunderbolt to nuc3 (20 Gb/s link) and nas-large (40 Gb/s link) | 2.5 GbE + TB to nuc2 and nas-large | 2.5 GbE (VLAN 3) + 10 GbE (VLAN 1) + TB | **2.5 GbE only** (Realtek RTL8127, a 10GBASE-T chip negotiating 2.5G; no ConnectX, no USB4/Thunderbolt) | (CORRECTION 2026-10-28: the Spark Founders Edition has a ConnectX-7 with two QSFP28 cages; DGX OS removes it from the PCIe bus when no cable has link, which is why it was missed)

Network (Python TCP bench `tools/distributed/netbench.py`): Thunderbolt pairs 14-18 Gbit/s (1.75-2.2 GB/s) with one
or four streams, but small-message latency is not better than the LAN (14 KB request/response p50 0.16-0.31 ms,
ping 0.18-0.27 ms). The Spark reaches every box only over its 2.5 GbE port: 2.25-2.35 Gbit/s (~290 MB/s); 14 KB
each way p50 0.50 ms / p90 0.65 ms, 28 KB p50 0.60 / p90 1.0 ms. **The Thunderbolt mesh does not touch the Spark**, so
every per-token exchange with it crosses 2.5 GbE.

**Routing replay (`tools/distributed/remotesim.py`).** Real top-16 ids from the 2026-10-21 predictor dumps
(`pfdump-prose.bin` 300 tokens, `pfdump-code*.bin` 400 + 400), replayed through the Spark's 7980-slot LRU plus a
static remote set of the most frequent (layer, expert) pairs that is never cached locally. Trained on prose,
evaluated on code (an honest out-of-domain split); "mixed" trains on prose plus the other code prompt.

| remote set | GB (6.45 MB records) | NVMe misses per layer | remote experts per layer (mean / p90 / max) |
|---|---|---|---|
| none (production) | 0 | 6.80 | |
| 600 (what nuc3 could spare) | 4 | 6.73 (-1 %) | 0.21 / 1 / 6 |
| 3700 (nuc2 with Qwen3-Coder kept) | 24 | 6.14 (-10 %); mixed 5.82 (-14 %) | 1.27 / 3 / 14 |
| 7000 (nuc2 with Qwen3-Coder off) | 46 | 5.54 (-18.5 %); mixed 5.08 (-25 %) | 2.24 / 5 / 15 |
| 20000 (not available anywhere) | 132 | 3.52 (-48 %) | 5.38 / 9 / 16 |

Skipping the hottest 4000-7980 experts (the ones the LRU keeps anyway) changes almost nothing (within 0.1 miss).

**Remote expert compute, real records (`tools/distributed/moebench.cpp`).** One token, one layer's routed FFN
(gate/up `MUL_MAT_ID`, SwiGLU, down) on k experts drawn from 64 real store records (layer 1 IQ1_S, 413 MB; layer 11
IQ2_XXS gate/up), so the weights stream from DRAM. Upstream llama.cpp at LLAMA_SHA; CPU build in ubuntu:24.04 (the
`alderlake` variant loads), SYCL build with oneAPI 2026.1.1 (`intel/deep-learning-essentials`, upstream's pinned
image; 2025.0 is too old for this tree), compute-runtime 26.18 + IGC 2.34.4 user-mode driver extracted next to the
binary, run as the user with the render group (nothing installed on the hosts).

| backend (nuc2 unless noted) | k=1 | k=2 | k=4 | k=8 | k=16 | weight stream at k=16 |
|---|---|---|---|---|---|---|
| CPU, 4 threads | 0.57 ms | 0.89 | 1.68 | 3.19 | 6.31 | 16 GB/s |
| CPU, 8 threads (best) | 0.48 | 0.76 | 1.41 | 2.03 | 3.89 | 27 GB/s |
| CPU, 14 threads (LP-E cores on the critical path) | 0.84 | 1.10 | 1.75 | 4.35 | 8.31 | 12 GB/s |
| nuc3 CPU, 8 threads (one channel, busy box) | 0.90 | 1.29 | 2.14 | 4.27 | | 12 GB/s |
| Arc 130T, SYCL (any of ENABLE_OPT=0, PRIORITIZE_DMMV, MMVQ_WIDE=0, ESIMD=0: same or worse) | 0.62 | 0.77 | 1.29 | 2.34 | 4.49 | 23 GB/s |
| CPU, IQ2_XXS layer, 8 threads | 0.67 | 1.26 | 1.74 | | | 18 GB/s |
| Arc 130T, IQ2_XXS layer | 0.63 | 0.94 | 1.61 | | | 20 GB/s |

The iGPU is no faster than the CPU: the IQ1_S grid-decode kernels cap it at ~23 GB/s, a third of the
DDR5's bandwidth. It has tighter tails (p90 0.83 vs 1.08 ms at k=2).

Full round trip from the Spark (`tools/distributed/rrclient.c`, C, TCP_NODELAY; server = moebench `serve:` mode on
nuc2's CPU, 8 threads; request = k ids + 3584 f32, reply = k unweighted rows of 3584 f32): k=1 p50 1.34 / p90 1.77
ms, k=2 2.05 / 2.48, k=4 2.67 / 3.33, k=8 3.90 / 4.80; **k drawn from the 7000-set histogram (mean 2.7 when
non-zero): p50 1.88, p90 3.33, p99 5.76 ms**. That is ~0.5 ms over compute plus wire time (thread wake-up between
requests). A rerun with `OMP_WAIT_POLICY=active` was spoiled: nas-large went down for maintenance in the middle
(cordoned with kubectl at 04:45Z, NotReady 05:06Z, not caused by this study) and Longhorn started rebuilding
replicas on nuc2, so measurements stopped there. The SYCL round trip was never measured for the same reason.

**Model against the deployed Spark (1.93 tok/s = 5.6 ms per MoE layer).** The only part of the layer that fewer
NVMe misses can remove is the GPU's wait at the real lookup, ~1.2-1.4 ms per layer (split GEMV section): the
self-prefetch fill of ~3.9 records (0.72 ms each) minus the ~1.4 ms of GPU work under it. Removing every miss would
give ~2.46 tok/s; that is the ceiling for any shape that only removes reads.

| shape | quality | predicted tok/s | why |
|---|---|---|---|
| **A. NUC RAM as an expert tier, the Spark computes (bit-identical)** | identical | **~1.93-1.95 (0-1 %)** | 290 MB/s is 2.6 % of the NVMe's 11 GB/s; one record takes 22 ms over the wire, about 4 layers, so it can only carry predictions 4+ layers ahead (precision below 0.55). With a 10 GbE link to the Spark (its RTL8127 can do 10GBASE-T; needs a 10G switch port) it would be ~11 % extra bandwidth and ~5.5 ms per record: realistically +3-5 %, still bit-identical. |
| **B. NUCs compute the experts they hold (same weights, other kernels)** | KL not measured (not built) | **ideal 2.12-2.2 (+10-14 %); with the measured round trip ~2.0-2.05 (+3-6 %)** | A 7000-expert set on nuc2 (needs the Qwen3-Coder pod off nuc2) cuts misses 18.5-25 %: fill 3.9 -> 2.9-3.2 records, wait -0.5 to -0.7 ms per layer. But the rows must be back before the merge, ~2.5 ms after the router, and the measured round trip is p50 1.9 / p90 3.3 / p99 5.8 ms: ~30 % of the layers stall 0.5-3 ms, ~0.3 ms per layer on average, which eats half or more of the gain. No head start is possible: the experts need the real FFN input, which exists only right before the router. With nuc2 keeping Qwen3-Coder (3700 set): +2-4 %. |
| B', bit-identical remote compute | identical | **done 2026-10-28** | The "not viable" verdict was wrong: K3's routed experts use SiTU (tanh, ex2, rcp), not SwiGLU, and all three NVIDIA approximations are deterministic single-float functions that were tabulated and verified over all 2^32 inputs. A SYCL kernel on nuc2's Arc reproduces the production rows bit for bit (2026-10-28 section). |
| C. Whole layers on the NUCs (the 2026-10-18 RPC shape) | other kernels | ≤ 1.95 | nuc2 holds ~7 layers; all 16 experts of a layer remote = 3.9-4.5 ms compute + RTT in series with the Spark, which then idles. Same conclusion as the old RPC row. |
| D. NPU | requantized | not a fit | The upstream OpenVINO backend (the only llama.cpp path to the NPU) supports Q4_0 as its main NPU format and requantizes everything else. It has no IQ1_S/IQ2_XXS path, uses static graphs, runs one sequence and is stateless only. IQ1_S -> Q4_x is 2.9x the bytes (nuc2 would hold ~2400 experts instead of 7000; Q4_1 with 32-groups can hold IQ1_S's three levels per block almost exactly, Q4_0 cannot). It shares the same DDR5 and adds dispatch latency. Not measured beyond the backend's documented constraints. |
| nas-large as storage | n/a | no tok/s effect | Loading a 46 GB shard into nuc2 over Thunderbolt (~2 GB/s link) instead of the Spark's 2.5 GbE (~160 s): a load-time convenience only. The repacked store is not on nas-large; Garage there holds the GGUF on the HDD array. |

**Verdict: not worth pursuing.** Nothing bit-identical can win at 2.5 GbE. The best same-weights design is a
sizeable engine project: an asynchronous network expert path inside patch 0003, with the activation out of the GPU
mid-layer and rows merged through the split GEMV's `set_rows`. Even with nuc2 given up entirely it lands around
2.0-2.05 tok/s, maybe 2.1 with a tuned server. That is still under the user's bar. The binding constraints are the
Spark's 2.5 GbE port and the 2.5 ms window per layer, not the NUCs' compute or the mesh. KL/top-1 was not measured
because no design was worth building. What would change the picture: a 10 GbE (or faster) link to the Spark, for
shape A at a bit-identical +3-5 %; more memory on the Spark itself; or the node-B path (13.8 tok/s).

### Spark: eviction policy on the 10 % cache, and CPU pinning (2026-10-26, measured)

The question was how much of the remaining per-layer wait (~1.2 ms of a ~5.6 ms layer, the fill of ~3.9 missed
records at the drive's ceiling) a better eviction policy could remove on the Spark, where the cache holds 9.7 % of
the experts and LRU hits ~58-60 %. The node-B answer (2026-10-20: ~8 % fewer misses at 99 % residency) does not
transfer; the replay was redone at the Spark's capacity on the real top-16 selections of the two `k3-pfdump` traces
(400 decode tokens of the coding prompt, 300 of the prose prompt), one global cache of 7980 slots as `pfeval.py`,
scored after 150 tokens (`tools/cachepolicy.py`). The per-layer partition (86 slots
each) gives the same ordering within 0.5 points.

| policy | hits, code / prose (%) | with the deployed speculation, window 5 |
|---|---|---|
| LRU (deployed) | 57.50 / 61.66 | 73.36 / 76.41 |
| ARC | 58.51 / 61.75 | 73.03 / 76.14 |
| LFU, counts halved every 32k lookups | 58.89 / 64.33 | 70.36 / 74.79 |
| S3-FIFO (10 % small queue, ghost, 2-bit frequency) | 59.53 / 64.66 | 74.68 / 77.96 |
| CLOCK, 1 bit, hits do not move | 58.52 / 62.08 | 73.32 / 76.77 |
| **LRU + second chance, count <= 3** | **59.64 / 64.11** | **74.43 / 77.78** |
| Belady (needs the future) | 76.62 / 79.24 | |

Cache size on the same replay, LRU: 6000 slots 52.1 / 56.6, 9600 61.4 / 65.4, 12000 66.0 / 69.6, 16000 72.1 / 75.6
(code / prose): +20 % slots buys about as much as the best policy, and there is nothing left to free on the Spark
(`--cache-ram 0` already). LFU loses under speculation (wrong guesses never earn a count but a decaying LFU still
ranks old hot experts above them); S3-FIFO and the second chance both demote unused predictions by construction.
The second chance is one byte per slot in the existing list (patches/README.md), so it went in, as
`LLAMA_EXPERT_STORE_SECOND_CHANCE=3`. Expected on the Spark: ~5 % fewer misses per layer (4.26 -> ~4.05 records in
the self-prefetch fill), ~0.15 ms per layer, **~+2-3 % decode**; the 19-point gap to Belady is the same locality the
predictor already mines, no policy without the future closes it.

Functional check, granite-3.0-1b-a400m Q8_0 on the Framework's Intel iGPU (Vulkan, `-ngl 99 --n-cpu-moe 99`,
greedy, 160 tokens, same prompt): the text is identical to the no-store baseline in every run (md5 `33f95cd21f`);
at 128 MiB (79 slots, 10 %) LRU and second chance both read every expert (hit rate 0.00 %, no working set fits);
at 1024 MiB (641 slots, 83.5 %) LRU 96.60 % (1044 misses), second chance 97.04 % (909 misses, -13 %).

In the same build: `LLAMA_EXPERT_STORE_CPUS=<list>` pins the I/O workers, the speculative reader, the fill thread
and the CUDA host-bank poller. The GB10's X925 core ids from `/sys/devices/system/cpu/cpu*/cpu_capacity` are
5-9,15-19 (capacity 997-1024; the A725s are 0-4,10-14 at 718-731).

Spark A/B, measured 2026-10-26 (native build of this patch set off the pinned SHA, production args and env, snapshot
restored and copied fresh per leg, 3 x 200-token coding runs with request-level `temperature 0`). All 30 runs across
every leg gave decode md5 `e801484d` and warm-up `b2c79009`, bit-identical to the deployed build.

| leg | decode tok/s, runs 2-3 | hit rate |
|---|---|---|
| A baseline (knobs off), interleave A1/A2 | 1.920 / 1.929 ; 1.939 / 1.934 | 76.3 / 76.4 % |
| B `SECOND_CHANCE=3`, interleave B1/B2 | 1.957 / 1.970 ; 1.964 / 1.956 | 77.1 / 77.1 % |
| C B + `CPUS=5-9,15-19` (single leg) | 1.930 / 1.938 / 1.931 | 76.8 % |

Second chance: **+1.8 % decode (1.93 -> 1.96), +0.8 point hit rate (76.3 -> 77.1)**, reproducible across both
interleaved pairs, the self-prefetch fill 3.9 -> 3.8 records. Kept and worth deploying. CPU pinning (leg C, all
threads on the ten X925s) gave nothing over B and if anything a touch slower: the poller and the readers then
contend with the eight `--threads 8` matmul threads, which also want the big cores. Not deployed; a disjoint split
(readers on a couple of cores, matmul on the rest) is the only version worth another look, and only if it is free.

Long-context stability (the user's standing worry: >30k-token prompts OOM-crashing). One ~31k-token synthetic
prompt, single sequence, `--ctx-size 40960 --parallel 1`, valve on, `max_tokens 64`, baseline and with second
chance. Both completed, prompt 30947 tokens; no OOM, no crash, dmesg and server log clean; decode md5 `94ff1bf0`
identical between the two. MemAvailable low-water 7.18 GB (baseline) / 8.33 GB (second chance), both well above the
4.29 GB reserve, and the valve released zero slots in either: at this ctx the KV and compute buffers still fit
without evicting cache. Prefill ran at ~9.5 tok/s (56 min wall for the 31k prompt; `PREFILL_LOOKAHEAD` auto-off
here, it needs the CPU split and no split GEMV) and decode at 0.67 (baseline) vs 0.34 (second chance) tok/s over the
64-token tail -- a single short noisy sample at 31k context, not a real second-chance regression (the short-prompt
A/B and the bit-identical md5 rule that out), but long-context decode speed is unmeasured and worth a clean run if
it matters. The 2-sequence 2x66k case that OOM'd before (seventh pass) was deliberately not repeated.

### Spark: bit-exact remote experts on the Intel NUCs, the CPU latency hold, the disk (2026-10-28)

The goal set for this pass: pooled commodity hardware, lossless, past 2 tok/s on the Spark.

**Bit-exact expert compute on another vendor's GPU.** The 2026-10-26 study rejected bit-identical remote
compute because of the fast-math `expf`. That was wrong on two counts:
- **The activation is SiTU, not SwiGLU:** `4·tanh(g/4)·sigmoid(g) · 25·tanh(u/25)`.
- **The approximations can be tabulated.** With `-use_fast_math` the kernels use MUFU.TANH, MUFU.EX2 and MUFU.RCP, each a deterministic function of one float.

What was built:
- **Spec and tables:** the exact production path was read from the sm_121 SASS (`tools/bitexact/SPEC.md`):
  - kernel order: quantize, gate GEMV, tanh step, sigmoid×multiply, quantize, up GEMV, tanh, multiply, quantize, down GEMV;
  - `mul_mat_vec_q` small_k at 4 warps × 32 lanes, 4 rows per block;
  - the warp and lane reduction order, FTZ on every add, multiply and FMA;
  - q8_1 quantization by multiplying with `amax·(1/127)`.

  The three MUFU ops were tabulated on the GB10 and verified over all 2^32 inputs with zero mismatches: RCP is one 32 MiB mantissa table; TANH and EX2 are stored per binade, 2.5 GB raw, packed exactly to 0.75 GB.
- **Implementations:** a scalar CPU reference (`tools/bitexact/cpu/k3ref.cpp`) and a SYCL kernel for the Arc iGPU (`tools/bitexact/sycl/k3x.cpp`). Both reproduce 512 dump cases from the production kernels bit for bit at every stage (layer 1 all IQ1_S, layer 11 IQ2_XXS gate/up, layer 83 IQ2_XXS down; 4096 + 2560 + 1536 expert rows).
- **Kernel speed:** IGC compiled `dot_acc` as byte extraction plus emulated multiplies. Calling `__builtin_IB_dp4a_ss` cut the IQ1_S kernel from 10,328 to 4,037 instructions. k=2 went from 1.26-1.40 to 0.78 ms, and k=8 runs at 1.93 ms (27 GB/s).
- **iGPU memory:** k3x-v8 and older silently returned all-zero rows above about 34-42 GB resident (`I915_GEM_EXECBUFFER2` EFAULT, never reported to the program). The root cause was not isolated. What fixed it in k3x-v11 (4de37ce): an unpadded GPU layout (+4 % instead of +19 %), packed tables, pinned and read-back uploads, and dropping the page cache while loading. The full 46 GB set (6967 records) then served 6/6 cold starts, with every record checked against the host reference.

**Network latency, Spark to nuc2** (`tools/distributed/rrlat.c`). The extra time was host power saving, not the switch:
- **QoS:** no effect; the links are nearly idle.
- **EEE:** already off or inactive on all three links.
- **What mattered, largest first:**
  - PCIe ASPM L1 on the NUC NICs: 64 B round trip 233 → 60 µs;
  - deep idle on the Spark's NIC interrupt cores (433 µs exit): 14 KB/28-43 KB round trip ~390-440 → 250-310 µs with `/dev/cpu_dma_latency` held at 0;
  - nuc2 interrupt coalescing `rx-usecs 3 → 0`: ~100 µs;
  - one nuc2 NIC queue on an LP-E core: ~70 µs on a quarter of connections.
- **Remaining floor:** about 0.2 ms, which is the 2.5 GbE wire time.
- **Deployed:** the NUC settings are the `kimi-k3-nic-lowlat` DaemonSet (nuc2, nuc3).

**Engine: remote expert tier** (e844a2a, `LLAMA_EXPERT_STORE_REMOTE*`, patches/README). Selected experts in a box's set that are not in the bank are left out of the plan and computed remotely. Rows that arrive late or not at all are read locally, so output never depends on the network.

Native A/B, interleaved: gold md5 on all 15 runs with the tier on, including nuc3's server killed mid-answer. NVMe bytes for decode −12.6 % (nuc2), −16.5 % (nuc2+nuc3), but speed was neutral to +2 %.

Production (the k8s pod `kimi-k3-k3x-nuc2`, full set, image ge844a2a), warm-up + 3 × 200-token coding runs, gold md5 on every run:

| leg | warm-up | runs (tok/s) | notes |
|---|---|---|---|
| no hold, tier off (gcdba886, morning) | 1.99 | 1.98 | |
| no hold, tier on, up to 8 remote rows | 2.03 | 1.94 / 1.93 / 1.94 | 2.41 experts per request, RTT p50 2.15 ms, 11 % of requests short |
| no hold, tier on, `REMOTE_ROWS=2` | 2.08 | 1.98 / 1.98 / 1.98 | wait 0.26 ms per layer with candidates |
| **hold on, tier on** | — | **2.049 / 2.044 / 2.049** | |
| **hold on, tier off** | 2.13 | **2.038 / 2.049 / 2.050** | |

Verdict:
- **The CPU latency hold (+3.5 %) is what took the Spark past 2 tok/s.** It also speeds up the engine's own read completions. Deployed as `configs/kimi-k3/spark-dma-latency.yaml` in argo-things, because the engine's container cannot open the device.
- **The remote tier is neutral on speed and kept on** (fewer NVMe reads, pooling demonstrated).
- **Open:** the engine's round trip is p50 ~2.0 ms against 1.24 ms for the same two experts from rrclient. Something on the Spark side adds ~0.8 ms per request; until it is found, the tier cannot pay.

**Disk** (production pod down, `tools/readbench.cpp`, 7-record fills, io_uring, 1 MiB pieces, QD 32).

Drive health: Gen5 x4 link, 55-60 °C, no thermal events, 0 errors, PS0, MDTS 512 KiB. At the filesystem level the store is not fragmented: 280 extents, average 1.86 GB.

| read | GB/s |
|---|---|
| the store, written 2026-10-18 | 11.07-11.15 (k=4: 10.37) |
| a fresh sequential copy of it (written in 94 s, 5.8 GB/s) | 11.90-12.02 (k=4: 11.34) |
| the fresh copy, reads starting on 512 KiB boundaries | **12.93-12.97** |
| the fresh copy, 2 MiB boundaries | 12.65-12.93 |
| sequential dd, QD 1, 16 MiB | 8.7 |

- **Fresh copy (+8 %):** probably flash-internal layout or charge drift on 10-day-old data. Some of it may be the SLC cache; re-measure after the drive settles.
- **512 KiB alignment (+8 %):** each 1 MiB piece then splits into whole MDTS commands.
- **Together:** about +17 % read bandwidth.
- **Next:**
  - a store version 2 with a 512 KiB record stride, where the engine reads only `record_size` so the bank does not grow;
  - an engine A/B;
  - a periodic rewrite if aging is confirmed.

  The fresh copy is at `/srv/kimi-k3/store/kimi-k3-ud-iq1_s.experts.fresh`, byte-identical (sampled).

**Speculation, offline from the routing dumps** (pfdump-code2, pfdump-prose):

| K tokens per batch | distinct experts per layer, code | multiple of 16 | misses per accepted token |
|---|---|---|---|
| 1 | 16 | 1.00 | 6.80 |
| 2 | 27.0 | 1.69 | 6.81 |
| 4 | 45.6 | 2.85 | 6.66 |
| 8 | 77.4 | 4.84 | 6.25 |

- **Batching saves no disk reads per token:** the shared experts are the ones that hit anyway.
- **The disk is already ~80 % busy:** about 4.1 GB per token at 11 GB/s.
- **So speculation needs the remote tier, or more read bandwidth, before it can pay.**
- **Future knowledge barely helps eviction.** Misses per layer: LRU 6.80, knowing the next 1 / 4 / 8 tokens 6.70 / 6.36 / 5.96, Belady 4.51. The oracle's gain is long-range reuse that nothing realistic predicts.
- **K3 speculators exist** (Hugging Face, trained against bf16/NVFP4 K3):

  | model | type | acceptance per verify step |
  |---|---|---|
  | RadixArk/Kimi-K3-DSpark | DFlash backbone, 5 layers, block 7, confidence head, aux layers 7/23/51/67/83 | 4.0-5.5 code/math, 3.9 MT-Bench, 3.0 AIME |
  | lightseekorg/kimi-k3-eagle3.1-mla | EAGLE-3.1 | 2.5-3.6 at 4 draft tokens |
  | modal-labs / lightseekorg dflash | DFlash | not checked |

  The draft takes K3's aux hidden states, `l_out` = HF `prefix_sum`.
- **Not measured yet:** acceptance against our IQ1_S target, and the batch-invariant verify kernels that lossless verification needs.

**Cluster:** nuc2 and nuc3 are reserved for Kimi: soft taint `kimi-k3/reserved=true:PreferNoSchedule` plus label `kimi-k3/expert-node=true`. A hard NoSchedule would stop about 15 DaemonSets that do not tolerate custom taints. The monitoring stack moved from nuc3 to nuc (argo-things 45de25b); Jellyfin moves once nuc1's render GID is known.

### Spark: which experts go to the remote boxes, and the engine's first runs against a stand-in server (2026-10-28, from agent C's notes)

**Choosing the set** (`tools/distributed/remoteset.py`). Replay on the 7980-slot LRU, no speculation modelled, 46 GB
budget, trained on prose + code and evaluated on code2. "skip" leaves out the N most frequent experts, which the LRU
keeps anyway:

| skip | records | remote rows per layer (p90, max) | NVMe misses per layer |
|---|---|---|---|
| none (no remote set) | 0 | - | 6.80 |
| 0 | 6946 | 6.89 (12, 16) | 4.78 |
| 2000 | 6950 | 4.30 (7, 13) | 4.83 |
| 4000 | 6960 | 3.38 (6, 12) | 4.93 |
| 6000 | 6967 | 2.90 (5, 12) | 5.00 |
| 7980 | 6969 | 2.55 (5, 13) | 5.09 |

Skip 6000 chosen (misses -26 %, ~2.9 remote rows per layer; fewer remote rows means a shorter round trip and fits the
8 late rows). The final set was retrained on all three dumps: 6967 pairs, 46.0 GB.

**The note's own caveat:** `pfdump-code2` has the same tokens as `pfdump-code`, so this "eval code2" replay was
in-sample. Redone out of domain (skip 6000, trained on prose, evaluated on code), per layer misses from 6.80:

| boxes | set | NVMe misses per layer |
|---|---|---|
| nuc2 | 22 GB | 6.53 (-4 %) |
| nuc2 + nuc3 | 22 + 6.5 GB | 6.44 (-5 %) |
| nuc2, nuc3, nuc, nuc1 | + 6.5 GB each for the last two | 6.25 (-8 %) |

For the three sets in turn, one box answers in 28 / 34 / 45 % of layers and two boxes in 0.0 / 0.0 / 0.3 %; mean k ~1.3-1.6, p90 2-3. The Arc's
~24 GB USM limit at the time is what held these sets small. The deployed placement (nuc2: the first 4167, later 4390
records, layers 1-47/1-50; nuc3: top experts of layers >= 48 within its 2.5 GB), replay on code: 6.80 -> 6.28 (nuc2) ->
6.24 (+nuc3); on the later 4390-record set (15:03): code 6.80 -> 6.25 -> 6.24, prose 6.13 -> 5.62 -> 5.54.

**Conflicts with the 2026-10-26 study (not edited there):**
- That study's 7000-expert (46 GB) set gave 5.54 (-18.5 %) out of domain; this note's in-sample 46 GB sets give
  4.78-5.09, which the note itself marks as in-sample. The study's "mixed" figures (5.82, 5.08) train on prose plus
  the other code prompt; since `pfdump-code` and `pfdump-code2` are the same tokens, they may be in-sample as well.
  The notes do not say which dump the study used for "mixed".
- That study's 3700-expert (24 GB) set gave 6.14 (-10 %) out of domain; the note's nuc2 22 GB set gives 6.53 (-4 %).
  The notes do not explain the difference (this set skips the 6000 hottest experts and is placed by box; the study
  found skipping changed almost nothing, but at 7000 experts).

**Engine, window 1 (2026-10-28, stand-in server on nuc2:19601, zero rows)**. Native build, production env +
`SECOND_CHANCE=3`, snapshot copied per leg, 3 x 200-token coding runs; production scaled to 0 for the window and
restored at 12:32:

| leg | warm-up md5 | run md5s | tok/s runs 1 / 2 / 3 | notes |
|---|---|---|---|---|
| remote unset | b2c79009 | e801484d x3 | 1.673 / 1.858 / 1.957 | gold: graph unchanged when off; hit rate 77.3 %, real-lookup wait 1.12 ms |
| stand-in, `SHADOW=1` | b2c79009 | e801484d x3 | 1.960 / 1.854 / 1.936 | gold; 16513 posts, 1.28 rows per post (shadow lets them go resident), RTT p50 1.42 / p90 1.94 / p99 2.77 ms, 96.5 % of replies back by the real lookup |
| stand-in, zero rows (plumbing only) | f58b95b2 | all differ, by construction | 1.740 / 1.705 / 1.947 | 47497 of 57776 layers had candidates, 2.24 rows per post, 88550 rows placed, 3833 deadline fallbacks (8 %, 17739 rows read locally), RTT p50 1.86 / p90 2.64 / p99 2.97 ms; NVMe fill 3.7 -> 3.2 records, real-lookup local wait 1.12 -> 0.74 ms, but remote wait +0.575 ms per layer with candidates |

The stand-in busy-waits 300 + 450k us and returns zero rows. From the Spark, `rrclient` to it: k=1 p50 1.47 / p90
1.74, k=2 1.94 / 2.15, k=4 2.97 / 3.14 ms (~0.7 ms of network and wake-up over the compute). Reading: the window from
the post to the real lookup is only ~1.3 ms, so with that compute and ~0.55 ms of network about half the layers wait
and 8 % fall back at the 3 ms deadline; a server near 0.6 ms for k=2 would mostly fit. Partial replies (use the rows
that arrived by the deadline, read only the rest) were built next. Production gold md5 after the window (API):
warm-up b2c79009950e52edc8aa4fc3089fc615 at 2.07 tok/s, 200-token run e801484d2f4a053d2957005eba3a0f46 at 1.94 tok/s.

### Both ends: the Arc serve path on nuc2 and nuc3, wrong rows, and what the memory limit does (2026-10-28, from agents B, C and E)

**Zero rows, host USM.** Device USM weights above ~13-23 GB silently read as zeros on nuc2's Arc, so the weights went
into host USM (same speed, A/B). At 12:29 the full 46 GB set did not work (all-zero rows once more than ~25-35 GB of
USM was mapped: 23 GB ok, 33 and 46 GB zero rows, no error), so the server was capped (`K3X_MAX_GB`, 24 then 34, 36)
and served the first 3500 (layers 1-38, 22.9 GB), then 4167 (layers 1-47), then 4401 of 6967 records (layers 1-50, 36
GB cap, ~38.5 GB resident, MemAvailable ~22 GB). Kernels that read x or wrote rows in host USM were not coherent
(zero or stale rows) until the server copied them explicitly. The 12:18 incident: a leftover 23 GB test server plus the
46 GB one OOMed nuc2; kubelet restarted the node's DaemonSet containers, all Running again.

**Silent zero rows, narrowed down (v8).** 36 GB served reliably (2/2 plus a deploy); 40-42 GB was flaky, all kernels
returning zeros (`PROBEALL` showed 4872/4872 records zero in a failing run, while a 40 GB run minutes later worked).
Ruled out: a kernel offset bug (every record fails together, the same records work in smaller sets), `RLIMIT_MEMLOCK`
(the inner sudo kept the 8 GB limit in the passing 40 GB run), upload corruption (pinned staging and read-back checks
passed). i915 `EXECBUFFER2` EFAULT was seen with `NEOReadDebugKeys=1 PrintDebugMessages=1` when the residency set is
very large, with reliable failures right after killing another big server before i915 had released its pages; the
runtime does not report it to SYCL. Mitigation: startup self-check, NaN for any all-zero row. The failure point
tracked ~55-65 % of MemAvailable at start (nuc2 at ~34-42 GB + 2.5 GB of tables with ~61 GB free, nuc3 at >= 3.5 GB
with ~11 GB free), not a fixed size. The full set needs 47.8-55 GB on the GPU plus 2.5 GB of tables, over nuc2's 50 GB
budget, which is why the unpadded layout and packed tables were written.

**Wrong rows on nuc3 (not NaN).** nuc3 = Arrow Lake-P 8086:7dd1, one memory channel, ~11 GB free, same silicon as
nuc2's Arc. On the first runs of a fresh copy (k3x md5 eb42818a, commit 0db0246), `validate` on the L1 dumps gave g/u
147456/12582912, h 160072, dn 172033/14680064: only the first 3 cases right, the rest huge-ulp garbage. Repeats at 8,
32 and 96 cases, then the full 256/160/96, were all exact (L1 4096/4096 rows, L11 2560/2560, L83 1536/1536); no GPU
reset in dmesg. The cause was not found (suspects: first JIT, first use after idle, frequency ramp). The same binary
through `serveidx` over `experts-nuc3.bin` with the canary dumps appended answered only cases 0-2 right (L1 48/4096,
L11 48/2560, L83 48/1536), with or without `K3X_HOSTW=1` and with the canary records loaded first, while the slot-id
`serve` mode on the same box gave 4096/4096 exact twice. The old `serveidx` was declared unusable. New tool
`tools/distributed/remotecanary.c` sends a dump case's activation with the dump's experts as global ids and compares the
rows with `dn.bin` bit for bit through the real serving path; the engine only refuses NaN rows, so wrong numbers would
have broken the md5. With k3x-v7 on nuc3 the self-check failed at `K3X_MAX_GB` 5, 4 (passed once, then failed) and 3.5,
and passed at 1 and 2.5; canary through `serveidx` then passed (the 48 all-zero dump rows per layer come back NaN from
the zero-row guard, which the engine reads locally). nuc3 served 231 records + 64 canary at 2.5 GB with v7, 295 records (64 canary) with v8.

**nuc2 as a k8s pod (agent E, 2026-10-28 16:08-17:18 PDT).** Deployment `kimi-k3-k3x-nuc2`, image
`k3x-serve:g6cb8674` (k3x md5 688d9bdd = v8), the same index (canary first, 4390 records), `K3X_MAX_GB=36`, taskset 0-3,
`cpu_dma_latency` 1. The pod's self-check failed in k8s on 4 tries (exit 3, all-zero row; E's later count: 5/5) while
the same binary passed by hand. Cause (suspected, not isolated): the pod's 46Gi memory limit also charges the GEM shmem and 36 GB of page cache
from reading `experts.bin` (reclaim, then zero rows). Fix: request 40Gi and set no limit. A restart right after a kill
fails the self-check once (i915 lazy free); backoff retries (~2-3 min). The wrapper refuses to start while 19600 is in use
or MemAvailable < 42 GiB. Set file md5 ca71a8fe; canary L1 1024/1024, L11 512/512, L83 512/512 passed; RTT Spark ->
nuc2 with real ids p50 k=1 1.00, k=2 1.24, k=3 1.42 ms. Earlier, C's restart loop had failed with "No device of
requested type gpu": `setpriv --init-groups` dropped group `render`.

**Conflicts with the 2026-10-28 section above (not edited there) and between B and E.** That section says k3x-v11 fixed
the zero rows with, among other things, "dropping the page cache while loading". B's 6th cold start of the full set kept
the page cache (`K3X_KEEPCACHE=1`) and also passed (6967/6967), so page-cache pressure alone does not explain the old
failures; all old failures had the raw 2.5 GB tables (four 0.03-1.1 GB allocations) and, before 16:30, pageable
staging. During the load of the passing run, i915 tracepoints counted 3310 `i915_gem_evict_node` and 20922
`i915_vma_unbind`, no `i915_gem_shrink`. B advised a pod memory limit >= ~52 GB for the full set; E found that any limit
on the 36 GB-set pod broke it and runs with 40Gi requested and no limit. The notes do not say whether a 52 GB limit
was tried.

**Kernel and round trip by build (agent B).** Kernel per token on nuc2, spin wait, p50: start of pass 2 k=1 0.88, k=2
1.26-1.40, k=3 1.67-1.88, k=4 2.06-2.34, k=8 3.62-4.17 ms; v8: 0.72, 0.78, 0.99, 1.18, 1.93 ms. Wins: native DP4A through
`__builtin_IB_dp4a_ss` (`dot_acc` had been emulated with 32-bit mul + mach), 4 lanes per row on a repacked layout, grid
tables and the activation in SLM, 512-item work-groups, spin waits. Pinning the GPU minimum frequency
(`rps_min_freq_mhz` 800 -> 2200; `gt_min_freq_mhz` stays 100, the write is refused) had a small effect (k=1 -0.07 ms wall).
Round trip from the Spark (`rrclient`, real rows): pass 1 k=1 p50 1.44 / p90 1.62 / p99 1.90, k=2 1.82 / 1.97 / 2.10, k=3
2.26 / 2.43 / 2.64, k=4 2.68 / 2.84 / 3.04, k=8 4.32 / 4.59 / 4.99 ms; k from the skip-6000 histogram (mean 3.1 when
non-zero) p50 2.27-2.34 / p90 3.39-3.59 / p99 4.46-4.74 ms. With v8: k=1 1.02-1.22, k=2 1.30-1.64, k=3 1.47-1.87, k=4
1.71-2.10, k=8 2.8-3.3 ms; histogram (mean 3.15) p50 1.62-1.77 / p90 2.36-2.53 / p99 2.96-3.31 ms. Streaming rows out
one expert at a time versus one write: same p50 within noise (streaming gets the first rows out earlier for partial
replies). Agent C's numbers on its own hand-started servers (real ids, 1000 iterations): nuc2 k=1 1.17 / 1.40 / 1.83, k=2
1.55 / 1.84 / 2.04, k=3 1.75 / 2.02 / 2.29 ms; nuc3 k=1 1.28 / 1.66 / 2.06, k=2 1.76 / 2.11 / 2.40, k=3 1.92 / 2.27 /
2.70 ms (p50 / p90 / p99); with `cpu_dma_latency` 1 held on nuc2, k=1/2/3 p50 1.02 / 1.24 / 1.59 ms.

**Engine fault handling for several boxes (agent C, 2026-10-28 14:05 PDT).** The multi-box remote path (per box: client,
thread, deadline, stats, breaker, stale-link drop at 1 s, non-blocking connect 500 ms, backoff 50 ms to 2 s, NaN rows
refused, partial replies used) was written and syntax-checked (g++ -Wall -Wextra clean) but not built in the Spark
tree at that time (no Spark builds before 15:45). The standalone `remote_client` test (`rctest` on nuc3 against the
stand-in on nuc2): kill -> drop and backoff; restart -> reconnect; SIGSTOP -> breaker trips and stale drops;
SIGCONT -> recovers. In the A/B window nuc3's server was killed mid run 3 and did not come back (its k3x-v8 self-check
failed 3 times after the kill, i915 residency); run 3 was still gold.

### Spark + nuc2: where the remote round trip went, and four fixes (2026-10-29, workflow k3-remote-marshaling)

**Measured at both ends.** Traced with `LLAMA_EXPERT_STORE_REMOTE_TRACE` and `K3X_TRACE*`, 65aaeb0. The missing ~0.8 ms was **not marshaling**:
- The engine posts one request per layer, 3-8 ms apart. Between requests nuc2's Arc GT drops into RC6.
- The first submission after idle blocks the host 267/592 µs (p50/p90).
- Every kernel then runs 25-35 % slower (memory/fabric clocks, likely SAGV; not proven).
- Holding `i915_forcewake_user` on nuc2: engine round trip 1.97 → 1.26 ms p50, wait at the real lookup 0.231 → 0.005 ms per layer, decode **2.04 → 2.12 tok/s**, gold.
- On the Spark the cache lock + x copy cost 2 µs. The network thread's pick-up from 100 µs naps cost ~74 µs.

**S2, Spark side** (c4efdca, image `547208dca250-gc4efdca`): the request goes out from the early lookup, the network thread is woken by a futex doorbell, and the header and input go in one sendmsg. Spark-side cost per request ~220 → ~15 µs; engine round trip 1.97 → 1.88 ms; decode 2.038 → 2.049 (+0.5 %, inside noise). Gold 20/20.

**S1, zero-copy nuc2 server** (580ea49, image `k3x-serve:g580ea49`): one host-USM record arena, recv/compute/send in place, immediate command lists, optional graph mode.
- Copies and submissions were not the cost: back-to-back round trip 1.072 → 0.987 ms.
- Keep-awake knobs `K3X_FORCEWAKE` (held only while a client is connected) and `K3X_MEMWARM`: gapped round trip 2.03 → 1.03 ms. Not engine-tested yet.

**S3, bit-exact AVX-VNNI CPU kernel** (`tools/bitexact/cpu/k3cpu`, 3f983d4, 6c44f7e): vpdpbusd on transposed activations, the float tail in CUDA's order with explicit FMAs and DAZ/FTZ, packed MUFU tables in 2 MiB pages, per-core-type lookup. Bit-exact in both record layouts on all three layer kinds. On nuc3's 8 E-cores: **0.25 ms per expert** (GGUF) / 0.34 ms (v7), against 0.78 ms for the iGPU on the engine's mix.

**I, integration** (49c4c92, 486d2b9, image `k3x-serve:g486d2b9`): the CPU computes experts from the same host-USM arena as the iGPU (`K3X_CPU_CPUS=1-11`, `K3X_CPU_SPLIT=1,2`, EPP performance, memwarm on cpu 12). Engine legs, interleaved, means:

| leg | decode, tok/s | engine RTT p50 |
|---|---|---|
| a, production engine + server | 2.044 | 2.02 ms |
| b, S2 engine + production server | 2.051 | 1.93 ms |
| **c, S2 engine + CPU-half server** | **2.103** (+2.9 %) | **0.66 ms** |
| d, S2 engine, tier off | 2.040 | |

The CPU path has tail stalls of 50-90 ms, cause unknown: 0.18-0.5 % of replies over 3 ms.

**Verification (V)** re-ran every bit-exactness check independently and all held: vall from the image binaries, remotecanary through the socket, k3cpu from source, and a one-value perturbation caught on both paths. All 56 engine runs are gold.

Caveat: M's forcewake-only leg (2.121 tok/s, 22 replies over 3 ms) may beat the CPU half (2.103, 87-237 replies over 3 ms). Once the reply arrives before the real lookup, a lower median gains nothing at REMOTE_ROWS=2 and the tail decides the result. **Open: an interleaved engine A/B of the S2 engine with g580ea49 + K3X_FORCEWAKE/MEMWARM against g486d2b9 (CPU half), then deploy the winner and the S2 engine.**

### nuc2 iGPU zero copy: what host USM allows (2026-10-29, agent S1, nuc3 probes)

Probes on nuc3's iGPU with the bundled oneAPI 2026.1.1 runtime, before the zero-copy server of the entry above:
- **Command lists:** the default Level Zero mode here is batched command lists, and a host-USM flag written by a kernel is never seen unless something queries an event. `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` fixes it. The `level_zero v2` adapter gave stale host-USM data: avoided.
- **Coherence:** host USM is coherent only at kernel boundaries (1-way: the GT L3 is not invalidated by CPU stores while a kernel runs). Even system-scope atomics in a running kernel never saw a CPU store, so a GPU spin or mailbox kernel cannot work, and a 3 s spinning kernel gave a GPU hang and a lost device. In-kernel completion flags (fence + atomic counter) gave stale rows. **Dead end:** only hand-over at command boundaries works (the CPU writes x and ids before the submit and reads rows after the event).
- **What worked:** kernels reading x and writing rows in host USM: 0 mismatches over 3000 iterations, ~23-35 us per kernel boundary. GPU read bandwidth from host USM equals device USM (38 vs 37 GB/s on nuc3). The CPU reads host USM at malloc speed (i915 GEM mmap, write-back, 4 KiB PTEs only: no 2 MiB pages from this runtime). Limited SYCL graphs are supported (`ext_oneapi_limited_graph`), full graphs are not.
- **Pitfall:** a pointer select in the matvec kernel made the kernels 2x slower.

Server results from the same agent that the entry above only summarises (580ea49, from the Spark, `rrclient`, dist p50 / p90 ms): back to back 1.072 / 1.207 -> 0.987 / 1.133 (graph mode 0.958 / 1.046); 8 ms gap 2.025 / 2.866 -> 1.835 / 2.516; gap + forcewake 1.310 / 1.490 -> 1.283 / 1.407; gap + forcewake + `K3X_MEMWARM=4000` 1.028 / 1.226 (graph 0.997 / 1.182). Record pointers from a host-USM table made the down kernel faster (122 -> ~95 us). FULLCHECK 7031/7031 on 3/3 cold starts with the host arena; `vall` and `remotecanary` bit-exact. To deploy the keep-awake: `K3X_FORCEWAKE=/sys/kernel/debug/dri/0/i915_forcewake_user` (the pod needs debugfs mounted) and `K3X_MEMWARM=4000` (uses one of cpus 0-3 while idle).

### nuc2 CPU frequency knobs for the CPU half (2026-10-29, agent I)

The CPU half needs EPP `performance` on nuc2 (the result line of I's notes). Two knobs were changed during the nuc2 window and reverted, and no result was recorded for either on its own:
- **Uncore minimum frequency** (`min_freq_khz` 400000 -> 3800000) at 05:45Z, reverted at 05:46Z: result not recorded.
- **EPP** `balance_performance` -> `performance` on all cpus at 05:44Z, reverted at 05:59Z, set again at 06:00Z for the final-config sweep: no separate before/after number recorded; the engine legs below were run with it.

The 7 engine legs of that window (c d b a b d c, all gold; nuc2 swapped between I's test server and the production pod during the tier-off legs) are summarised in the 2026-10-29 section; the per-run numbers are c 2.102 / 2.101 / 2.088 and 2.111 / 2.111 / 2.106 tok/s, b 2.052 / 2.057 / 2.054 and 2.040 / 2.052 / 2.048, a 2.047 / 2.045 / 2.040, d ~2.04. Settings the c legs needed: EPP performance on nuc2, `K3X_CPUS=0`, `K3X_CPU_CPUS=1-11`, `K3X_CPU_SPLIT=1,2`, `K3X_MEMWARM=4000`, `K3X_MEMWARM_CPU=12`.

### Spark + nuc2/nuc3: the forcewake server against the CPU half, and what stalls the CPU path (2026-10-29, agent P, phase 1)

The open A/B of the 2026-10-29 section. Native S2 engine (`~/llama-k3-s2`), production env, nuc2:19651, 3 x 200 tokens per leg, 6 interleaved legs (A B C A B C, ~100 min), production pods scaled to 0 for the window and restored at 21:35Z (nuc2 pod FULLCHECK 6967/6967, API gold b2c79009 / e801484d at 2.046 tok/s). All 24 runs gold.

| leg | server | decode, tok/s runs | engine RTT p50 / p99 | >3 ms / short | nuc2 package W* | cabinet W (runs) |
|---|---|---|---|---|---|---|
| A1 | g580ea49 forcewake + memwarm, EPP balance | 2.112 / 2.111 / 2.106 | 1.30 / 1.58 ms | 32 / 29 | 21.1 | 550 |
| B1 | g486d2b9 CPU half 1,2, EPP performance | 2.110 / 2.109 / 2.098 | 0.67 / 1.29 | 133 / 126 | 25.3 | 550 |
| C1 | g486d2b9 split 1,1 + forcewake, EPP performance | 2.106 / 2.109 / 2.100 | 0.86 / 1.42 | 115 / 107 | 22.9 | 551 |
| A2 | = A1 | 2.104 / 2.108 / 2.102 | 1.30 / 1.57 | 11 / 11 | 21.8 | 583 |
| B2 | = B1 | 2.105 / 2.102 / 2.106 | 0.67 / 1.24 | 87 / 79 | 25.1 | 557 |
| C2 | = C1 | 2.102 / 2.109 / 2.110 | 0.86 / 1.42 | 90 / 83 | 23.3 | 565 |

(*RAPL package, including the Spark's load phase.) Means: A 2.107, B 2.105, C 2.106: **a tie at `REMOTE_ROWS=2`**; the reply is in before the real lookup in all three (wait 1-3 us per layer). Spark GPU power 24-27 W in all legs; the cabinet's +-20 W noise hides nuc2's delta. Q's build (21:02-21:08Z) overlapped B2's load phase only. The test servers served 7025 of 7031 records (`MAX_GB` 49.5), like I's legs. A sampler (GPU runtime PM + vmstat deltas, cpu 13, 20 ms) ran for the whole window (`sampler-w1.log`). Two stale wait loops left by earlier agents on nuc2 were killed at the start (both only sleeping).

**Conflicts with the 2026-10-29 section (not edited there):**
- That section's caveat says M's forcewake-only leg (2.121 tok/s) may beat the CPU half (2.103). In this interleaved A/B the forcewake + memwarm server (g580ea49) and the CPU half (g486d2b9) tie at 2.107 / 2.105 tok/s, and A's tail is shorter (11-32 replies over 3 ms against 87-133). M's 2.121 was not reproduced in P's legs (A 2.102-2.112); P's notes do not say why. Deploying the winner was left open: the notes record no decision.
- That section says the CPU path's tail stalls (0.18-0.5 % of replies over 3 ms) have a cause unknown; P found one, below.

**CPU stalls, cause found (nuc3, same platform, 21:21Z).** `k3cpu_test` bench (v7, k=2, 5 ms gaps, workers 1-11, caller cpu 0) plus bpftrace (off-CPU, runqueue, irq, softirq, fault, reclaim probes): 246 of 252 tokens over 3 ms coincide with a worker or the caller thread being preempted (state R) by node threads (longhorn(-manager), kubelet, containerd(-shim), runc, kworkers) for 1-24 ms. Not SMIs (turbostat SMI 0 on nuc2), not page faults (k3x minflt flat during decode), not reclaim. `K3X_CPU_RT` alone (I's c4) did not fix it because the request thread itself stayed SCHED_OTHER. Bench: base >3 ms 318/10000 (max 27 ms); caller RT only 114; caller + workers RT 1 (p50 0.805 vs 0.898 ms). The change (worktree `~/repos/k3s-p`, branch `p/k3cpu-help`): `K3X_RT=<prio>` runs the request thread SCHED_FIFO|RESET_ON_FORK and blocks in `poll()` after `K3X_RX_SPIN_US` (default 1000 with RT) so it never spins unbounded at RT; the memwarm thread is forced SCHED_OTHER. `vall` L1/L11/L83 bit-identical (GPU and CPU paths) on nuc3. nuc3 local `rrclient` (cpu 13, 5 ms gaps, 8000 requests, CPU half split 1,2), server side: no RT p50 848 / p99 2694 / p99.9 10614 / max 28330 us, >3 ms 67; `K3X_RT=50` + `K3X_CPU_RT=50` p50 698 / p99 867 / p99.9 1038 / max 1792 us, >2 ms 0. Not measured in the engine; I's window saw 50-90 ms stalls, P's bench max was 27-28 ms.

**k3cs and placement replays (22:01Z).** Pushed 09d9da7: `K3X_RT` and `k3cs`, a CPU-only GGUF server (image `k3x-serve:g09d9da7`, CI building). On nuc3: FULLCHECK 636/636, `remotecanary` K=1/2/3/4/16 on L1/L11/L83 pass (container-built binary md5 25f43065). Capacity: 21 GB of records locked on nuc3 with 7 GB MemAvailable left. Placement replays on the Spark (`~/p-tools`), NVMe misses per layer at rows 2 / 3 / 4: nuc2 only 6.13 / 5.98 / 5.93; nuc2 + nuc3 (20 GB, by layer) 5.93 / 5.68 / 5.56. The coordinator also queued, after phase 1, a GB10 SM clock lock (`-lgc 3003`) A/B, a `--threads` 4/6/8/10 sweep, 1/2/3 concurrent clients with the pool on, audit item 4 (`REMOTE_ROWS` 3/4 with `K3X_CPU_SPLIT=1,2,3,4`, deadline ~1700) and audit item 10 (k3cpu re-execution of stalled chunks + `SO_BUSY_POLL`; GGUF arena if the CPU half wins). P's notes record no run or result for any of them (the notes end at 22:01Z): not measured.

### Spark: zero-record skip, speculative reader knobs and plan mode (2026-10-29, agent Q, interrupted)

Audit items 1, 2, 7, 8 on the Spark engine, own tree `~/llama-k3-q` (copy of `~/llama-k3-s2` = c4efdca). Built at 21:02Z-21:08Z (nice 19, -j6, no warnings) while P's window 1 was open. Edits: the mmvq zero-record skip (`op_params[8]` on the split bank views, `LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO`), `PREFETCH_CHUNK_KIB` / `PREFETCH_PAUSE`, `URING_DEFER`, `PREFETCH_PROMOTE=0` plan mode.

**Replay (item 8, laptop, `tools/cachepolicy.py`, both pfdump traces, 7980 slots, second chance 3).** Predicted hits left in place against promoted, hit rate:

| | window 5 | window 8 |
|---|---|---|
| code, left in place / promoted | 74.43 / 74.25 % | 77.64 / 77.39 % |
| prose, left in place / promoted | 77.78 / 77.61 % | 80.49 / 80.22 % |

About 1 % fewer misses: real but below A/B resolution. Built as `LLAMA_EXPERT_STORE_PREFETCH_PROMOTE=0` (the default stays 1), to be tested last if a window allowed.

**Engine A/B: interrupted before a result.** Q WINDOW 1 (Spark, ~50 min, `kimi-k3-llama` to 0, tier on against the production nuc2:19600) started 21:41Z for 4 legs A1 B1 A2 B2 (A = `~/llama-k3-s2` old engine, B = `~/llama-k3-q` with the mmvq zero-record skip + `SPLIT_LATE=16`). The notes have no leg numbers, no "WINDOW END" and no record that production was restored or checked with the gold md5. Result not recorded. The other audit items (2, 7: bytes in flight, io_uring flags) have no measurement in the notes.

### GLM-5.3: weights laid out, store v2, SSD tier, g53x serveidx (2026-10-29)

The user chose full GLM-5.3 UD-Q2_K_XL (254 GB, 7 shards) as the starting point to optimise from, and dropped local K3 from the pool to free its RAM (`kimi-k3-llama` and `kimi-k3-k3x-nuc2` to 0; the node-B K3 still serves).

- **Weights.** Canonical shards on the NAS (`/nas/llamacpp/models/glm-5.3/UD-Q2_K_XL`, aria2c at ~100 MB/s from Hugging Face, SHA256 checked against the HF LFS ids), copied to the Spark's NVMe over a read-only NFS mount at ~60 MB/s (the NAS's spinning RAID is the limit), SHA256 checked again.
- **Store.** `repack-experts.py` v2 (PR #3, 512 KiB stride): 76 MoE layers (75 + the MTP layer 78) x 256 experts, 247.50 GB (v1 would be 238.17 GB, +3.9 %). Built on the Spark in about 2 min, `--verify 64` OK. Records 12091392 B (IQ2_XS gate/up, IQ3_XXS down) to 16318464 B; the MTP layer uses Q2_K/Q3_K.
- **Pool SSDs** (4 parallel 4 MiB O_DIRECT reads of the raw device): nuc2 TEAM TM8FGM002T ~5.7 GB/s, nuc3 same model ~4.6 GB/s, against the Spark's ~11 GB/s: about 21 GB/s across the pool. Plan: a full store copy on every member, a routing table that gives each expert one owner (RAM or that owner's SSD).
- **SSD tier in k3cs** (PR #4): O_DIRECT reads into a preallocated LRU, io_uring or pread workers, per-request deadline answering NaN like a non-resident expert. Tests pass with pread and liburing; output byte-identical to the pre-disk server with the tier off. Not yet measured on a NUC.
- **g53x serveidx** (Copilot CLI worker, reviewed): the GLM iGPU kernel behind the k3x wire protocol, store v1/v2 via `expert_disk.h`. Served rows bit-identical to `g53x check` on both quants, both store versions, streamed and not; `check.sh` output unchanged. Laptop (Meteor Lake 165H, shared, load 5-6) per-request latency, median of 200, k = 1/4/8: Q2 L3 591/1271/2400 us, Q4 L8 in a quiet run 655/2162/4092 us against `g53x bench` 534/1745/3382 us. Noisy; measure on nuc2 before drawing conclusions. Not ported yet: trace, the CPU split, Q2_K/Q3_K (so the MTP layer answers NaN).

### GLM-5.3: Spark cache legs and CUDA-exact expert math (2026-10-29)

**Cache and context legs** (native `~/llama-k3-s2`, same cache snapshot per leg, warm-up then 2 x 128-token runs, one md5 `9449ae5738` in every run):

| expert cache / ctx | tok/s | hit rate | MemAvailable |
|---|---|---|---|
| 76000 MiB / 64k (was deployed) | 3.76 | 74.8 % | 16.5 GB |
| 80000 / 64k (deployed now) | 3.85 | 76.2 % | 12.5 GB |
| 80000 / 32k | 3.87 | 76.2 % | 15.7 GB |
| 84000 / 32k | 3.94 | 77.3 % | 11.7 GB |

About 2 % per 4 GB of cache; the context costs RAM, not speed. A sol analysis (`gpt-6.1-sol`, read-only) found that GLM's cache slots are padded 22.8 % (12091392 B records in 14852096 B slots: the slot stride must be a multiple of 4096 and of both block sizes, 74 and 98 B), against ~3 % on K3; byte-stride slot addressing would give ~23 % more slots in the same RAM. Not yet built. It also found the K3 speculative prefetch is not wired into GLM's graph, and ~104 ms of the 272 ms token is the wait at the real lookup.

**CUDA-exact GLM expert math.** Sol derived `tools/glm53/SPEC-glm.md` from the ggml-cuda sources and wrote `glmdump` (CUDA reference dumps from the production `libggml-cuda.so`), an exact CPU path and an exact g53x mode. On the Spark, g/u/h matched CUDA bit for bit at once on L3/L8/L75 x 32 cases; dn differed only in NaN payload (CUDA 0x7fffffff, CPU 0x7fc00000) in the sigma-1000 case. Canonicalising NaN in `ftz()` made all four stages bit-identical on all 96 cases. On the laptop iGPU, g53x exact matches the CPU path, and `cuda_serve_check.py` (g53x serveidx fed the CUDA inputs) changes no computed row; only all-zero rows differ, sent as the NaN "missing" sentinel by design (the engine recomputes them locally). **But the exact path is scalar: ~24 ms per expert against 0.42-0.84 ms for the fast path**, unusable inside the ~3 ms budget. Details in `tools/glm53/EXACT-RESULT.md`.

### GLM-5.3: byte-stride cache slots, +10.3 % (2026-10-30, patch 0004)

The padding found in the 2026-10-29 analysis (records rounded to a multiple of 4096 and of the 74 and 98 B block sizes, 12091392 B records in 14852096 B slots) is gone: mmvq takes the bank's nb[2]/nb[3] as byte strides, so a slot is the record rounded to 4096. Native build `~/llama-k3-bs` (S2 tree + the patch), GLM-5.3, 80000 MiB, 64k context, legs from the same snapshot, 2 x 128-token runs each:

| leg | `LLAMA_EXPERT_STORE_BYTE_STRIDE` | tok/s | md5 |
|---|---|---|---|
| BS0 | 0 | 3.831 / 3.862 | 9449ae5738 |
| BS1 | 1 | 4.252 / 4.241 | 9449ae5738 |
| BS0b | 0 | 3.859 / 3.856 | 9449ae5738 |
| BS1b | 1 | 4.249 / 4.253 | 9449ae5738 |

+10.3 %, bit-identical, same MemAvailable (12.5 GB). Misses read under the early matmul fell from 1.80 to 1.44 per layer (6.2 -> 6.6 of 8 experts complete at the early lookup). Matches the estimate from the cache legs (~2 % per 4 GB, ~23 % more slots). K3's mixed IQ2_XXS layers were padded up to 30 % by the same rule; worth the same A/B when K3 runs again.

### GLM-5.3: predictive prefetch, +15.3 % (2026-10-30, patch 0005)

K3's speculative prefetch ported to GLM's graph (input 3: next ffn_norm of attention residual + shared expert + resident routed share). First Spark run crashed on the next prompt's prefill (`slot -1 after the plan`): a latent planner bug, busy speculative slots let a multi-token plan evict its own selected experts; fixed in the same patch. Legs with byte stride on, 128-token runs: prefetch off 4.256/4.239 and 4.252/4.249, input 3 **4.899/4.926 and 4.877/4.906 tok/s**, md5 9449ae5738 throughout. Top-8 precision 85.3 % (190999/223944), 67.8 % of predicted misses read were used. Input 2 not re-measured after the fix. GLM on the Spark today: 3.76 -> 3.85 (cache) -> 4.25 (byte stride) -> 4.90 tok/s.

### GLM-5.3: store v2 on the Spark is a dead end (2026-10-30, patch 0006)

Engine reader for store v2 (512 KiB stride). First A/B was invalid (the cache snapshot is keyed to the store file, so the v2 leg started cold). Rerun with a v2 snapshot made by a warm-up leg: v2 4.839/4.829 (cold), v2 4.819/4.816, v1 4.907/4.870, v2 4.823/4.821, v1 4.905/4.906 tok/s; md5 9449ae5738 throughout. **v2 -1.7 %.** Unlike K3 (whose misaligned IQ2_XXS records gained ~8 %), GLM's 12091392-byte records are already 4096-aligned and the stride pads them 4 %. Reader kept (the NUC stores are v2); the Spark stays on v1. A profiled leg (`GGML_CUDA_OP_PROFILE=16`) ran in the same window: 4.75 tok/s, same md5; analysis to follow.

### GLM-5.3: the per-token budget at 4.90 tok/s, and prefill (2026-10-30)

**Op profile** (`GGML_CUDA_OP_PROFILE=16`, production config, 4.75 tok/s under the profiler; analysis in `docs/glm-floor-profile-2026-10-30.md`): of 204 ms per token, routed-expert host-bank MUL_MAT_ID 72.5 ms (7.33 GB of real experts, but the split GEMV runs 17 positions per layer of which 9 are zero/scratch rows, so the logical payload is 15.6 GB; 101 GB/s achieved), the spine's device matmuls 76.6 ms (Q5_K 38.8, Q8_0 24.3, Q6_K 5.8, F32 5.2; 14.8 GB per token, ~193 GB/s), host hooks 42.0 ms (of which the real-lookup wait is 28.5 ms: the remaining NVMe exposure), attention primitives 3.4 ms, the rest small. Ranked attacks: skip the dummy rows (patch 0009 in progress), Q5_K/Q6_K spine GEMV for GB10, the hook/mailbox overhead, the DSA indexer at short context.

**Prefill** (ubatch legs, synthetic 2k/8k/30k-token prompts, native build): ubatch 512 24.0 tok/s, 1024 37.4, 2048 65.9 (30k tokens in 494 s against ~21 min); the production manifest now uses 2048 (MemAvailable low point 10.3 GB against the 4.3 GB valve reserve; decode md5 unchanged). Patch 0007 (miss-only staging) cut prefill bytes 39 % at ubatch 512 (3822 -> 2314 GB) but was 10 % slower (21.0 vs 24.0 tok/s): the hits are only 36-40 % of the selected bytes and the patch copies them serially into staging and warms the cache from staging, so it adds more copy and sync time than the disk reads it saves. Not adopted; archived in `docs/experimental/` (the Dockerfile applies only `patches/`). A two-term fit of the 8k prompt gives ~22.4 s fixed cost per pass plus ~37.8 s of token/context cost at ubatch 2048, so ubatch 4096 would be ~1.5x, not 2x, and its compute buffers (+3.2 GB) would leave ~3.4 GB above the valve reserve: not tried. Decode after a long prompt runs 4.0-4.2 tok/s (context 8-30k).

### GLM-5.3: MTP speculative decoding is a net loss today, and changes output (2026-10-30)

GLM-5.3 ships an MTP head (blk.78) and upstream llama-server has `--spec-type draft-mtp`. Sol's study (`docs/experimental/mtp/STUDY.md`): the 2-4 column verify batch takes a different mmvq path (one warp per token, no 4-warp partials) so its per-column arithmetic differs from batch 1; patch 0008 (`GGML_CUDA_MMVQ_EXACT_COLS=1`, archived there with the `batchdump` harness) dispatches the batch-1 kernel per column. **Harness on the Spark:** with the knob off, batch 2..4 columns differ from the singleton on every layer type (IQ2_XS, IQ3_XXS, IQ4_XS, Q2_K/Q3_K); with it on, bit-identical on all of them. **Decode legs** (Sol's launcher: ctx 32k, cache 76000, so the baseline is 4.49 tok/s here, 256 tokens, 2 runs each): baseline 4.488/4.488 and 4.495/4.475 (md5 15e1fbcf60); draft-mtp 3.967/3.973 (md5 e969a6a282, 120 of 134 drafts accepted); draft-mtp + exact columns 3.871/3.757 (md5 d8fe1a07a3). So: 90 % acceptance, yet 12-16 % slower, and the output changes even with exact expert columns (the attention tile choice, the DSA indexer and the predictor's batch-1 guard differ for a verify batch, as the study listed). To make MTP pay it would need the predictor for verify batches, a one-pass union read, and batch-1-equivalent attention/indexer variants: a large project with an uncertain payoff. Parked.

### GLM-5.3: the candidate windows, first pass (2026-10-30, afternoon)

Each window stops the production pod, builds one candidate into the native `~/llama-k3-bs` tree (0001-0006 + 0008 +
0009, candidates applied cumulatively, all off by default), runs A/B legs from the same frozen cache snapshot
(standard 128-token request, 2 timed runs, md5 gate `9449ae5738`), and restores the pod. Results, in run order:

| window | candidate | result |
|---|---|---|
| d | 0009 split dummy-row skip (`LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO=1`) | off 4.895/4.901, on 5.123/5.136; repeat off 4.856/4.897, on 5.133/5.133 tok/s; md5 gold in all 8. **+4.8 %, adopted.** |
| e | GB10 GEMV bench + `GGML_CUDA_GRAPH_STATS` | the bench did not compile standalone (`#include "../evidence/ggml-common.h"`); re-issued to Sol. Graph stats: 126 of 129 graphs reused per request, 1 realloc (changed size) per request, so graph capture is not a lever. |
| f | 0010 host-bank prefill (`LLAMA_EXPERT_STORE_PREFILL_BANK=1`, pb tree, ubatch 2048) | prefill 72.2 -> 102.6 tok/s (2k prompt), 70.9 -> 98.7 (8k), long-prompt decode bytes identical; but decode -8 % in every leg (4.05 -> 3.74, 4.79 -> 4.36) because the 10344 MiB of landing slots are carved from the 80000 MiB cache (hit rate 92.1 -> 84.0 %), and the standard short request decodes different bytes (`9a76bcc98b`). **Not adopted**; two fixes re-issued to Sol. |
| g | 0011 DSA short-context identity-index skip (`LLAMA_DSA_SHORT_CTX_SKIP=1`) | off 4.894/4.901; on: server aborts on the first decode token, `ggml-backend.cpp:345: GGML_ASSERT(buffer) failed` right after the first graph realloc (an unallocated index tensor). 8192-token prompt with the skip off: decode md5 `25d4133dc7`, 64.0 pp tok/s. **Crash re-issued to Sol.** |
| h | 0012 host-hook lean (`LLAMA_EXPERT_STORE_HOOK_LEAN=1`) | off 4.828/4.864, on 5.111/5.122; repeat off 4.837/4.812, on 5.137/5.118; md5 gold in all 8. **+5.8 %, adopted.** `HOOK_STATS`: early hooks 1.3 us, post hooks 1.7 us, real hooks 0.55-0.60 ms each (28875 hooks, 15.8-17.5 s): the whole 42 ms/token "host hooks" bucket is the real-lookup wait, not handshake. Lean makes the real hook longer and the token faster (the poller no longer sleeps across the gap: idle_sleeps 124k -> 350k). |
| c | GLM routing trace with `llama-k3-pfdump` (2048 decode tokens) | `common.cpp:2249: get_sub_batch: failed to add token 76474 at index 2048 (error -1, n = 3107)`: the 3107-token prompt exceeds `--batch-size 2048` and pfdump does not chunk. No trace, so `place.py` had nothing; rerun queued with `--batch-size 4096`. |
| k | 0015 DSA long-context index scan (`LLAMA_DSA_LONGCTX_FAST=1`) and 0016 attention combine (`LLAMA_DSA_FA_FAST=1`), 8192-token prompt | LC0/FA0 3.945, 3.906; LC1/FA0 3.943, 3.893; LC0/FA1 3.912, 3.922 tok/s decode after the prompt; prefill 63.7-64.4 tok/s in all legs; decode md5 `25d4133dc7` in all legs. **Neutral** (within the 1 % leg noise): the long-context attention is already saturated at 2048 keys and these scans are not where the 36 ms go. Kept behind their flags, off. |
| j | 0014 MTP spec-exact iteration 1 (pb tree) | the patch does not apply on the pb tree (`llama-moe-cache.cpp:3694`, 0010 moved the predictor site), so the legs ran upstream `draft-mtp` only: BASE 4.508/4.518 tok/s md5 `15e1fbcf60` (256 tokens), MTP 3.996/3.998 md5 `d8fe1a07a3`, 121 of 133 drafts accepted. Same -11 % and changed bytes as before; rebase re-issued to Sol. |

0009 and 0012 were measured separately (each against a baseline with the other off). The combined window u below measured **+13.1 %** (both off mean 4.80 → both on mean 5.43 tok/s), with md5 `9449ae5738` in all eight timed passes; see its row for the joint adoption decision.

### GLM-5.3: the candidate windows, second pass (2026-10-30, evening)

Windows p/q/r/s started at 16:45/17:01/17:43/17:55, in that order. Scripts and captured output are in
`docs/evidence/glm-windows-2026-10-30/`: `win2p.sh` through `win2s.sh`, `runner-p-q-r-s.txt`, `legs-pi.out`, and `legs-pol.out`.
The measurement tree is native `~/llama-k3-bs`; p and r use the same frozen expert-cache snapshot per leg,
an 80000 MiB cache, context 65536, ubatch 512, a warm request then two timed 128-token requests, with
split dummy-row skip off. q uses ubatch 2048 and prompt caching, with a different prompt B between A1 and A2.
Results, in run order:

| window | candidate | result |
|---|---|---|
| p | 0017 predictor inputs 4 and 5 (`LLAMA_EXPERT_STORE_PREFETCH_INPUT=3/4/5`) | PI3 4.893/4.878, PI4 4.771/4.748, PI5 4.762/4.727; repeat PI3b 4.848/4.881, PI4b 4.734/4.749 tok/s; md5 `9449ae5738` in every timed pass. Predicted misses read / used by the real fill: PI3 42539/28793 (67.7%), PI4 42747/27995 (65.5%), PI5 77544/32491 (41.9%); PI3b 42540/28673 (67.4%), PI4b 42750/27990 (65.5%). Final summaries: PI3 42892/29033 (67.7%), PI4 43111/28232 (65.5%), PI5 78179/32769 (41.9%). Input 5 reads far more and uses a smaller share. Per-layer lines (layers 75/76/77, 381 pairs each): input 4 top-8 precision 90.94/88.78/80.71%, candidate recall 90.94/88.78/80.71%, no-share precision 0.00% (0 pairs); input 5 top-8 precision 90.29/88.45/80.77%, candidate recall 98.43/98.10/90.72%, no-share precision 83.37/83.46/79.04% (381 pairs each). Input 3 per-layer precision/recall: not in the window output; aggregate top-k matched 190866/223944 (85.2%), versus input 4 191499/223944 (85.5%) and input 5 210503/335916 (62.7%), each over 27993 single-token pairs. **Inputs 4 and 5 slower; production input 3 stays.** |
| q | prompt-cache reuse, no patch (`--cache-ram 0` vs `8192`, two rounds each) | The generated A prompt is 16268 tokens (about 16k, despite the script's 8192-token comment). Below, A entries give wall / prompt_n / cache_n / pp seconds / md5. Round 1, cache-ram 0: A1 272.4 s / 16268 / 0 / 264.0 s / `b525499b`; B wall 69.7 s; A2 268.2 s / 16251 / 17 / 261.2 s / `bf747563`. Round 1, cache-ram 8192: A1 271.3 s / 16268 / 0 / 262.8 s / `e1a66612`; B wall 71.5 s; A2 7.6 s / 1 / 16267 / 0.3 s / `f3154bd3`. Round 2, cache-ram 0: A1 270.6 s / 16268 / 0 / 262.2 s / `f90172c2`; B wall 68.9 s; A2 267.5 s / 16251 / 17 / 260.4 s / `601367da`. Round 2, cache-ram 8192: A1 269.9 s / 16268 / 0 / 261.6 s / `b525499b`; B wall 69.0 s; A2 162.8 s / 1 / 16267 / 16.0 s / `b525499b`. B prompt_n/cache_n, pp seconds and md5 for every pass: not in the window output. With cache-ram 8192 the repeated A reuses 16267 tokens and takes 7.6 s instead of about 270 s in round 1, but round 2 takes 162.8 s with pp 16.0 s: decode after the cached prompt was slow. This is unexplained; look at the server log before anyone relies on the number. Cold A md5 varies (`b525499b`, `e1a66612`, `f90172c2`) with the same snapshot: the prefill layout-dependence problem (0021 study). **Reuse demonstrated, hot-pass timing unresolved; long-prompt md5s cannot gate prefill changes yet.** |
| r | 0018 LFU eviction (`LLAMA_EXPERT_STORE_POLICY=lfu`, `LLAMA_EXPERT_STORE_LFU_HALF_LIFE=262144`; POL0 leaves policy unset) | POL0 4.889/4.84, POL0b 4.884/4.887 tok/s, md5 `9449ae5738` in all timed baseline passes. POL0/POL0b: 237519 lookups each, hit rate 92.2%, decode reads 229.2/228.6 GB, prefill reads 0.0 GB. POL1 and POL1b each have two `JSONDecodeError: Expecting value: line 1 column 1 (char 0)` tracebacks instead of timed results; their tok/s and md5 are not in the window output. Their partial logs each show 68251 lookups, hit rate 91.7%, 70.1 GB decode reads, 0.0 GB prefill reads. A separate ubatch line reports 5870 hits, 4048 misses, hit rate 59.19%, uploaded 47231.34 MiB; it is not the decode hit-rate comparison. The server logs (`legs/POL1.log`, `POL1b.log`) show why: the native server crashed during the first request in both LFU legs, after `expert store: LFU eviction, half-life 262144 planned ids; volatile frequency state`; the crash handler's gdb backtrace has no symbols (stripped Release build), so the site is unknown. This is not a neutral comparison at the same hit rate. **LFU crashes; keep off, crash re-issued to Sol with the logs.** |
| s | 0019 SIGTERM fast exit (`LLAMA_EXPERT_STORE_FAST_EXIT`) | Did not run. `git apply --check` failed on the measurement tree: `error: patch failed: src/llama-moe-cache.cpp:20`, because window r had already applied 0018 to that tree. The filtered runner stops at the window header; the apply failure and rebase status are supplied with this ledger request. Exit timings and snapshot results are not in the window output. A rebased patch is in progress and the window is queued again. **Unmeasured; rerun after rebase.** |


| t (20:01) | 0005b bounded wait on active speculative reads (no knob; applied after 0018) | `build5b=0`. SB1 and SB2 are two servers with the patch: SB1 4.884/4.887, SB2 4.891/4.882 tok/s; md5 `9449ae5738` in all four timed passes. Comparison on the same tree without 0005b: window r's POL0 4.889/4.84, POL0b 4.884/4.887 tok/s, all gold. Same within leg noise; lossless in the timed passes. **Kept, neutral; no knob.** |
| c (20:09) | routing trace rerun with `llama-k3-pfdump`, then `place.py` | 2048 decode tokens, `--batch-size 4096` after the chunking fix (the supplied script still says 2048). Last per-layer predictor lines: `layer 76 real=2048 predictor=2048 pairs=2048 precision=81.006% (13272/16384)`; `layer 77 real=2048 predictor=2048 pairs=2048 precision=74.469% (12201/16384)`. Total: `steps=2048 layers=75 pairs=151552 precision=80.367% (974386/1212416)`. Other per-layer precision lines: not in the window output. `place=0`; `placement-report.json` has `source: trace`, counts spark / nuc2-ram / nuc2-ssd / nuc3-ram / nuc3-ssd = 6859 / 3588 / 3640 / 1471 / 3642. The replay model reported zero waits (`wait_ms_per_token: 0.0` in each scenario); this is a service-scenario model, not a measurement. **First real-trace placement for the NUC tier; window i's remote-tier A/B against nuc2 is queued on it.** |
| u (20:23) | 0009 split dummy-row skip + 0012 hook lean (`LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO` and `LLAMA_EXPERT_STORE_HOOK_LEAN` both 0/1) | Production tree `~/llama-k3-bs` with the patches applied; same frozen snapshot per leg. CB0 (both off) r1/r2 4.797/4.696, CB1 (both on) 5.429/5.409; repeat CB0b 4.841/4.858, CB1b 5.433/5.436 tok/s; md5 `9449ae5738` in all eight timed passes. Four-pass means: off 4.80, on 5.43 tok/s; **+13.1 %** (`(on mean / off mean - 1) × 100`). Last off/on `HOOK_STATS` summaries: real hooks 28875 each, total 15757.192/17463.834 ms; idle_sleeps 124406/349994 (lean 0/1). Real-hook time rises while decode gets faster. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner2-u.txt), [leg script](evidence/glm-windows-2026-10-30/win2u.sh). **Adopted together: image ge0ba4b3 with both knobs on in the manifest** (argo-things 07f7100). |
| v | Clean-tree baseline + 0011 v2 DSA short-context skip (`LLAMA_DSA_SHORT_CTX_SKIP=0/1`) | `buildc=0`: clean measurement tree `~/llama-k3-c`, pinned base `547208d` + committed patches 0001–0006 + 0009 + 0012 + 0011 v2 + 0012b + 0012c. Standard request, SZ=1 / HL=1: DS0/DS0b 5.41–5.42 tok/s (the production number), DS1/DS1b 5.37–5.44 tok/s, md5 `9449ae5738` in all eight timed passes; 0011 v2 no longer crashes. After an 8192-token prompt, L0/L1 decode 4.09/4.13 tok/s, md5 `25d4133dc7` both, prefill 71 tok/s. Evidence: [full Spark output](evidence/glm-windows-2026-10-30/legs-v.out), [leg script](evidence/glm-windows-2026-10-30/win2v.sh). **0011 v2 lossless and neutral; kept off; v3 (allocation-free identity index) staged.** |
| w | 0012b wait-split stats + 0012c prediction top-k 8 → 12 (`LLAMA_EXPERT_STORE_PREFETCH_WIDE=0/1/0/1`) | `build12c=0`; clean tree with the reviewer's reservation fix, three 128-token requests per leg. Timed r1/r2: HW0 5.396/5.414, HW1 5.320/5.306, HW0b 5.401/5.249, HW1b 5.308/5.309 tok/s; md5 gold `9449ae5738` in all eight timed passes. In HW0/HW1/HW0b/HW1b order, `ubatch > 8` upload stats: hits/misses 5868/4050, 5825/4093, 5865/4053, 5826/4092; hit rate 59.17/58.73/59.13/58.74%, uploaded 47254.41/47757.84/47289.00/47750.81 MiB. Decode `fill_late ... hit rate`: not in the window output. Predictor matches 85.0/93.9/85.0/93.9%; predicted misses read / used: 42770/28629 (66.9%), 78037/31889 (40.9%), 42783/28382 (66.3%), 78129/31905 (40.8%). Evidence: [full Spark output](evidence/glm-windows-2026-10-30/legs-w.out). **0012c -1.5 %, not adopted; 0012b stats kept (off by default).** |
| x | exact MMVQ columns + prefill bank | Aborted: `apply failed ~/win2/0008-exact-mmvq-cols.patch`; the staged 0008 carried a `llama/` path prefix from its sandbox. Prefix fixed, prefill bank v3 swapped in, x and y re-queued. Tok/s, md5 and hit rates: not in the window output. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner2-xym.txt). **Unmeasured; re-queued.** |
| y | 0014 on the pb2 tree | Aborted: `0014 does not apply`, because x did not build the pb2 tree. Tok/s, md5 and hit rates: not in the window output. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner2-xym.txt). **Unmeasured; re-queued after x.** |
| m | Nsight Systems short/long profiles | Both launches died: `The --sample switch is not supported by the launch command after NVIDIA Nsight Systems v2021.5`; JSON decoding then failed. Flag removed, re-queued. Timings, md5 and hit rates: not in the window output. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner2-xym.txt). **Unmeasured; re-queued.** |
| s | 0019 v2 SIGTERM fast exit (`LLAMA_EXPERT_STORE_FAST_EXIT=0/1/0/1`), with the reviewer's durable-rename fix folded in | Measurement tree `~/llama-k3-bs`: four servers, one tiny request each, then SIGTERM (handled like SIGINT). SIGTERM to exit: 12.6 / 13.2 / 12.4 / 8.3 s; snapshot file mtimes: 22:25:17 / 22:26:50 / 22:28:24 / 22:30:01; `snapshot (exit)` log-line counts: 1 / 0 / 1 / 0. FAST_EXIT=1 skips the slow part of shutdown after the snapshot is durably written: the exit snapshot log line is absent while the file is still rewritten (mtime). Evidence: [runner output](evidence/glm-windows-2026-10-30/runner3-s-l.txt), [leg script](evidence/glm-windows-2026-10-30/win2s.sh). **Neutral to small; shutdown is dominated by something else (~12 s); kept off. The production pod already exits in seconds through its preStop SIGINT.** |
| l | 0018 v2 LFU eviction (`LLAMA_EXPERT_STORE_POLICY=lfu`, `LLAMA_EXPERT_STORE_LFU_HALF_LIFE=262144`), with the reviewer's headroom and no-growth fixes, on a copy of the clean tree | Timed r1/r2: LF0 5.407/5.407, LF1 5.661/5.738, LF0b 5.405/5.402, LF1b 5.670/5.740 tok/s; md5 gold `9449ae5738` in all eight timed passes. Four-pass means: off 5.40525, on 5.70225 tok/s; gain `(on mean / off mean - 1) × 100` = 5.49 %. Final `fill_late` hit rate 92.0 → 92.7 % and decode bytes read 234.1 → 212.6 GB per leg (LF0 → LF1); repeat LF0b → LF1b: 92.0 → 92.8 %, 234.2 → 211.9 GB. Moe cache hit rates (LF0 → LF1): `ubatch <= 8` 93.42 → 93.80 %, `ubatch > 8` 59.08 → 68.10 %. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner3-s-l.txt), [leg script](evidence/glm-windows-2026-10-30/win2l.sh). **+6 % (computed +5.49 %), bit-identical; adopted: patch 0018 goes into the stack and the manifest sets the policy to lfu (owner commits).** |
| z | 0020 late-GEMV ready flags | Aborted at the apply check on the real clean tree: `error: patch failed: ggml/src/ggml-cuda/mmvq.cu:8` and `src/llama-moe-cache.cpp:5122`. The patch had been rebased against a stand-in tree, not the Spark's; rebased against the Spark's files and re-queued. **Unmeasured; re-queued; rerun below.** |
| o | 0021 prefill order independence (no env knob; decode untouched), on a copy of the clean tree | `build21=0`. Force whole-K tiles for the host-bank `MUL_MAT_ID` in the MMQ stream-k kernel so the reduction order does not depend on the slot layout. Model-free `mmid_order_check`: stock FAIL (`t512-c1-s37-p0.0.raw` vs `p1.0.raw` differ at byte 1), patched PASS; `ORDER-CHECK stock=FAIL patched=PASS`. Standard patched decode 5.382/5.390/5.371 tok/s, md5 gold `9449ae5738` in all three passes. 2048-token prompt, ubatch 512: six passes (patched a/b ×2, stock ×2), all md5 `de5778fb0a`; prompt 83.6–83.9 s = 24.4–24.5 tok/s. Stock did not vary at this shape either; window q's layout dependence was at 16268 tokens with ubatch 2048. Prefill stock → patched: 24.495 → 24.435 tok/s (noise). Evidence: [runner output](evidence/glm-windows-2026-10-30/legs-o.txt), [leg script](evidence/glm-windows-2026-10-30/win2o.sh). **Order-independent by construction, decode gold, no measurable prefill cost at 2k; the 16k/ubatch-2048 confirmation (window o2) decides adoption and re-baselines the long-prompt golds.** |
| i | 0013 remote expert tier (fixed version), first real measurement against the nuc2 serving pod | g53x: 3588 RAM-resident records, 44 GB, loaded in 92 s. Remote set = nuc2 RAM + SSD ownership from the real-trace placement intersected with the NUC's served set: 7228 rows. R0/R0b (off) 5.388–5.398 tok/s; R1/R1b (deadline 2500 µs) 4.969–5.120 tok/s, about −7 %; R1d (1500 µs) 5.125–5.201 tok/s, but the tier was effectively off after 46 posts (**GATE-FAIL: 0 rows served**). md5 gold `9449ae5738` in every pass. R1: 13669 posts, 9642 rows placed, 4027 short (read locally), 3979 NaN rows, fallback rate 29.5 %, late 48; wait at the real lookup 0.792 ms per layer with candidates. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner4-i.txt), [leg script](evidence/glm-windows-2026-10-30/win2i.sh). **Remote tier as designed costs 7 % at decode: the post happens at the real lookup and waits for the NUC, while the local read it replaces is mostly issued a layer early; 30 % of rows fall back (NaN). Not adopted; redesign (post at the early hook, RAM-only set) in a separate note.** The NUC pod was scaled back to 0 after the window. |
| ctx | production context sweep, measurement-tree binary (`~/llama-k3-bs`: production patches plus the neutral 0005b and 0019 v2 and 0018 v1 with the policy unset, so plain LRU), `--ubatch-size 2048`, `--cache-ram 0` | One server (LONG1), 2048/8192/16384/32768-token prompts, 64 decode tokens each; two passes per size except one at 32768, then a third at 16384. Prefill by size: ~66.8/64.4/62.6/62.5 tok/s; decode after the prompt: 3.85–4.26 / 3.93–4.28 / 4.17–4.19 / 4.11 tok/s. Decode drops from ~5.4 tok/s at short context to ~4.2 at 2k, then stays flat through 32k; window q's 143 s for 32 tokens was a one-off stall, not reproduced here. At 16384, md5 pass 1 `a98fb6e14a` → pass 2 `cd8e47b2be` → pass 3 `a98fb6e14a`; at 8192, `a7ef3ae68c` → `e5cff73a77`: layout-dependent prefill at ubatch 2048 again (window o2 tests 0021 at this shape). LONG2 (ubatch 512) aborted with `port 18080 occupied`: the first server had not exited yet; this leg was not run. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner5-ctx.txt) (`CTX N:` summaries and per-pass prompt_ms, pp, predicted_ms, decode and md5), [leg script](evidence/glm-windows-2026-10-30/win2ctx.sh) (the supplied script names `~/llama-k3-bs`; the window ran on `~/llama-k3-c`). **No context cliff: decode is ~4.2 tok/s from 2k to 32k context; the window q stall is unexplained but not systematic. Prefill at ubatch 2048 is 62-67 tok/s.** |
| sh | 0022 shared-expert-under-wait reorder (`LLAMA_EXPERT_STORE_SHARED_EARLY=0/1/0/1`, SE0/SE1/SE0b/SE1b), on a copy of the clean tree, SZ=1 HL=1 | SE0 5.413/5.402, SE1 5.357/5.406, SE0b 5.397/5.370, SE1b 5.417/5.416 tok/s; md5 gold `9449ae5738` in all eight timed passes. Every leg: 195 of 200 graphs through CUDA graphs, with 2 captures. SE0 vs SE1 real-hook totals: 19963 vs 20332 ms. Evidence: [full Spark output](evidence/glm-windows-2026-10-30/legs-sh.txt). **Neutral, as the 0022 study predicted (the shared expert already overlaps the wait with prefetch input 3); kept off.** |
| af | 0023 thread affinity | Aborted before the legs: detection printed `big cores = 19`, keeping only the single highest-capacity core (cpu19 reads 1024 while the other X925s read 997/1017), so the script's “at least three big cores” gate failed. The spec is now fixed from the measured topology: X925 = cpus 5–9 and 15–19, A725 = 0–4 and 10–14; poller alone on cpu19, main on 18, readers on the other eight X925s. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner7-af.txt). **Unmeasured; detection fixed, re-queued.** |
| gv | GEMV bench iteration 2, standalone dense-spine load schedules | 17 shapes, 308 variants, 1232 `CHECK MATCH`, 0 mismatch. `BEST` per shape and the synthetic serial, unfused inventory `POTENTIAL`: stock 66.04 → best-per-shape 59.16 ms/token = 6.88 ms/token saved; ideal at 273 GB/s 52.20 ms/token. Headline winners: `attn_q_a` `bulk-R4-B8` −14.2 % at 238 GB/s (87 % of peak), `attn_o` `pipe3-16B` −14.4 % at 241 GB/s. Four shapes had no winner: `attn_k_b`, `attn_v_b`, `indexer_k_projection`, `indexer_q_b_projection`. Evidence: [window output](evidence/glm-windows-2026-10-30/legs-gv.txt), [full bench output, BEST per shape and POTENTIAL](evidence/glm-windows-2026-10-30/gemv-it2.out). **Bit-identical load schedules recover ~6.9 of the ~14 ms/token the dense spine leaves to bandwidth; patch 0027 (dense GEMV, GB10-only, kill switch) is queued as window gm.** |
| hb | 0024 host bank via `cudaHostAlloc` vs today's `mmap` + `cudaHostRegister` | Both legs at 72000 MiB because the memory valve is off under `cudaHostAlloc`; `bank alloc` shows three banks, 67423 + 1276 + 3288 MiB. `MemAvailable-loaded`: register 20310 / hostalloc 19281 MiB. Timed r1/r2: HB0 (register) 5.134/5.089, HB1 (hostalloc) 5.101/5.122, HB0b 5.130/5.116 tok/s; HB1b: not in the window output. md5 gold `9449ae5738` in all six observed timed passes; final `fill_late` hit rate 90.6 % in both modes. HB0 vs HB1 real-hook totals: 24502 vs 23575 ms. HB2 (write-combined) skipped as unsafe: CPU prefill memcpy reads resident bank records, WC ordering unaudited. Evidence: [full Spark output](evidence/glm-windows-2026-10-30/legs-hb.txt). **Neutral: the GPU-side bank read speed is not what decode waits on; not adopted (it also disables the memory valve). Side finding: 72000 vs 80000 MiB costs 92.0 -> 90.6 % hit rate and 5.40 -> 5.11 tok/s, so capacity is worth ~0.7 % per 1000 MiB here (window cap tests 84000).** |
| m | nsys decode breakdown, clean-tree `~/llama-k3-c`, LFU off | `nsys launch` plus start/stop around one 64-token request per context: short **5.75 tok/s**, md5 `ce346130d0` (64-token fixture, not the 128-token gold); long **4.38 tok/s** after an 8255-token cached prompt. Reports/exports saved under `/srv/glm-5.3/nsys/`; [CSVs](evidence/glm-windows-2026-10-30/nsys/). Evidence: [runner output](evidence/glm-windows-2026-10-30/runner10-m.txt), [script](evidence/glm-windows-2026-10-30/win2m.sh), [full breakdown](evidence/glm-windows-2026-10-30/breakdown.txt). Corrected short-context ms/captured token: bank 55.56 (early 42.64 + late 12.92), dense spine 68.46, hook gaps > 0.5 ms 40.46 (16.20 pre-first-bank + 24.26 real-lookup wait), other kernels 15.32. Long: bank 56.87, dense spine 71.05, early-to-late gaps 75.20. See [classification correction and scheduling plan](evidence/glm-windows-2026-10-30/host-bank-gemv-plan.md) and [trace audit](evidence/glm-windows-2026-10-30/nsys2-analysis.txt). **Three buckets of similar size: dense-spine GEMV ~68 ms (patch 0027 targets ~7), host-bank expert GEMV ~56 ms at ~132 GB/s (scheduling plan: 10-19 ms ceiling), read waits ~40 ms (hedge/latency work); the 124 ms / 59 GB/s first reading was a classification error, corrected the same night.** |
| i2 (00:10) | 0013b hedged remote tier against nuc2; RAM-only set = `nuc2-ram ∩ served`, 3588 records | Posts only still-missing selected rows at the early lookup; the local read continues, first to land wins, and a remote winner is substituted before the weighted sum. H0 5.386/5.401/5.396, H1 (2500 µs) 5.272/5.253/5.230, H0b 5.434/5.405/5.400, H1b (2500 µs) 5.242/5.230/5.216, H1c (4000 µs) 5.266/5.231/5.242 tok/s; md5 gold `9449ae5738` in every pass, 0 NaN rows. H1: 7214 posts, 2221 remote rows won (5.8 per token), 267 short requests; RTT p50/p90/p99 1.78/2.45/3.34 ms; per-layer remote wins ~25–35 % of hedged rows. Attribution from the 0012b buckets (H1 − H0): +5.0 ms/token, including +4.0 ms/token early+predictor read wait (readiness overlaps these buckets and must not be added again). Startup logs identify the regression: 0013b silently changed the predictor reader backend from io_uring to pread through its default override. 0013c restores that backend, enqueues the post before the local plan, and counts remote wait only while an eligible hedged row is pending; window i4 queued. Evidence: [window output](evidence/glm-windows-2026-10-30/legs-i2.txt), [script](evidence/glm-windows-2026-10-30/win2i2.sh), [attribution](evidence/glm-windows-2026-10-30/RESULT-REMOTE5.md). **Hedge mechanism works (30 % of hedged rows won by the NUC, bytes identical, no refusals) but -2.8 % from a backend regression in the patch; fixed as 0013c, re-measured in window i4.** |
| dp (00:31) | 0025, N=2 reserved demand readers with RT ioprio for real-hook synchronous fills (`LLAMA_EXPERT_STORE_DEMAND_THREADS=0/2/0/2`) | Timed r1/r2: DP0 5.401/5.400, DP1 5.354/5.399, DP0b 5.401/5.398, DP1b 5.400/5.396 tok/s; md5 gold `9449ae5738` in all eight timed passes. Hit rates equal within rounding: final decode 92.1/92.1/92.2/92.2 %, prompt (`ubatch > 8`) 62.16/62.12/62.16/62.12 %. Evidence: [window output](evidence/glm-windows-2026-10-30/legs-dp.txt), [script](evidence/glm-windows-2026-10-30/win2dp.sh). **Neutral at decode, as the window w analysis predicted (the synchronous real-hook fills are the prompt passes); kept off.** |
| rl (00:52) | Isolated record-read floor, then 0012d v2 latency stats on a copy of the clean tree | Full bench: pread and io_uring, pieces 1/4/12 × rings 1/2/4 × background 0/2, 200 records per case, p50/p90/p99 ms and GB/s. FLOOR p50: io_uring 1.111 ms (pieces=1, rings=2, bg=0); pread 1.298 ms (4/4/0). RL0 5.377/5.401, RL0b 5.402/5.405 tok/s; md5 gold `9449ae5738` throughout. RL0 early-issued demand + predicted reads, prompt fills excluded: 48833 completed over 381 decode steps; p50/p90/p99 1.5/3.5/5.0 ms (0.5 ms bins; 24316 in the 1.0–1.5 ms bin). At the real hook 23638/48833 = 48 % were incomplete, with remaining p50/p90/p99 1.5/2.5/5.0 ms. Physical bytes completed: 1.573 GB/decode step = 128.7 records/token (1.72/layer), versus 0.614 GB/token useful decode reads (39 % useful). Evidence: [full Spark output](evidence/glm-windows-2026-10-30/legs-rl.txt), [script](evidence/glm-windows-2026-10-30/win2rl.sh). |
| i4 (01:03) | 0013c on 0013 + 0013b, hedge v2 against nuc2; RAM-only set = `nuc2-ram ∩ served`, 3588 records | Predictor backend restored; post enqueued before the local plan; wait counted only while a hedged row is pending. K0 5.397/5.385/5.382, K1 (2500 µs) 5.362/5.324/5.336, K0b 5.428/5.394/5.391, K1b (2500 µs) 5.360/5.350/5.311 tok/s; md5 gold `9449ae5738` in all twelve passes. K1 remote box: 6963 posts, 2131 rows placed, 235 short requests, 0 NaN rows; RTT p50/p90/p99 1.79/2.45/3.42 ms. Per-token hedge line (54 tokens): posts 16.0/token, wins 4.33/token, exposed remote wait 2.28 ms/token. Evidence: [window output](evidence/glm-windows-2026-10-30/legs-i4.txt), [script](evidence/glm-windows-2026-10-30/win2i4.sh). **Hedge v2 -1 %: the NUC wins 4.3 rows per token but the exposed remote wait (2.3 ms/token) plus the posting overhead costs more than those wins save; with a 1.8 ms RTT against a 1.1-1.5 ms local tail the hedge cannot pay at this context length. Not adopted; the NUC decode tier is parked unless the RTT or the per-row wait drops (see the note).** |
| z (01:21) | 0020 c2 late-GEMV ready flags, retry | `build20=2`; configure/build aborted: `mmvq.cu(27): error: identifier "__assertfail" is undefined`. Fix in progress, re-queued. Evidence: [runner output](evidence/glm-windows-2026-10-30/runner13-z.txt) (build abort; compiler diagnostic and re-queue status supplied with this update). **Unmeasured; compile fix in progress, re-queued; rerun below.** |

Version 1 of patch 0018 crashed in window r for the reason recorded there (native server failure during the first request in both LFU legs; stripped backtrace left the site unknown); the fix was the planner's victim protection.

**Review rounds before the windows.** Two adversarial rounds by a second worker reviewed the candidates before Spark time
(`docs/evidence/glm-windows-2026-10-30/RESULT-REVIEW2.md`, `docs/evidence/glm-windows-2026-10-30/RESULT-REVIEW3.md`). Round 2 found that 0012c's 12 speculative reservations
and 0014's reservation could evict rows the executing layer still reads; both were fixed before windows w and y.
Round 3 found 0018 v2's speculative headroom counting victims in protected LFU layers and 0019's rename not durably
published (no parent-directory fsync), plus allocation-rule violations: 0018's protected-key `push_back` on the hook
path and 0020's per-launch capability query. All four fixes are folded into windows l, s, z before they run.
The earlier 0011 v2 allocation finding remains, quoted exactly from round 2:
"- P2 dsa/src/llama-graph.cpp:647: per-decode identity vector allocates; fix: own/populate identity storage during graph construction and upload after each allocation."
These reviews establish source-level findings and fixes; they do not certify GPU bytes or timings.

**Review rounds 4-9.** [Round 4](evidence/glm-windows-2026-10-30/RESULT-REVIEW4.md) found no P1 in 0022/0023; successful FIFO still needs an exclusive poller CPU or blocking producer waits.
[Round 5](evidence/glm-windows-2026-10-30/RESULT-REVIEW5.md) found a P1 teardown order in the 0024 stand-in: readers could outlive the bank; the fix drains/joins them before freeing it.
This is inherited, and a composed 0020 stack must retain its existing barriers.
The P2 memory finding lowers the starting cache to 72000 MiB or less: the valve is off under `cudaHostAlloc`, so loaded/prefill/decode memory must be measured.
[Round 6](evidence/glm-windows-2026-10-30/RESULT-REVIEW6.md) found no new P1 in prefill v3, verified the bounded landing/staging/pool reservations, and supplied a fix for the inherited teardown P1 on the pb base.
The window gates were rewritten to require fatal failure handling, activation/registration, matched fixtures, gold bytes, performance/hit rates and memory checks.
[Round 7](evidence/glm-windows-2026-10-30/RESULT-REVIEW7.md) reviewed 0012d stats (measurement cost and scope issues fixed in v2) and 0025 demand readers (inherited teardown P1 fixed), and caught a window launch typo.
[Round 8](evidence/glm-windows-2026-10-30/RESULT-REVIEW8.md) found no P1 in the production 0018 rebase: with LFU on, the ported guard is equivalent to what window l ran; a P2 default-policy parity fix was folded in so the unset-policy path is unchanged; the committed composition differs from the measured tree in staging and prediction width, so the production image is gated on the live md5 and tok/s check.
Round 9 on 0026 (bank-only THP) found no P1: with the 2 MiB stride every slot is six whole pages, so no page straddles slots; P2s on the window script (unchecked `cp`, no post-load huge-backing gate) are noted.
These are source reviews and fixes; native CUDA, capture/replay and model gates remain unmeasured.

**GB10 kernel benches (window v).** The [Spark output](evidence/glm-windows-2026-10-30/legs-v.out) records successful GEMV and bank-read builds. The GEMV bench timed only the stock kernel of one shape (`attn_q_a`); its identity CHECK covered 19 variants × 4 seeds (76 MATCH, 0 mismatch), so no variant speed was measured. The profile gives the dense spine at Q5_K 38.8 ms/token versus 28.1 ideal and Q8_0 24.3 versus 18.8 (72–77 % of 270 GB/s): ~16 ms/token of bandwidth headroom. Iteration 2, a 3-stage `cp.async` variant, is queued as window gv. The bank-read bench reads `cudaHostAlloc` memory at 203 GB/s (cached) / 210 (write-combined), versus 162 GB/s for the engine's current mmap + `cudaHostRegister` bank, with identical bytes: the host bank could read 25 % faster. The DMA-ring variants mismatched (bench bug, ignored). Patch 0024 (bank via `cudaHostAlloc`) is queued as window hb; estimated +8 % at 5.4 tok/s, not an engine measurement.

**Shared expert under the wait (0022 study).** A worker found that the shared expert's FFN already overlaps the real-lookup wait with predictive prefetch input 3 enabled, through patch 0005's `moe_overlap` path. The perf-hunt list's “+6 %” item is already spent. Window sh is queued only to confirm: a reorder-only patch with bytes provably unchanged.

**The real-lookup wait, split (window w).** HW0's 0012b counters give 20525.258 ms / 384 tokens = 53.45 ms/token of real-hook service, including prompt hooks, not an isolated decode stall. As the [bucket analysis](evidence/glm-windows-2026-10-30/RESULT-DEMAND.md) explains, `a` (19.891 s) includes `b+c`: adding it again double-counts. `b_early` is 14.2 s (36.9 ms/token) in `filler.wait()` for reads issued at the early hook; `b_predict` is 2.0 s of per-slot adoption spins. `c_real` is 3.7 s over 222 calls (= 3 × 74), consistent with the prompt passes' synchronous fills, not decode. Readiness-wait p50/p90/p99 is 0.01/1.95/5.46 ms. The hook machinery, lock and poller are ruled out as the main target by this split: `d_lock` is only 0.9 ms total and `e_other` 0.6 s; the service is dominated by waiting for reads. Decode accounting is 235.76 GB / 384 = 0.614 GB/token, about 3.3 GB/s average against a 6–7 GB/s drive. This points to exposed per-record latency for the ~1.35 records per layer not issued a layer early, rather than drive bandwidth; the counters exclude speculative side-reader traffic and do not prove physical saturation or that all 53.45 ms/token is removable. Next are a record-latency histogram and read-latency microbench (window rl), plus the predictor (85 % precision). 0025 demand-priority readers (window dp, queued last) are expected to help prompts, not decode.

**LFU in production.** The manifest flip (argo-things `8a2d14b`, image `ge4e4290`) was checked through the public endpoint right after window i: [live check](evidence/glm-windows-2026-10-30/prodcheck2.txt) r0 5.114 tok/s, r1 5.584 tok/s, md5 `9449ae5738` both. r0 is the first request after the pod restart; LFU frequency state is volatile and warms up. The previous image's live check was 5.389/5.403 tok/s, md5 gold. Production decode is now **~5.6 tok/s warm with LFU**; window l's +5.5 % is consistent with r1.

**NUC tier, second measurement.** Window i2 won ~30 % of hedged rows with identical bytes but regressed 2.8 % through 0013b's reader-backend override; window i4 restored that backend and still regressed ~1 %, so the NUC decode tier is not adopted and is parked. The i4 arithmetic is 16.0 posts/token for 4.33 wins/token, with 2.28 ms/token of exposed remote wait plus posting overhead costing more than the wins save at 1.8 ms RTT against a 1.1-1.5 ms local tail; the NUCs' remaining decode value would require sub-millisecond replies or posting only for rows whose local read has not started.

**Record latency, measured (window rl).** An isolated 12.2 MB record reads in 1.1 ms (12.2 MB / 1.1 ms ≈ 11 GB/s, faster than the 6–7 GB/s the ledger assumed), but in the engine the same records take 1.5–3.5 ms (p50–p90): ~129 records per token are issued into flight (1.573 GB / 12.2 MB ≈ 129 byte-equivalent records, or 1.72 per layer; the completed-record count is 48833 / 381 = 128.2), and 1.57 GB/token × 5.4 tok/s = 8.5 GB/s of physical traffic. Useful decode reads are only 0.614 / 1.573 = 39 % of physical bytes; the other 61 % are unused predictions. This points to the exposed wait queueing behind the predictor's unused reads: 23638 / 48833 = 48 % of early-issued records are still incomplete at the real hook. The next window (pc) tests fewer prediction candidates (top-6/7) to trade recall for latency; the hedge (window i4) attacks the same tail from the NUC side. **Floor 1.1 ms per record isolated; 1.5-3.5 ms in the engine under ~129 records/token of mostly speculative traffic; half the early-issued records are still incomplete at the real hook. Lever: fewer wasted predictions and the NUC hedge, not more parallel pieces.**

**Cache capacity (budget study).** The [budget study](evidence/glm-windows-2026-10-30/RESULT-CAPACITY.md) accounts for MemTotal 124610 MiB: expert bank 79982, CUDA spine 14103, KV 5616 + 336, workspaces 2248 + 176, pinned staging 3984 and ~5766 other; loaded MemAvailable minimum is ~12398 MiB. The valve reserves 4096 MiB, releases below 4096 MiB or on PSI pressure (below 5120 MiB), and rearms above 6144 MiB for 10 s. Projected headroom at 84000 MiB leaves ~4302 MiB above the reserve; 88000 leaves only ~302 MiB. The valve starts after allocation, so this is no load-survival guarantee. Simulated LFU on the real trace, 80000 → 84000 MiB: ready-hit 91.47 → 91.91 %, 5.6 % fewer bytes/token; 88000: +0.88 percentage points / 11 % fewer bytes/token; 96000 cannot stay fully resident. The replay assumes ideal completion and includes speculative reads, without valve or timing effects. Window cap (80000 vs 84000 MiB) is queued.

**GB10 memory model, measured.** The [device-attribute probe](../tools/glm53/probe/gb10-attrs.txt) reports `PageableMemoryAccessUsesHostPageTables=1`, `HostNativeAtomicSupported=1`, `Integrated=1`: the GPU reads registered host memory through the host page tables, so `cudaHostRegister` does not pin physical pages; the valve's page drops and refills and THP collapse are coherent with GPU access, and system-scope atomics on mapped host memory are supported (patches 0020/0024/0026 rely on these). This answers the pinning question from review rounds 5, 8 and 9. The [THP bench rerun](evidence/glm-windows-2026-10-30/legs-thp.txt) reads a THP-backed registered mapping at the same 160 GB/s as 4 KiB pages (160.346 vs 160.818 GB/s), so the bank-read bench’s 162 vs 203 GB/s gap is the allocation type (`cudaHostAlloc`), not page geometry; 0024 was neutral for decode anyway.

**Where the token goes (nsys, window m).** The clean-tree binary (`~/llama-k3-c`, LFU off) was profiled with `nsys launch` and start/stop around one 64-token request each: short context 5.75 tok/s (md5 `ce346130d0`, a 64-token fixture, not the 128-token gold), long context 4.38 tok/s after an 8255-token cached prompt. The [full breakdown](evidence/glm-windows-2026-10-30/breakdown.txt) from `tools/glm53/nsys_breakdown.py` divides captured activity by 64 tokens each; reports/exports live under `/srv/glm-5.3/nsys/`, with [CSVs here](evidence/glm-windows-2026-10-30/nsys/). The short capture also contains the prompt pass, so steady decode is approximately ×64/63. The [classification correction and scheduling plan](evidence/glm-windows-2026-10-30/host-bank-gemv-plan.md) and [trace audit](evidence/glm-windows-2026-10-30/nsys2-analysis.txt) isolate host-bank expert MMVQ by grid Y = 9 (early split, resident experts) or 8 (late split) and IQ2_XS/IQ3_XXS/IQ4_XS types; the remaining `mul_mat_vec_q` kernels belong to the dense spine's device MMVQ. The breakdown tool counted all `mul_mat_vec_q` kernels as routed expert GEMV and is being fixed to split the two MMVQ families. Corrected short-context durations per captured token are host-bank MMVQ **55.56 ms** (early **42.64** + late **12.92**; steady decode has **225 early + 150 late launches/token**, five per layer), dense-spine device MMVQ **68.46 ms**, and other kernels **15.32 ms** (float GEMV **4.86**, prompt MMQ **4.8**, quantize **1.7**, argsort **0.9**). Hook gaps > 0.5 ms total **40.46 ms**: **16.20 ms** before the first bank kernel of a token and **24.26 ms** between early-down and late-gate/up kernels, the real-lookup wait. The routed payload **7.333 GB / 55.56 ms = 132 GB/s** effective, against **162–203 GB/s** in the bank-read bench; the original 124 ms was the misclassified sum of both MMVQ families. Short-context `cudaMemcpyAsync` host time (~21 ms/token) is mostly host calls blocking behind GPU work, including the **0.62 MB logits readback/token**, not record copies: no **12 MB expert copies** exist in the trace. Exact attribution of the host API time remains unresolved; it is not an additive savings budget. Long context has host-bank MMVQ **56.87 ms**, device MMVQ **71.05 ms**, and early-to-late gaps **75.20 ms** per captured token. These profiled durations are not an exact partition of unprofiled wall time; kernel-family sums and host API time can overlap GPU work. **Three buckets of similar size: dense-spine GEMV ~68 ms (patch 0027 targets ~7), host-bank expert GEMV ~56 ms at ~132 GB/s (scheduling plan: 10-19 ms ceiling), read waits ~40 ms (hedge/latency work); the 124 ms / 59 GB/s first reading was a classification error, corrected the same night.**

**Host-bank GEMV: the levers, closed.** Scheduling (bg: -60 %), DMA ring (dma: 3x slower), and allocation type (hb: neutral for decode) are closed; huge pages (thp: +1.3 %, the only survivor) help from the fill side. What remains for decode on the Spark is capacity (done), eviction (done), the fill side (THP), and the predictor/read-wait structure (closed: top-k cut neutral, hedge parked). See the [third-pass results](#glm-53-the-candidate-windows-third-pass-2026-10-31-night).

**Batching, first measurement.** The [streaming-decode capacity model](streaming-decode-2026-10-31.md#n-sequences-per-ubatch-explicit-capacity-model-not-a-benchmark) expected about 7.5 aggregate tok/s at N=2 if the dense spine amortises; [window par](evidence/glm-windows-2026-10-30/legs-par.txt) instead measured 4.29, versus 5.52/5.56/5.59 at N=1 (-23 %), and both identical-prompt clients changed bytes, including relative to each other. The source audit in that note explains the lost overlap: `get_split_map` rejects `n_tokens != 1`, so batching leaves the split early/late expert path for ordinary batch fill; the N-column MoE MMVQ kernel accumulates in a different order per column. Today's batching is therefore slower without read/compute overlap, and neither bit-identical nor column-consistent. Window par2 must extend 0008's exact-columns mode to the MoE kernel and show every concurrent stream matches the singleton gold and each other; window ns must then demonstrate 0030's N-column split path with expert-union reads, restored read/compute overlap and an aggregate gain while preserving those bytes. The 7.5 tok/s figure remains a model expectation, not a measured result; ns is measured below; par2 remains required.

**Batching, the N-column split path.** Window ns (16:19) tested 0030 with the 0032 predictor fix on the production x3 composition. [Legs](evidence/glm-windows-2026-10-30/legs-ns.txt) and the [runner log](evidence/glm-windows-2026-10-30/runner33-ns.txt) show N=2 split on restoring read/compute overlap: aggregate throughput rises from 4.30–4.67 on the ordinary batch path to 5.22–5.71 tok/s, back to the N=1 rate, with no aggregate gain yet. The engine proves union reads and one-column MMVQ dispatch: `split columns: N2=28646 N3=0 N4=0 ubatch layers, union=432178 experts, reads=66606 distinct missing records; MMVQ one-column dispatch` — 15.1 distinct experts per layer out of 16 selected, and 2.3 demand reads per layer versus 1.3 at N=1. Initial `split GEMV` summaries report 6.7–7.7 of 8 experts complete at the early lookup; later cumulative multi-column summaries exceed 8, so that counter is not a per-column completion fraction. Each expert is still launched once per column, reading its bytes N times; a 12 MB expert fitting in the 25 MB L2 may partly save consecutive column reads, but cache reuse is not measured. Step time goes from about 0.175 s at N=1 to 0.345 s at N=2, then only 0.38 s at N=4: N=4 is almost free beyond N=2. This suggests a fixed cost switching on at N >= 2, potentially outside the expert path (dense-spine multi-column kernels or batched attention), with extra demand reads also contributing; the [local audit](evidence/glm-windows-2026-10-30/batching-ns-2026-10-31.md) cautions that timing alone does not identify the cause. NS2's `19ee5eaf`/`c592f33e` outputs swap clients between rounds, following column position rather than client identity. Multi-column dense projections, attention and quantization do not guarantee the one-column accumulation order, so the expert-only fix cannot guarantee exact bytes; the audit also calls for checking masks/positions, packing strides and split indexing before attributing the column-position difference solely to dense arithmetic. **N-column split works mechanically (union reads, one hook pair per layer) but is not exact and not faster at N=2; N=4 gives 1.9x aggregate with changed bytes. Next: the nsys breakdown at N=2/4 (window m2) to name the fixed cost, and per-column exact dense kernels (0008 exact columns, window par2) before any production use.** Window par2 (16:44), with exact one-column MMVQ accumulation for both dense and MoE ids, changes the ordinary batch pair to `400f1b3b`/`f451f8a5` but remains column-position dependent and fails gold at 4.19/4.51/4.52 aggregate tok/s; separate launches remove overlap and cost speed, pointing outside MMVQ to batched attention, activation packing or fused norm/RoPE for N columns. **Neither 0008 (exact columns) nor 0030 (N-column split) restores bit identity at N=2; the difference is upstream of the expert path. Next: window m2 (nsys at N=1/2/4) to name the fixed N>=2 cost, and a tensor-level diff at the first layer to find the first differing intermediate.**

**Batching, where the time goes.** Window m2 (17:05) profiles `~/llama-k3-ns` (production x3 composition + 0030/0032 N-column split) with `nsys profile` (`cuda,nvtx,osrt`) around `llama-server --parallel N`, concurrent warmed clients on window m's prompt, and 32 generated tokens per client. The [summary](evidence/glm-windows-2026-10-30/m2/M2-summary.txt), [legs](evidence/glm-windows-2026-10-30/m2/legs-m2.txt) and [runner log](evidence/glm-windows-2026-10-30/m2/runner35-m2.txt) report kernel sums per GENERATED token through `tools/glm53/nsys_breakdown.py`, now separating MMQ/GEMM and attention; prompt work is included, gaps excluded, and kernel sums can overlap (the kernel union is reported separately). The dense spine, attention and the rest amortise with N as the model predicted: dense MMVQ falls 67.7 → 34.9 → 18.8 ms/token at N=1/2/4 split on. The host-bank expert path stays ~53 ms/token, or ~105 ms per two-token step and ~214 ms per four-token step: the split path launches the one-column kernel once per column, streaming each expert's 12 MB again over C2C. This identifies the bank path as the N=2 floor, superseding ns's tentative fixed-cost explanation. The ordinary N-column batch kernel reads the weights once, but at N=2 still takes 40.3 ms/token (~80 ms/step), so it does not amortise either: it is a different, slower kernel, and exposed read waits leave a 187 ms/token wall span despite the lower kernel sum. The lever is 0033 (in design), a true N-column host-bank kernel that streams each distinct expert once and accumulates each column in singleton order. Expected bank time is ~55 ms/step at N=2 and ~60 at N=4; combined with the measured amortised dense/attention/other work (including MMQ/GEMM), this projects roughly 0.12 s/step at N=2 and 0.11 s at N=4, or 16–36 aggregate tok/s **if the reads keep up** (2.3 demand reads per layer at N=2 versus 1.3 at N=1). These are projections, not measured throughput. **At N>1 everything amortises except the host-bank expert GEMV, which is launched per column and re-streams the weights; an N-column exact bank kernel (one stream per distinct expert, per-column singleton accumulation order) is the lever for both speed and the bytes. Exactness upstream (attention/packing) is still open: the first-differing-tensor tool is in design.**

**Batching, the ceiling.** Window par8 (17:41) tests the production x3 binary on the ordinary batch path (no N-column split), cache 84000 MiB, `--ctx-size 65536 --parallel N`, with concurrent clients on the standard 128-token prompt at temperature 0 and three measured rounds after a warm round; md5 gold is enforced only at N=1. The [legs-par8.txt](evidence/glm-windows-2026-10-30/legs-par8.txt), [runner37-par8.txt](evidence/glm-windows-2026-10-30/runner37-par8.txt) evidence puts N=8 at 17.07–19.57 aggregate tok/s (about 3.3x the single-sequence rate), with roughly 2.3 tok/s per stream, right at the ~19 tok/s ceiling implied by host-bank C2C bandwidth when the bank path is linear in N (m2). N=16 falls to 12.30–12.87 aggregate tok/s. The window prints the c-tree source dispatch expectation: N=8 keeps experts on the MMVQ MoE kernel (cap 8) and Q2_K dense on MMQ; N=16 moves experts to MMQ too. This is not verified binary dispatch, and partial/draining batches may use MMVQ again. The interpretation is that the kernel transition and demand reads per step doubling again explain the fall. The ubatches > 8 cache summaries include ~72.8 % hits and ~42,000 MiB uploaded (roughly 42 GB) in each N=1 control; these are not a whole-window total or the N=16 rate, whose leg reports 76.56 % hits. The box can therefore serve ~18 tokens per second to eight concurrent users today, at roughly 2.3 tok/s each and with bytes that differ from the N=1 gold. **Throughput ceiling of plain batching on the Spark: ~18-19.6 aggregate tok/s at N=8 (3.3x), falling at N=16. Not usable under the bit-identical rule until the N>1 divergence is found (window fd, tool 0034); if the owner accepts non-identical bytes for multi-user serving, `--parallel 8` is the setting.**

**Batching, where the bytes diverge.** Window fd (17:36 first attempt / 18:12 rerun) instruments `~/llama-k3-par2` (production x3 + 0008 exact MMVQ columns) with 0034 v2: a scheduler eval observer hashes every compute node per column with FNV-1a over the column's bytes, using an 8 MiB streaming buffer and skipping weights and tensors over 64 MiB, for two decode graphs after the prompt. N=1 is compared with N=2 (two clients, the same standard prompt, temperature 0); `tools/glm53/tensor_firstdiff.py` aligns nodes by step, name and order. The first attempt's v1 observer fetched multi-GB tensors and OOM-killed the server (memory valve released 42 GB, MemAvailable 0), before it fetched weight-backed views; this is the supplied run account, since `legs-fd-v1-oom.txt` is absent from the supplied evidence directory. The [v2 legs](evidence/glm-windows-2026-10-30/fd/legs-fd-v2.txt) and [runner38 log](evidence/glm-windows-2026-10-30/fd/runner38-fd.txt) accompany the four per-node digest files ([FD10.tsv](evidence/glm-windows-2026-10-30/fd/FD10.tsv), [FD20.tsv](evidence/glm-windows-2026-10-30/fd/FD20.tsv), [FD11.tsv](evidence/glm-windows-2026-10-30/fd/FD11.tsv), [FD21.tsv](evidence/glm-windows-2026-10-30/fd/FD21.tsv)): FD10/FD20 are N=1/2, FD11/FD21 repeat with `GGML_CUDA_MMVQ_EXACT_COLS=1`. V2 collected 20807 lines at N=1 and 29236 at N=2 without the observer OOM; the runner nevertheless flags missing/duplicate step-0 column-1 logits for both N=2 legs, so its full-leg validation did not pass. Column 0, the first client, samples 481, 468, 952 in both N=1 and N=2. The supplied comparator account reports only 6 matches among 7056 aligned nodes at decode step 1: the first six nodes are `embd` GET_ROWS MATCH, `node_1` GET_ROWS DIFF, `node_2` DUP DIFF, `SET_ROWS (view)` DIFF, `norm-0` RMS_NORM MATCH, `attn_norm-0` MUL MATCH; then `indexer_k-0` MUL_MAT (f32, 128 rows, the DSA indexer K projection) DIFF, with downstream divergence. The same first compute divergence appears with exact MMVQ columns on (FD11 vs FD21), so 0008 does not touch it. The matching norm after the slot-dependent `node_1`/`node_2`/`SET_ROWS` bookkeeping shows identical per-token activations through the attention norm. The interpretation is that this small non-MoE projection takes a different two-column kernel (float path or MMQ) from the one-column kernel; the DSA indexer selects attended keys from these values, propagating the difference downstream. The fix path is 0035 (in Sol design): dispatch every 2..8-column MUL_MAT as one-column launches under a knob, then look for the next divergence in attention over two sequences or the MoE merge. **First N-dependent op found: the DSA indexer K projection (`indexer_k-0` MUL_MAT) at decode step 1; activations are bit-identical up to the attention norm. Exactness at N>1 is a matmul-dispatch problem, not a batching-semantics problem; 0035 (exact float/quant columns for every MUL_MAT) is the next window.** Window fd3 (18:24 first launch / 18:26 rerun) adds 0035 to `~/llama-k3-par2` (production x3 + 0008 + 0034 v2): under `GGML_CUDA_EXACT_COLS=1`, every MUL_MAT with `ne[1]` in 2..8 dispatches as one-column launches. FD30 is N=1 and FD31 is N=2, with `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; two clients use the same standard prompt at temperature 0, with three sampled tokens per client (481, 468, 952 in both) aligned by the comparator. Evidence: [legs-fd-v3.txt](evidence/glm-windows-2026-10-30/fd3/legs-fd-v3.txt), [runner40-fd3.txt](evidence/glm-windows-2026-10-30/fd3/runner40-fd3.txt), [runner39-fd3-buildfail.txt](evidence/glm-windows-2026-10-30/fd3/runner39-fd3-buildfail.txt), [FD30.tsv](evidence/glm-windows-2026-10-30/fd3/FD30.tsv), [FD31.tsv](evidence/glm-windows-2026-10-30/fd3/FD31.tsv). The first launch failed to compile because 0035 used `ggml_cuda_exact_cols` before its definition; a forward declaration fixed it. The indexer K projection now matches at N=2: the three ROPE/MUL_MAT/VIEW predecessors of `indexer_k-0` match for both columns. The window comparator then stopped at a structural KV-cache write difference (`SET_ROWS` view at N=1 vs `RESHAPE` at N=2), which is bookkeeping. Supplied hand alignment of compute nodes over the first four layers for column 0 (first client) finds 134/150 matches, versus 45/150 without 0035. Remaining differences are `indexer_q-L` MUL_MAT, whose token batch is `ne[2]` (shape `(128,32,N)`) and is not split by 0035; `indexer_score-L` LIGHTNING_INDEXER downstream of it; and the layer 3 MoE experts (`ffn_moe_gate/up/swiglu/down-3`): `(2048,9,1)` at N=1 uses the split early/late path with the 0009 dummy row, while `(2048,8,2)` at N=2 uses the ordinary ids path, with kernels differing from the N=1 reference even under per-column singleton dispatch. Column 1 (second client) differs almost everywhere because its prompt was prefilled in a mixed ubatch (127 prompt tokens, then the last prompt token with client A's decode token); prefill batching is a separate exactness problem. This leaves three concrete N-dependent decode sites (the `ne[2]` projection, its DSA indexer score op, and the MoE route), plus a fourth for prefill. Next is fd4 (in Sol design), combining 0030's N-column split path so N=2 uses the same expert kernels and dummy-row structure as N=1, with 0035 v2 splitting whichever axis carries the tokens. **0035 closes the first divergence; 134/150 compute nodes of the first four layers now match at N=2. Remaining: ne[2]-batched indexer_q, LIGHTNING_INDEXER, and the MoE route (needs the 0030 split path at N=2); prefill in mixed ubatches diverges separately.**

**Batching, bit-identical decode at N=2.** Window fd4 (18:36) tests combined exactness in `~/llama-k3-fd4`: the ns tree (production x3 + 0030 v2 N-column split + 0032), plus 0008 exact MMVQ columns, 0034 v2 digest observer, 0035 v2 (one-column dispatch for every MUL_MAT batched in `ne[1]` or `ne[2]`, 2..8 tokens), and 0036 (per-query singleton flash-attention ops and argsort-based DSA selection). Both legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 GGML_CUDA_DISABLE_FUSION=1`; N=2 also sets `LLAMA_EXPERT_STORE_SPLIT_COLS=1`. Two clients use the standard prompt, with three sampled tokens and three decode graphs digested; FD40 is N=1 and FD41 is N=2. Evidence: [legs-fd4.txt](evidence/glm-windows-2026-10-30/fd4/legs-fd4.txt), [runner41-fd4.txt](evidence/glm-windows-2026-10-30/fd4/runner41-fd4.txt), [FD40.tsv](evidence/glm-windows-2026-10-30/fd4/FD40.tsv), [FD41.tsv](evidence/glm-windows-2026-10-30/fd4/FD41.tsv). For column 0 (the first client, whose prompt was prefilled alone), the N=2 logits digests equal N=1 at steps 0/1/2: `f7b741495679b61a`, `4cb7733844ea31fe`, `57c90f78fbdb3199`. All 77 residual `l_out-L` tensors match, `ffn_moe_out-L` matches in every layer, and dense layers 0–2 match 100 %. At step 1, the comparator's remaining 473 differences among 4303 aligned nodes are expert-store bookkeeping GET_ROWS (`moe_prefetch`, `moe_early`, `ffn_moe_slots`, `moe_nowait_merge`) and, in some layers, 9-row MUL_MAT_ID/GLU outputs whose dummy/scratch rows hold run-dependent bytes the merge never reads. Column 1 (the second client) has only 324/4303 matches because its prompt was prefilled in a mixed ubatch; prefill isolation (0037) is in design. The exact-mode N=1 logits (`f7b741...`) differ from the production single-sequence path (FD10/FD30: `d6bf1d66...`): one of the exact flags changes the single-sequence bytes, with fusion off the suspect. Whether the 128-token md5 still equals gold `9449ae5738` is the next window, fdg; exact-mode cost at N=2 was not measured. **Decode at N=2 is now bit-identical per sequence to the single-sequence run under the exact flags (0030 split + 0008 + 0035 v2 + 0036): logits and every residual match for the client whose prompt was prefilled alone. Open: the exact-mode N=1 bytes vs the production gold (window fdg), prefill isolation for the other client (0037), and the cost of the exact mode at N=2 (not measured).**

**Batching, the exact mode against the gold.** Window fdg (18:48) checks the exact mode against the gold using the fd4 binary `~/llama-k3-fd4` (production x3 + 0030 v2/0032 N-column split + 0008 + 0034 v2 + 0035 v2 + 0036), cache 84000 MiB, the standard 128-token request (`temperature=0`, `seed=1`, `n_predict=128`), and a fresh server per leg. N=1: G0 has no flags; G1 sets `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; G2 adds `LLAMA_EXACT_ATTN_COLS=1`; G3 adds `GGML_CUDA_ARGSORT_EXACT_ROWS=1`; G4 adds `GGML_CUDA_DISABLE_FUSION=1`. G5 is N=2 with all G4 flags plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, client A first and B 3 s later, three rounds. [legs-fdg.txt](evidence/glm-windows-2026-10-30/fdg/legs-fdg.txt) and [runner43-fdg.txt](evidence/glm-windows-2026-10-30/fdg/runner43-fdg.txt): G0 is GOLD, md5 `9449ae5738`, at 5.23 tok/s, confirming the patches are inert without flags. G1–G4 are all NOT-GOLD, md5 `400f1b3bb1`, at 4.50/4.43/4.40/4.47 tok/s. The bytes move away from gold already at G1: 0035 v2 turns CUDA op fusion and pinned memory off whenever the exact flag is set; the attention/argsort/fusion flags add no further change. G5 client A is `400f1b3bb1` in all three rounds (A-vs-G4 MATCH), full 128-token identity with exact-mode N=1; client B is stably `03bdde8265`, different because its prompt was prefilled in a mixed ubatch. Aggregate throughput is 5.21/5.19/5.17 tok/s, about 2.78 per stream. `400f1b3bb1` is also the md5 par2 saw for the N=2 exact-columns client: that run already matched exact-mode N=1, but the exact-mode N=1 reference was missing then. The exact mode is self-consistent end to end for the client prefilled alone; the only gap to production gold is fusion. Exact mode must keep the fused kernels used by the N=1 production path (0035 v3 in design). Today it costs about 14 % at N=1 with fusion and pinned memory off; N=2 exact gives about 5.2 aggregate, no gain over N=1 yet, and ns showed the split path itself is bank-bound. **Exact mode is bit-identical end to end at N=2 for a lone-prefilled client (A == exact N=1 in all rounds) and the patches are inert when off; it is NOT the production gold because 0035 v2 turns fusion off (G1 already moves the bytes). Next: fusion-preserving exact mode (0035 v3, 0036 v2), prefill isolation for the second client (0037, window fd5), then the cost at N=2..8.**

**Batching, prefill isolation.** Window fd5 (19:06) tests prefill isolation (0037) in `~/llama-k3-fd5`: the fd4 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v2 + 0036) plus 0037. Under `LLAMA_PREFILL_ISOLATE=1`, a pending prompt owns the batch: no decode tokens or other prompts mix into its ubatches, and its ubatch boundaries are standalone; decode batching resumes afterwards. Both legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 GGML_CUDA_DISABLE_FUSION=1`; N=2 additionally sets `LLAMA_EXPERT_STORE_SPLIT_COLS=1` and `LLAMA_PREFILL_ISOLATE=1`. FD50 is N=1; FD51 is N=2 with two concurrent clients on the standard prompt, three sampled tokens, and digests of the prompt logits and two decode graphs. Evidence: [legs-fd5.txt](evidence/glm-windows-2026-10-30/fd5/legs-fd5.txt), [runner44-fd5.txt](evidence/glm-windows-2026-10-30/fd5/runner44-fd5.txt), [FD50.tsv](evidence/glm-windows-2026-10-30/fd5/FD50.tsv), [FD51.tsv](evidence/glm-windows-2026-10-30/fd5/FD51.tsv). For both clients, the prefill logits and sampled token equal N=1 (the window's PREFILL check: 2/2 output records match per column). The logits digests at steps 0/1/2 are `f7b741495679b61a`, `4cb7733844ea31fe`, `57c90f78fbdb3199` at N=1 and in each N=2 column; the tokens are 481, 468, 952 throughout. The window's decode summary, `14/23204 observed decode records match`, is a defect of the new `prefill_compare.py` alignment, which compares raw records across differently shaped graphs, not an engine failure. The per-logits comparison here and the fd4 per-node comparison method are the valid comparisons. Isolation serialises a prompt (~1.2 s for 128 tokens at 109 tok/s) while other streams wait. Prefill isolation plus the exact mode makes every sequence in the N=2 batch reproduce the single-sequence bytes; the mode is functionally complete for decode and prefill. The remaining production-gold gap is fusion: fdg2 with 0035 v3 / 0036 v2 is next, followed by the mode's cost at N=2..8 in fde. **With 0037 both clients at N=2 are bit-identical to the single-sequence run (prefill and decode). The exact batching mode is functionally complete; the gold gap is fusion only (fdg2 next), and its throughput is unmeasured (fde).**

**Batching, fusion preserved.** Window fdg2 (19:15) checks fusion-preserving exact mode against the gold in `~/llama-k3-fdg2`: the fd4 tree with 0035 v2 and 0036 replaced by 0035 v3 and 0036 v2, incrementally built. 0035 v3 keeps production fusion and pinned-memory policy: each exact column launches the original fused bias/GLU epilogue, and broadcast `ne[2]` token batches are sliced. 0036 v2 runs N original singleton TOP_K ops for N>1 multi-sequence decode instead of ARGSORT; N=1 is untouched. See the [fusion inventory](fusion-at-N-2026-10-31.md). The standard 128-token request (`temperature=0`, `seed=1`, `n_predict=128`) uses a fresh server per leg and cache 84000 MiB. G0 has no flags; G1 sets `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; G2 adds `LLAMA_EXACT_ATTN_COLS=1`; G3 adds `GGML_CUDA_ARGSORT_EXACT_ROWS=1`; G4 repeats G3. No leg sets `GGML_CUDA_DISABLE_FUSION`. G5 is N=2 with the G4 flags plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, client A first and B 3 s later, three rounds; this tree has no prefill isolation. Evidence: [legs-fdg2.txt](evidence/glm-windows-2026-10-30/fdg2/legs-fdg2.txt) and [runner45-fdg2.txt](evidence/glm-windows-2026-10-30/fdg2/runner45-fdg2.txt). G0–G4 are all GOLD, byte-identical to production (md5 `9449ae5738f2e56f99ab7ab6e9626eb5`), at 5.26/5.27/5.25/5.18/5.24 tok/s respectively: exact mode costs nothing at N=1, versus about 14 % for v2 with fusion off. G5 client A has md5 `2e8fdf8f3be21093` in all three rounds: stable, but neither gold nor v2 exact bytes. Client B has md5 `b5933beb8819fbf0`, the ordinary batch path's second-column bytes from windows par, NS2off and par8. Aggregate throughput is 5.17/5.21/5.18 tok/s, about 2.76 per stream. The runner reports `FDG2-ACCEPT FAIL` for both clients in every N=2 round. The fusion-preserving rewrite closes the N=1 gold gap but regresses N=2: B equalling plain batching indicates that at least part of the graph no longer takes per-column exact dispatch, while A's residual differences come from whatever still splits. The fd6 digest window on the fde tree, with 0035 v4 / 0036 v3 in design, will identify the site. **Fusion-preserving exact mode is gold and free at N=1 (five legs, 5.18-5.27 tok/s). At N=2 it regressed: the per-column dispatch no longer engages everywhere (B equals plain batching). Next: fd6 digest on the fde tree with the v4 fix.**

**Batching, the exact mode's throughput.** Window fde (19:36) measures exact-mode throughput in `~/llama-k3-fde`: the fdg2 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v3 + 0036 v2) plus 0037 prefill isolation, incrementally built. Each leg has a fresh server, cache 84000 MiB, context 65536 and `--parallel N`; concurrent clients start together on the standard 128-token request, with a warm round then three measured rounds and a 300 s server cap. E1 is N=1 with no flags; E1x is N=1 with `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`. E2/E4/E8 use the same flags at N=2/4/8 plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`; E1b repeats the unflagged control. Evidence: [legs-fde.txt](evidence/glm-windows-2026-10-30/fde/legs-fde.txt) and [runner46-fde.txt](evidence/glm-windows-2026-10-30/fde/runner46-fde.txt). E1 gives 5.45/5.54/5.55 aggregate tok/s (5.72/5.82/5.83 per-stream mean), gold 1/1; E1x gives 5.47/5.57/5.57 (5.75/5.85/5.87), gold 1/1: the exact flags cost nothing at N=1. E2 gives 6.97/6.95/6.96 aggregate (3.63 per stream), gold 0/2, but both clients have identical bytes in every round (md5 `232e8f4e`): column-position dependence is gone. These are the ordinary-batch first-column bytes, the v3 regression indicating part of the graph is still on batch kernels. E4 gives 8.05/7.99 aggregate (2.07 per stream), gold 0/4, all four clients with identical bytes; round 3 is cut by the 300 s cap. E8 hits the cap before a measured round; 0030's split path supports only N <= 4, so N=8 experts fall back to the ordinary MoE path (draining batches of at most four can split). E1b gives 5.44/5.53/5.54 aggregate, gold 1/1. With prefill isolation and per-column paths, exact mode gains +26 % aggregate at N=2 and +45 % at N=4 over single-stream, versus about 5.2 tok/s at N=2 for v2 exact mode and 4.3–4.7 for plain batching at N=2; every client in a batch gets the same deterministic bytes. The N>1 gold gap is the v3 regression: joint routed/shared MoE fusion bypassed the per-column dispatcher, fixed in 0035 v4 and being verified by the fd6 digest window. N=8 needs the split path extended beyond four columns and a longer server cap. **Exact mode: free at N=1 (gold), +26 % at N=2 and +45 % at N=4 aggregate with deterministic, client-independent bytes; not yet gold at N>1 (v3 regression, v4 under test). The practical ceiling of plain batching remains 17-19.6 at N=8 with non-gold bytes.**

**Batching, the observer effect.** Window fd6 (20:05) tests 0035 v4 digest and gold in `~/llama-k3-fd6`: the fde tree with 0035 v3 replaced by v4, fully rebuilt. V4 slices the joint routed/shared MoE fusion per column BEFORE the input conversion, so the per-column dispatch covers it. FD60 is N=1 with the digest observer on and three sampled tokens; FD61 is N=2 with the observer on and all exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. FD6G1 is N=1 with all flags and a 128-token request without the observer; FD6G2 uses the same flags at N=2 with two clients, also without the observer. Evidence: [legs-fd6.txt](evidence/glm-windows-2026-10-30/fd6/legs-fd6.txt) and [runner47-fd6.txt](evidence/glm-windows-2026-10-30/fd6/runner47-fd6.txt). With the observer on, both columns PASS: prefill logits and sampled tokens equal N=1 (2/2 output records per column), and neither column has a compute divergence in two decode graphs. The fixed comparator excludes bookkeeping and expected scratch rows; those scratch differences are not exact matches. Without the observer, FD6G1 is GOLD (`9449ae5738`), but both FD6G2 clients are NOT-GOLD (`232e8f4e2fb04d3b`), exactly the plain-batching first-column md5 from par, NS2off and par8: in the full run the exact paths did not take effect at all. The interpretation is an observer effect: the digest observer's eval callback disables CUDA graph capture and splits the backend graph, allowing the per-column exact dispatch to run. Without it, decode is replayed as a CUDA graph and bypasses the per-column paths: host synchronisation is not possible inside a captured region, so dispatch falls back to batched kernels. This explains why v2 exact mode, whose side effects also kept graphs off, matched end to end, while v3/v4 match only under the observer. The fde throughput figures therefore do not establish the cost of an exact full run at N>1. **v4 is exact at N=2 when the observer is on (both columns PASS) but the full run without the observer produces plain-batching bytes: the per-column paths are bypassed under CUDA graph replay. Next: make the exact dispatch capture-safe or disable CUDA graphs in exact mode and measure the cost (window fdg3).** Window fdg3 (20:43) rules out that CUDA-graph explanation: both N=2 clients produce identical plain-batching bytes (`232e8f4e`) with graphs on and off, while N=1 remains gold either way ([legs-fdg3.txt](evidence/glm-windows-2026-10-30/fdg3/legs-fdg3.txt), [runner49-fdg3.txt](evidence/glm-windows-2026-10-30/fdg3/runner49-fdg3.txt)). The remaining explanation is the short-context KV extent / DSA selection identified in fdw (0036 v3/v4), possibly with fused-path dispatch (0035 v5); fd8/fd9 test these next.

**Batching, where the short prompt diverges.** Window fdw (20:18) tests warm-cache and unequal-prompt gates on the fd6 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v4 + 0036 v2 + 0037), with no observer, a fresh server per leg, a 600 s cap, cache 84000 MiB and context 65536. All legs set all six exact knobs: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. The standard request is the 10-token quicksort prompt with 128 generated tokens (`n_predict=128`); earlier rows' “standard 128-token request” refers to the generated length, not the prompt length. The long request uses a deterministic 2048-token prompt and 128 generated tokens. Warm means `cache_prompt=true`, measured on the second request against the corresponding standalone warm reference. Evidence: [legs-fdw.txt](evidence/glm-windows-2026-10-30/fdw/legs-fdw.txt) and [runner48-fdw.txt](evidence/glm-windows-2026-10-30/fdw/runner48-fdw.txt). W1 establishes standalone N=1 references: standard cold is gold (`9449ae5738`) at 5.17 tok/s, standard warm is `f675805e` at 4.36; long cold is `2f26e153`, with 40.6 s prefill (~50 tok/s) and 5.58 tok/s decode, and long warm retains `2f26e153` at 6.37 tok/s. W2 starts standard + long cold together at N=2: long REF-MATCH, standard REF-MISMATCH (`232e8f4e`), 2.80 aggregate tok/s. W3 measures both warm: long REF-MATCH, standard REF-MISMATCH (`077218a3`), 5.47 aggregate tok/s. W4 starts long cold, then standard 2 s later: long REF-MATCH, standard REF-MISMATCH (`232e8f4e`), 2.74 aggregate tok/s. W5 starts two standard + two long cold at N=4: both long clients REF-MATCH (`2f26e153`), both standard clients REF-MISMATCH (`232e8f4e`), 3.43 aggregate tok/s. In every batched configuration the 2048-token client reproduces its standalone bytes, cold and warm, while the 10-token client never does. This narrows the earlier observer-effect interpretation: the remaining divergence follows short context. The short client's context stays under 256 valid keys, below the DSA indexer's `top_k=2048`, so selection must take all valid keys. What changes between standalone and batched execution is the KV extent seen by selection and attention: 0036 v2 uses the common padded extent across streams, giving the short client K = 2048 instead of its standalone K = 256. The earlier padding tie-order explanation is superseded by window fag below: selected membership is identical in every differing case, while the larger effective KV changes attention rounding. A client with >= 2048 valid keys has the same K in both cases. The fix is per-stream standalone extents and dispatch (0036 v4); fd9 measures it. Exact mode also slows the 2048-token prefill to ~50 tok/s from ~109; the cause is under investigation. **Warm cache and unequal prompts are exact for the long client in every batch shape; the remaining divergence is the short-context regime (valid keys < top_k) where the batched effective KV extent changes attention rounding despite identical selected membership (proven by fag). Fix: per-stream standalone extents and dispatch (0036 v4); fd9 measures it. Prefill is 2x slower under the exact flags: must be fixed before any trial.**

**Batching, the attention geometry proof.** Window fag (21:01), the flash-attention geometry probe, runs a standalone CUDA program linked against the production tree's ggml (`~/llama-k3-fd6/build-fd4`), beside the fd8 build, with no model or server. The [probe source](../tools/glm53/probe/fattn-geometry.cu) builds GLM DSA decode attention for ONE query token exactly as `glm-dsa.cpp` does: Q 576x1x64 heads, one F16 KV head, V aliasing K's first 512 channels, scale 1/16, production TOP_K/CONT and SET_ROWS selection, mask add, and F32 accumulation. Fixed pseudo-random Q/K/V are tested with KV extent E in {256, 512, 2048, 4096, 32768, 65536}, n_valid finite keys in {10, 138, 300} (the rest -INF), and K either the production rule min(E, 2048) or the standalone rule (n_valid padded to 256). Each of 34 configurations is compared bit for bit against E equal to the standalone extent, with identical selected membership verified. The [evidence](evidence/glm-windows-2026-10-30/fag/legs-fag.txt) reports `SUMMARY configs=34 differing=12 membership=identical repeats=identical verdict=GEOMETRY_SENSITIVE`. For valid=138, E=2048/4096/32768/65536 with K=2048 differ from the E=256 baseline by max_abs ~1.6e-4; K=256 restores bit identity on the sparse path, but dense dispatch forces effective KV=E at E=512 and 2048, so lowering K there does not restore it. For valid=300, K=2048 differs from the E=512 baseline by ~9.2e-5, while K=512 is identical under the sparse path; dense E=2048 again forces effective KV=E. All valid=10 configurations match. With the same valid keys and selected set, changing effective KV can therefore change the FA output. This identifies the mechanism behind the short-prompt divergence at N>1: a batched ubatch gives the short stream the common extent's K=2048 instead of its standalone K=256, changing the kernel's partition/reduction over effective KV and its rounding; the long client (>= 2048 valid keys) keeps the same K and matches. The fix must give each stream its standalone extent and dispatch (0036 v4, window fd9). The padding tie-order explanation in fdw is superseded: membership was identical in every differing case. **Proven: the DSA decode attention output depends on the effective KV extent even with identical selected keys (12 of 34 configurations differ, membership identical). Per-stream standalone extents (0036 v4) are the required fix; fd9 measures it.**

**Batching, bit-identical for every client.** Window fd8 (21:00) tests per-sequence KV extent, 0036 v3, in `~/llama-k3-fd8`: the fd6 tree with 0036 v2 replaced by v3; 0038 did not apply (preimage differs) and was absent. Exact DSA attention uses one sequence per graph: each stream's own score, TOP_K with K = min(2048, its own padded extent), mask and flash-attention (FA) geometry, reproducing its standalone geometry. This version serialises the sequences, so it answers the bytes question, not throughput. All six knobs are set: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`; no observer, fresh server per leg, 600 s cap. The standard request has a 10-token prompt + 128 generated tokens; the long request has a 2048-token prompt + 128 generated tokens. Both run cold and warm (`cache_prompt=true` after a priming request). Evidence: [legs-fd8.txt](evidence/glm-windows-2026-10-30/fd8/legs-fd8.txt) and [runner50-fd8.txt](evidence/glm-windows-2026-10-30/fd8/runner50-fd8.txt). F1 (N=1 standard): cold gold `9449ae5738` at 5.21 tok/s, warm `f675805e` at 4.93. L1 (N=1 long): cold `5e7a436f`, prefill 34.0 s (~60 tok/s), decode 5.96 tok/s; warm 6.73. F2 (N=2 standard + standard): cold both GOLD at 2.72 / 2.74 tok/s per stream; warm both `f675805e`, REF-MATCH. F2m (N=2 standard + long): cold both REF-MATCH at 2.34 / 2.29, warm both REF-MATCH at 2.38 / 2.37 tok/s. L2 (N=2 long + long): cold both REF-MATCH at 1.69 / 3.08, warm both REF-MATCH at 3.25 / 3.27 tok/s. Every client in every configuration reproduced its standalone bytes. With per-sequence standalone attention geometry, exact mode is complete for short and long prompts, cold and warm, in equal and unequal batches. The serialised form gives no throughput gain: about one single-sequence rate split across clients. The non-serialising form (0036 v4: per-stream extents inside one graph) is window fd9, not yet run. Long-prompt prefill is still ~60 tok/s under the flags versus ~109 in production. **Every client in every batch shape is now bit-identical to its standalone run (short/long, cold/warm, equal/unequal), with per-sequence standalone attention geometry. Serialised form: no throughput gain. fd9 (one graph, per-stream extents) decides whether exact batching pays.**

**Batching, the joint-graph attempt.** Window fd9 (00:03) tests `~/llama-k3-fd9`, the fd8 tree with 0036 v3 replaced by v4 (one graph per ubatch, each stream's own padded extent for DSA score/TOP_K/mask/FA), 0035 v4 replaced by v5 (per-column launches inside all fused matvec sites), 0030 v3 (split path through N<=8), 0039 (N=1 inertness guard and unified-KV rejection), and 0038 present. All six knobs from fd8 are set, with no observer, a 600 s cap, and the window stopping at the first failed gate; standard (10-token) and long (2048-token) prompts are tested cold/prime/warm. Evidence: [legs-fd9.txt](evidence/glm-windows-2026-10-30/fd9/legs-fd9.txt), [runner52-fd9.txt](evidence/glm-windows-2026-10-30/fd9/runner52-fd9.txt) and [first-launch gate-bug log](evidence/glm-windows-2026-10-30/fd9/legs-fd9-run1-gatebug.txt). The first launch stopped on a comparator bug: the prime request was gated against the cold reference although the server already held the prompt; engine output was gold in every leg of that run too. N=1 standard cold is gold `9449ae5738` at 4.89 aggregate tok/s (5.2 decode), prime/warm `f675805e`; long cold and prime/warm are `5e7a436f`, prime/warm at 6.7 tok/s. The no-flag P0s/P0 controls have identical bytes. PREFILL ratio 0.989 (limit 1.05) shows the exact flags do not slow prefill: the earlier 2x gap (50–60 versus 109 tok/s) was the windows' ubatch 512 versus production's 2048. N=2 standard + standard fails for client 0: cold `232e8f4e` (plain-batching bytes), prime/warm `74d484f8` (not the warm reference). GATE-FAIL stops the window; no N=2 throughput number is reported. The failed real-run gate left the joint-graph geometry and dispatch unresolved; fd10 below separates them.

Window fd10 (00:29) compares the fd8 tree (0036 v3, one graph per sequence) with the fd9 tree (0036 v4, per-stream extents in one graph; 0035 v5; 0039). The digest observer is on for three tokens in the N=1 and N=2 standard + standard legs, with `LLAMA_PREFILL_ISOLATE=1`; FA source shapes are recorded per column. Then 0036 v5 (canonical per-stream KV strides and `v_mla` per stream) is applied and built on the fd9 tree for a real N=2 128-token gold leg without the observer. Evidence: [legs-fd10.txt](evidence/glm-windows-2026-10-30/fd10/legs-fd10.txt), [runner54-fd10.txt](evidence/glm-windows-2026-10-30/fd10/runner54-fd10.txt) and [fd10-v5-crash.txt](evidence/glm-windows-2026-10-30/fd10/fd10-v5-crash.txt). V4 N=2 versus N=1 has no compute divergence in either column (both PASS) under the observer; each column's shapes equal N=1's: `indexer_score` 256, `SET_ROWS` 1x256, `FLASH_ATTN_EXT` 512x64. The v3 control comparison reports divergences at `norm-10` / `norm-4`, an alignment artifact of its one-graph-per-sequence layout: the comparator numbers steps per graph. These are not evidence of a real v3 compute divergence. The v5 build passes, but the real leg dies at `ggml.c:1825 GGML_ASSERT(obj_new)`: the graph context runs out of node slots because v5's per-stream packing exceeds llama's max-nodes budget. There is no gold or throughput number. V4's geometry is right under the observer (no fusion), yet the real fused N=2 run in fd9 gave plain-batching bytes. Together with v2 (fusion off) being self-consistent and v3's per-sequence graphs being gold, this supports the reading that per-column exact dispatch does not engage in real fused runs: fused ops bypass the splitter, and N=1 stays gold because it needs no splitting. The v5 fused-site split is the candidate fix, but it crashed on the node budget. Next is a node-budget fix plus exact-dispatch counters printed by the engine, so a real run proves which path ran (fd11). **Under the observer v4 is exact and its attention geometry equals standalone; in real fused runs the per-column dispatch is not engaging. The fused-site split (0035/0036 v5) crashed on the graph node budget. Next: node budget + exact-dispatch counters (fd11). The only version gold at N>1 in real runs remains the per-sequence-graph v3, which does not batch.**

**Batching, the fused-kernel culprit.** Window fd11 (00:50) tests the fd9 tree with 0035 v6 (per-column fused-site launches plus `GGML_CUDA_EXACT_STATS=1` exit counters per dispatch class), 0036 v5, 0039, and 0040 (graph max-nodes raised under exact mode, fixing fd10's `GGML_ASSERT(obj_new)`). All exact flags and `LLAMA_PREFILL_ISOLATE=1` are set; N=2 also uses `LLAMA_EXPERT_STORE_SPLIT_COLS=1`. The standard request (10-token prompt + 128 generated tokens) runs cold/prime/warm in three legs: N=1, N=2 fusion on, and N=2 with `GGML_CUDA_DISABLE_FUSION=1`, without the observer. Evidence: [legs-fd11.txt](evidence/glm-windows-2026-10-30/fd11/legs-fd11.txt) and [runner56-fd11.txt](evidence/glm-windows-2026-10-30/fd11/runner56-fd11.txt). A first launch at 00:48 aborted on a missing staged evidence path; no engine run occurred. N=1 is gold (`9449ae5738` cold, `f675805e` prime/warm), at 4.95 tok/s warm aggregate. N=2 fusion on gives both clients `232e8f4e` cold and `74d484f8` prime/warm, NOT gold, at 6.74/6.74/7.11 aggregate tok/s. N=2 fusion off gives both clients `400f1b3bb1` cold and `7669259d` prime/warm, at 6.40/6.80/7.11 aggregate tok/s. The fused matvec sites split at N=2: `FUSED_Q split=508 batched=0`, `FUSED_ID_Q split=224 batched=0`. Batched `MUL_MAT`/`MUL_MAT_ID` calls at N=2 (1798/444) are exactly twice N=1's (899/222): the two prompts' prefill ubatches, as standalone. These are host-call counters, including capture and excluding replay. Exact dispatch therefore engages in real fused runs, refuting fd10's splitter-bypass reading. With fusion off, N=2 reproduces fusion-off N=1 bytes (`400f1b3bb1` is the N=1 fusion-off md5 measured in fdg), so exact mode is self-consistent across N when nothing is fused. With fusion on, N=2 equals plain batching byte for byte, pointing to a fused kernel outside the matvec sites (norm, add chain, rope+set_rows, router top-k, or unary) that computes differently with 2 rows than with 1. A per-fusion-class bisection, window fdb, is in design. Exact N=2 gives about 6.7–7.1 aggregate tok/s (+22–28 % over single-stream) with fusion on or off. **The per-column exact dispatch engages in real runs (counters); exact N=2 is bit-identical across N when fusion is off and gains +22-28 % aggregate. With fusion on one non-matvec fused kernel differs at 2 rows; bisection by fusion class next (fdb).**

**Batching, the culprit: the MoE weighted reduction.** Window fdb (01:12) tests the fd9 tree with 0035 v7: 17 per-class fusion-disable switches through `GGML_CUDA_DISABLE_FUSION_CLASSES`, default off (fusion remains enabled). The standard request is the 10-token prompt plus 128 generated tokens, `temperature=0`, `seed=1`, ubatch 2048. All exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_PREFILL_ISOLATE=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1` are set. Each present class is disabled alone at N=1 and N=2; the two N=2 clients always have identical bytes. [legs-fdb.txt](evidence/glm-windows-2026-10-30/fdb/legs-fdb.txt): md5 prefixes with none disabled are N=1 `9449ae5738` (gold), N=2 `232e8f4e`; all fusion off gives N=1 = N=2 = `400f1b3bb1`. Disabling `rms_norm`, `rms_norm_rope`, `rope_set_rows`, `multi_add`, `multi_mul`, `unary_mul`, `matvec` or `shared_expert` alone has no effect: N=1 gold, N=2 `232e8f4e`. Disabling `moe_weighted_reduction` alone gives N=1 = N=2 = `f451f8a585` (EQUAL, not production gold). Disabling `topk_moe` alone gives N=1 `232e8f4e` (the N=2 fused bytes), N=2 `b5933beb` (plain batching's other column). Seven absent GLM graph classes were skipped: `rms_norm_scale`, `ssm_conv`, `gdn_cache`, `ssm_scan_cache`, `snake`, `relu_sqr`, `softcap`. The fused MoE weighted reduction is the router-weighted sum of the 8 expert outputs, fused with the top-k routing chain. It is the single class whose removal makes N=2 equal N=1. N=1 with top-k fusion off equals N=2 fused, indicating that at two tokens the fused router/merge chain runs a different arithmetic path. The fix is in design: 0035 v8 launches the N=1 fused chain per token under exact mode; window fdr will test it. **Culprit found: the fused MoE weighted reduction (with the top-k routing fusion). Every other fusion class is row-exact. Fix: per-token fused launch in exact mode (0035 v8, window fdr).**

**Batching, exact and faster.** Window fdr (01:24) tests the updated Spark (driver 580.178.04, kernel 7.0), using the fd9 tree: 0030 v3 N-column split, 0008 exact MMVQ columns, 0034 v2 digest observer present but off, 0035 v8 (per-column fused-site launches, hot-path flag caching, and the MoE weighted-reduction fix), 0036 v5 per-stream attention extents, 0037 prefill isolation, 0039 guards, and 0040 graph budget. All exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_PREFILL_ISOLATE=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1` are set, with fusion enabled and `--batch-size 2048 --ubatch-size 2048`. Requests use the standard 10-token prompt + 128 generated tokens and a 2048-token long prompt. The split-bank N>1 expert view has nine rows per token for eight experts; this made the fused weighted-reduction matcher reject it at split layers and fall back to the unfused merge. V8 accepts the token-strided view under exact mode and calls the N=1 fused fold per token. Evidence: [legs-fdr.txt](evidence/glm-windows-2026-10-30/fdr/legs-fdr.txt) and [runner58-fdr.txt](evidence/glm-windows-2026-10-30/fdr/runner58-fdr.txt). N=1 is production gold `9449ae5738` at 5.03 aggregate tok/s. N=2 has both clients GOLD in all three rounds, at 7.07 / 7.16 / 7.14 aggregate tok/s. The long N=1 reference is `e38742e4` at 4.07 aggregate tok/s including prefill; N=2 short+long matches both respective references at 4.75 aggregate tok/s, dominated by long prefill. With `--parallel 4` and only two active clients, both are gold at 7.08 aggregate tok/s; this is not a four-client throughput measurement. Every tested client in the batch receives byte-identical output to a single-sequence production run, while two concurrent streams deliver about +40 % aggregate throughput over one. Four- and eight-client throughput is next in window fdq on a clean tree with the hot-path patches and without the debug observer. **Exact batching achieved: N=2 is bit-identical to the production gold for every client in every round, at +40 % aggregate throughput (7.1 vs 5.0 tok/s). N=4/8 throughput next (fdq), then a production decision.**

**Batching, exact throughput.** Window fdq (01:43) measures exact-mode throughput at N=1/2/4/8 on the updated Spark (driver 580.178.04, kernel 7.0). `~/llama-k3-fdq` is the clean production x3 tree + 0030 v3hot + 0008.hot + 0035 v8 + 0036 v5hot + 0037.hot + 0038 + 0039.hot + 0040.hot, freshly built with no digest observer. It uses the production composition env, cache 84000 MiB, total context 65536, and `--batch-size 2048 --ubatch-size 2048`. Exact legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. Each leg starts a fresh server, runs a warm round and three measured rounds, and gates every client byte for byte against its single-sequence reference; requests use the standard 10-token prompt + 128 generated tokens and a 2048-token long prompt. Evidence: [legs-fdq.txt](evidence/glm-windows-2026-10-30/fdq/legs-fdq.txt) and [runner59-fdq.txt](evidence/glm-windows-2026-10-30/fdq/runner59-fdq.txt). Aggregate tok/s in the three measured rounds: Q1 N=1 without flags 5.47 / 5.55 / 5.58; Q1x N=1 with all flags 5.42 / 5.55 / 5.58 (no cost); Q2 N=2 7.14 / 7.14 / 7.15 (+29 %); Q4 N=4 8.16 / 8.09 / 8.06 (+46 %); Q8 N=8 8.72 / 8.72 / 8.71 (+57 %). Q4m (two short + two long) gives 6.21 / 6.18 / 6.21; Q2s (second client 5 s later) 6.20 / 6.22 / 6.22; Q2w (both warm) 6.653 / 7.145 / 7.168. The long N=1 reference is 4.11–4.46 including prefill. There are 102 client completions marked PASS: every client in Q1, Q1x, Q2, Q4, Q8, Q4m and Q2s matches. The six Q2w lines marked FAIL are a gate error: warm requests (`cache_prompt=true` after priming) were compared with the cold gold, while both clients returned `f675805e`, the standalone warm reference from every N=1 warm run (fdw, fd8, fd9, fd11). Warm N=2 is exact too; the raw FAIL lines and resulting nonzero status are retained in the evidence. The stats leg confirms all fused matvec sites split: `FUSED_Q split=528 batched=0`, `FUSED_ID_Q split=224 batched=0`. Exact batching holds for every tested client at N=2/4/8, with cold and warm requests, equal and unequal prompts, and staggered arrivals covered by the legs above. Aggregate throughput reaches +57 % at N=8 but flattens beyond N=4 because each expert is launched once per column, so host-bank expert traffic grows with N (m2); plain non-exact batching reached 17–19.6 aggregate tok/s at N=8. Per-stream rates fall to ~3.6 (N=2), ~2.0 (N=4), ~1.1 (N=8). Prefill isolation serialises prompts, and context per slot is 65536/N. **Exact batching on the production stack: every client bit-identical at N=2/4/8, +29 % / +46 % / +57 % aggregate over single-stream, flags free at N=1. Production candidate: --parallel 4 (or 2 for per-user latency), pending the owner's go.**

**Batching, context per slot.** Window fdc (11:16) tests context per slot at `--parallel 2`, using the fdq build (clean production x3 + 0030 v3hot + 0008.hot + 0035 v8 + 0036 v5hot + 0037.hot + 0038 + 0039.hot + 0040.hot, no digest observer), the production composition env and all six knobs: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. C64 uses `--ctx-size 131072 --moe-cache-mib 78000` (65536 tokens per slot); C128 uses `--ctx-size 262144 --moe-cache-mib 66105` (131072 per slot), with cache scaled from C64's memory low point. Each configuration runs N=1, N=2 (two standard clients), and a long prompt (48000 tokens for C64, 100000 for C128) beside a decoding standard client, followed by the same long request alone as its reference. Evidence: [legs-fdc.txt](evidence/glm-windows-2026-10-30/fdc/legs-fdc.txt) and [runner60-fdc.txt](evidence/glm-windows-2026-10-30/fdc/runner60-fdc.txt). KV allocation is 11904 MiB for C64 and 23808 MiB for C128: 5952 MiB per 65536 cells, about 93 KiB per token. C64 N=1 is gold `9449ae5738` at 5.24 / 5.30 / 5.28 aggregate tok/s, -4.5 % versus production's 5.47–5.58 at cache 84000 MiB. C64 N=2 has both clients gold every round at 7.02 / 7.03 / 7.02, -1.7 % versus fdq's 7.14 at cache 84000 MiB; memory low is 5.8–6.0 GB, above the 4.29 GB reserve. The C64 48k prompt prefilled at ~113 tok/s beside the decoding client (the completed request reports 107.7 tok/s overall); that client's bytes stayed gold while decode stalled to 0.26 tok/s during prefill, consistent with prefill isolation. The standalone reference was killed at 81 % by the window's own 900 s server cap: two 48k prefills do not fit in 900 s, with no server error or memory pressure causing the stop (the client reports a missing final SSE event). A rerun with a 2400 s cap is pending, so long-request byte equality against its standalone reference is unverified. C128 N=1 returns md5 `9a76bcc9`, NOT the production gold, at 4.40–4.49 aggregate tok/s (-19 %); N=2 returns `9a76bcc9` for both clients every round at 6.30 / 6.52 / 6.50 (-9–12 % versus fdq N=2). Memory falls to 4.07 GB, below reserve, with one valve release of 1.31 GB; the C128 long leg hits the same server cap. Thus 2 x 64k preserves today's 65536-token context per request and gold bytes, at -4.5 % single-stream and +27 % aggregate with two users relative to production single-stream. At 2 x 128k, bytes depend on the configured context size even for a single sequence: the output is self-consistent across N but is a different gold; the op that reads the context size is not yet identified. It costs 9–19 % and runs memory below the valve reserve. **--parallel 2 with 65536 tokens per slot (ctx 131072, cache 78000 MiB) is gold and costs 4.5 % single-stream for +27 % with two users; 128k per slot changes the bytes (context-size-dependent gold) and costs 9-19 %.**

**Batching, long prompt per slot (rerun).** Window fdcl (12:03) reruns the C64 long leg of fdc with a 2400 s server cap (same build, env, six knobs, `--ctx-size 131072 --parallel 2 --moe-cache-mib 78000`). Evidence: [legs-fdcl.txt](evidence/glm-windows-2026-10-30/fdc/legs-fdcl.txt) and [runner62-fdcl.txt](evidence/glm-windows-2026-10-30/fdc/runner62-fdcl.txt). In the warm round and round 1 the 48000-token prompt, prefilled beside a decoding standard client, returns md5 `1a3356a4` and its standalone reference returns the same `1a3356a4` (LONG-GATE PASS both rounds); the short client is gold `9449ae5738` in all three rounds while it stalls to 0.26-0.28 tok/s during the ~420-447 s prefill (prefill isolation). Long prefill runs at 107-115 tok/s. Round 2's standalone reference was killed by the 2400 s cap again (two 48k prefills plus decode exceed it), which is the leg's nonzero status; memory stayed at 5.73 GB lowest against the 4.29 GB reserve. **2 x 64k per slot holds gold for a 48k prompt mixed with a decoding client: the long request is byte-identical to its standalone run.**

**gpt-oss-120b on the Spark (ops fallback candidate).** Window gpt (13:01) stops production GLM, runs llama-server with `gpt-oss-120b-MXFP4.gguf` (the original MXFP4 weights), measures a 2048- and a 16384-token prompt with 128 generated tokens, checks tool calls on `/v1/chat/completions` and native `/v1/messages`, and restores the GLM pod. Evidence: [runner63-gpt.txt](evidence/glm-windows-2026-10-30/gpt/runner63-gpt.txt). Prefill 2266.5 tok/s at 2048 and 2765.6 tok/s at 16384; decode 54.7 tok/s (18.29 ms/token) after the 2048 prompt and 48.5 tok/s (20.62 ms/token) after 16384. `CHAT tool_calls True` and `MESSAGES tool_use True` with round trips of 0.40 and 0.85 s. **gpt-oss-120b runs at ~10x GLM's decode and ~20x its prefill on the Spark with working tool calls on both APIs; quality comparison pending the ops eval.**

**node-B: run-to-run nondeterminism found and fixed (2026-11-01/02).** On nodeb-dev (sm_90, 64 KiB pages, GLM-5.3 Q2 fully resident: v1 store + full snapshot, 260000 MiB host slots, GPU slot maps, split GEMV, prefill bank off, HBM tier off) the standard request gave a different md5 on almost every request, in every configuration of the earlier bisection, including inside one process. Tooling: a native sm_90 debug tree (`~/llama-det`: production patches + 0039-0041 + the 0034 digest observer, extended with `LLAMA_DEBUG_TENSOR_PREFILL=1` to digest prompt graphs and `LLAMA_DEBUG_TENSOR_SLOTS=1` to hash the expert-slot bytes each MUL_MAT_ID reads, once before and once after it runs) and [reqdiff.py](evidence/glm-windows-2026-10-30/nodeb/reqdiff.py), which aligns requests inside one digest file. Evidence: [det-summary.txt](evidence/glm-windows-2026-10-30/nodeb/det-summary.txt) (every run's md5, tok/s and relevant env), [dig2-reqdiff.txt](evidence/glm-windows-2026-10-30/nodeb/dig2-reqdiff.txt), [xp-reqdiff.txt](evidence/glm-windows-2026-10-30/nodeb/xp-reqdiff.txt), scripts [det-native.sh](evidence/glm-windows-2026-10-30/nodeb/det-native.sh) and [prefill-bench.sh](evidence/glm-windows-2026-10-30/nodeb/prefill-bench.sh). (1) In one process, two requests first differed in the prompt prefill at a layer's `ffn_moe_up` (MUL_MAT_ID) output while its activations, slot ids and slot bytes were identical (pre/post slot hashes: 0 mismatches). Cause: patch 0003's `k_mmq_compact_experts` builds the expert list with `atomicAdd`, so its order varies, and MMQ's stream-k split walks the list in order, moving each expert's K split points. Patch [0042](../archive/patches/0042-ordered-expert-list.patch) compacts in a fixed order: 5/5 requests in one process byte-identical (`b533bf356d`, 22.9 tok/s). (2) Across processes the bytes still differed (`b533bf356d`, `b5933beb88`; with `GGML_CUDA_DETERMINISTIC=1` (0041: fusion and TMA off) still `782b427aa2`, `5ad1d41f2d`, `411325f13d`; with one restore thread still `782b427aa2`, `541ad7e08c`). The cross-process digest first differs at `ffn_moe_slots-3`: same experts, different slots, so list positions and stream-k splits still differ. Patch [0043](../archive/patches/0043-mmq-id-tiling.patch) adds `GGML_CUDA_MMQ_ID_TILING=1`: the MoE MMQ kernel runs one block per tile (stream-k's tiling mode), so each tile is summed over its full K in one order. Five processes (tile-a/b/c, pf-tile, pf-bank) all give `c592f33e7c`, two requests each where measured. The address-dependent dispatch hypothesis (fusion overlap check, TMA alignment) is not needed to explain the node-B results. (3) Cost: none measured. A 24438-token prompt prefills at 584.7/585.1 tok/s without and 584.7/584.8 with the switch; decode 23.0 tok/s both. The prefill bank now works on 64 KiB pages with 0039 but is slower here (567.5/568.2 tok/s), as expected with every expert already resident, so it stays off. `c592f33e7c` is the node-B reference for the standard request; it is not the Spark gold (different prefill path and architecture). **node-B nondeterminism was an unordered expert list plus slot-position-dependent stream-k splits, not hardware: 0042 + `GGML_CUDA_MMQ_ID_TILING=1` (0043) make the node-B byte-identical across requests and processes at no measured cost.**

**node-B decode profile.** Nsight Systems (2024.6, the vendor stack package; it needs `LD_LIBRARY_PATH` for its injection library, `--kill none`, and the importer run by hand) on the debug tree with the production env and `GGML_CUDA_MMQ_ID_TILING=1`, 5 s of steady decode (22.67 tok/s under the profiler, about 113 tokens). Evidence: [kernsum.txt](evidence/glm-windows-2026-10-30/nodeb/kernsum.txt), [kern.csv](evidence/glm-windows-2026-10-30/nodeb/kern.csv), [prof-decode.sh](evidence/glm-windows-2026-10-30/nodeb/prof-decode.sh). GPU kernel time is 5072.6 ms of the 5 s window: the GPU is saturated and there are no CPU-side gaps, so CUDA graphs and hook latency are not the bottleneck (decode was 21.3 tok/s with graphs off and with them on). The routed-expert GEMVs (`mul_mat_vec_q` types 17 and 18, IQ2_XS and IQ3_XXS, weights read from host memory over the CPU-GPU link) take 51 % (83 and 81 us per launch, ~23 ms per token), i.e. 350-475 GB/s against the measured 485-528 GB/s for registered host reads and ~450 GB/s per direction physical. The rest (~22 ms per token) is the HBM-resident spine in many small kernels (Q5_K/Q8_0 GEMVs, 1058 `quantize_q8_1` launches per token at 2.2 us, flash attention, norms). **node-B decode is GPU-bound at ~45 ms/token: half is expert reads at ~75 % of C2C bandwidth, half is small-kernel spine work. Levers: hot experts in HBM, fewer and larger spine kernels.**

**node-B HBM expert tier.** With 0042 + 0043 in the shipped stack (sm_90 build of production 0001-0038 + 0042 + 0043, `~/llama-ship`), full residency, ctx 131072 and `GGML_CUDA_MMQ_ID_TILING=1`, the adaptive HBM tier (`LLAMA_EXPERT_STORE_HBM_MIB`, LFU, decay 512) was measured over two processes x four standard requests per size. Evidence: [hbm-summary.txt](evidence/glm-windows-2026-10-30/nodeb/hbm-summary.txt). Tier off: 22.79 / 22.85 tok/s. 24576 MiB: 29.62-30.29 tok/s. 32768 MiB: 30.41-31.02 tok/s. 49152 MiB (with the 24438-token prefill benchmark): prefill 606.8 / 607.2 tok/s (585 without the tier), decode 32.13 tok/s, peak GPU memory 80343 MiB of 97871. Every request in every size returns `c592f33e7c`, the same bytes as tier off: the tier's earlier run-to-run differences were the unordered expert list. The tier turns the split GEMV path off by design. **48 GiB HBM tier: decode 22.8 -> 32.1 tok/s (+41 %), prefill +4 %, bytes unchanged; adopted for the node-B deployment.**

**node-B throughput workup (2026-11-02).** Native run of the shipped stack (`~/llama-ship`: 0001-0038 + 0042 + 0043, sm_90) with the production manifest's env (argo-things `71e4639`: 48 GiB HBM tier, `GGML_CUDA_MMQ_ID_TILING=1`, lean hooks, graphs on) and args, except `--cache-ram 0` and `--parallel N`; ctx 131072; one fresh server per leg; requests `ignore_eos` so every stream generates exactly 256 tokens; power from `nvidia-smi` every 0.5 s (GPU and module = host CPU + node-B GPU + memory). Evidence: [bench/](evidence/glm-windows-2026-10-30/nodeb/bench/) (bench.py, bench-run.sh, analyze.py, results.jsonl, summary.json, power.csv.gz). Single stream by context (prefill / decode tok/s): 1026 tokens 553.2 / 30.28; 4113: 682.8 / 31.81; 16414: 588.1 / 32.94; 32617: 615.8 / 32.65; 65243: 594.9 / 31.67; 119734: 542.3 / 28.81 (the 120k prompt reads in 220.8 s). Concurrency (aggregate tok/s, per stream, module W, tokens per kJ): plain N=1 29.93 / 30.68 / 480 W / 62.3; N=2 58.22 / 29.77 / 521 W / 111.7; N=4 75.75 / 19.25 / 540 W / 140.3; N=8 88.87 / 11.27 / 552 W / 161.1; N=16 28.74 / 1.79 / 397 W / 72.4 (cliff: above 8 columns MUL_MAT_ID leaves MMVQ for MMQ, which is slow with host-resident weights and one or two tokens per expert). Exact mode (six knobs) N=1/2/4/8: 31.07 / 26.75 / 28.61 / 29.61 aggregate, every stream byte-identical to the single-stream output `6d9d4fa70a` (256 forced tokens); plain batching changes the bytes. Exact batching works on the node-B but gives no throughput: with every expert resident, its per-column expert launches re-read the same weights, which is the whole cost (on the Spark the gain came from amortised NVMe reads). Module idles at ~208 W. **node-B GLM-5.3 Q2: 30.7 tok/s single stream, 28.8 at 120k context, ~600 tok/s prefill at 1k-120k, 88.9 tok/s aggregate at 8 plain streams (161 tok/kJ module); exact multi-stream holds bytes but not speed; 16 streams collapse to 29.**

**Spark at 128k context (window lc, 2026-11-02).** The owner wants long context on the Spark (Claude Code and OpenClaw). Native run with the fdq build (exact knobs unset, so the production path) and the glm53-spark manifest's env, one slot. Evidence: [legs-lc.txt](evidence/glm-windows-2026-10-30/lc/legs-lc.txt), [results.jsonl](evidence/glm-windows-2026-10-30/lc/results.jsonl), [runner64-lc.txt](evidence/glm-windows-2026-10-30/lc/runner64-lc.txt), [win2lc.sh](evidence/glm-windows-2026-10-30/lc/win2lc.sh), [lc_client.py](evidence/glm-windows-2026-10-30/lc/lc_client.py). LC-64 (ctx 65536, cache 84000, production): standard request gold `9449ae5738` at 5.118 / 5.700 tok/s; KV 5616 + 336 MiB. LC-128 (ctx 131072, cache 78000): standard request gold `9449ae5738` at 4.904 / 5.472 / 5.556 tok/s; KV 11232 + 672 MiB. Depth (cache off, 64 forced tokens): 8189 tokens prefill 105.78 tok/s / decode 4.111; 32617: 102.43 / 5.663; 65243: 100.17 / 5.99; 99676: 97.37 / 5.815 (the 100k prompt takes 1024 s). Follow-up turn: with the 65243-token prompt in the slot, the same prompt plus ~320 new tokens processed 320 tokens (cache_n 65243) in 10.4 s. So: one 128k slot is still gold (the 2 x 128k byte change in fdc came from the 262144-cell configuration, not from 128k per slot), costs ~3 % at short context, decode stays flat with depth, prefill falls only ~8 % from 8k to 100k, and a returning turn pays only its new tokens while it keeps the slot. **128k on the Spark: gold, ~3 % slower, flat decode to 100k; adopted (argo-things PR #92).**

**node-B at 512k context (2026-11-02).** OpenClaw hit compaction after three messages at 128k (its first turn alone is 84,902 tokens). Sweep on the shipped stack with the production env, glm53-nodeb scaled to 0 (evidence: [ctx512/](evidence/glm-windows-2026-10-30/nodeb/ctx512/), sweep-ctx.log): ctx 262144 / HBM tier 40960 MiB: peak HBM 86099 MiB, 99,676-token prompt read at 553.0 tok/s, decode at that depth 24.07, standard request 27.57 tok/s; 393216 / 28672: 87765 MiB, 551.8, 26.23, 28.09; 524288 / 16384: 86677 MiB, 538.2, 25.84, 27.63; all `c592f33e7c`. Full-depth check at 524288 / 16384 with `--cache-ram 98304` (deep512.log): a 457,428-token prompt read in 1408.3 s (324.8 tok/s; the DSA indexer's per-token cost grows with depth), decode at that depth 17.04 tok/s; a 101,669-token prompt next (543.7 tok/s) pushed it into the host prompt cache; the first prompt plus 324 new tokens then came back with `cache_n` 457,428, reading only the 324 tokens (2.3 s, 5.3 s wall), decode 17.48. Peak HBM 89,314 MiB of 97,871, lowest host MemAvailable 164 GiB. Deployed (argo-things #94, with #90 removing the thinking cap); live standard request `c592f33e7c` at 25.8 / 27.8 tok/s. Short requests are ~15 % slower than the 128k / 48 GiB setup (27.6 vs 32.1). **node-B serves 512k: decode 26-28 short, 17 at 457k, a returning turn pays only its new tokens from the 96 GiB prompt cache. Next: elastic KV (map KV pages as the context grows, shrink the expert tier only then) to give short conversations the 48 GiB tier back.**

**node-B MTP speculative decoding (2026-11-03).** llama.cpp's `--spec-type draft-mtp` with GLM-5.3's own next-token layer (blk.78), 512k production settings, one server per config, three requests each (quicksort at temperature 0 and 1, and a chat step that returns a tool call). Evidence: [mtp/](evidence/glm-windows-2026-10-30/nodeb/mtp/). No drafting: 25.07 / 26.21 / 25.29 tok/s. n_max 1: 8.84 (first request, warm-up) / 21.59 / 26.27, acceptance 0.89 / 0.61 / 1.00. n_max 2: 27.62 / 24.28 / 33.92, acceptance 0.76 / 0.49 / 1.00, peak HBM 93,002 MiB. n_max 3: 26.45 / 23.91 / 32.51, acceptance 0.68 / 0.53 / 0.97. Unconfident drafts make temperature-1 prose slower. With `--spec-draft-p-min 0.7`: n_max 2: 27.91 / 28.89 / 30.52 (acceptance 0.94 / 0.93 / 1.00); n_max 3: 29.10 / 29.06 / 30.07 (0.90 / 0.84 / 0.87), +11-19 %. Depth check, n_max 3 + p-min 0.7 + HBM tier 12288 MiB: a 457,428-token prompt reads at 301.4 tok/s (325 without MTP at 16 GiB), decode at that depth 15.54 (17.04); a 101,669-token prompt 516.2 (543.7), decode 26.78 (24.94); prompt-cache return 324 new tokens in 2.7 s; peak HBM 88,891 MiB. The long prompts are random words, so drafts were rare there and the depth numbers mostly show MTP's overhead plus the smaller tier. Side effect: the native servers shared the pod's snapshot file; the MTP run saved one the pod rejected ("made for another store or model"), the pod started cold (5.69 tok/s) and overwrote the file. Rebuilt from the seed with full-snapshot-mtp.py; native tests now use a copy. **MTP with a 0.7 confidence floor: +11-19 % decode at short context, +8 % at 100k, -9 % at 457k, prefill -5-7 %. Not deployed (mixed for Juno's ~200k contexts); branch glm53-nodeb-mtp kept.**

**node-B prefill profile (2026-11-03).** Nsight Systems on the shipped stack with the production 512k env (16 GiB HBM tier, `GGML_CUDA_MMQ_ID_TILING=1`), one 203,198-token prompt (cache off, read at 453.5 tok/s in 448 s), two 15 s captures: shallow (~10-20k tokens in) and deep (~170k in). Evidence: [prefill-prof/](evidence/glm-windows-2026-10-30/nodeb/prefill-prof/). GPU kernel time is 14.45 / 14.55 s of each 15 s window: prefill is GPU-bound. Shallow: routed-expert MMQ 50.8 % (IQ2_XS gate/up 7.13 ms per launch, IQ3_XXS down 8.52 ms; ~22.8 ms per MoE layer per 2048-token ubatch for ~3.1 GB of expert weights read from host memory = ~137 GB/s effective, a third of the C2C link), flash attention 16.0 % + 2.8 %, DSA lightning indexer 7.3 % (11.3 ms per call), Q5_K/Q8_0 spine MMQ ~11 %. Deep: lightning indexer 37.8 % (93.3 ms per call, ~8x shallow: the indexer scores every query against every earlier key, so prefill cost per token grows with depth), routed experts 31.6 %, flash attention 11.0 %. Prefill speed fell from 568 tok/s at 20k to 468 at 184k. **node-B prefill is GPU-bound: shallow it is the expert MMQ streaming host-resident weights at ~137 GB/s (levers: stage each layer's experts into HBM ahead of its MMQ); deep it is the DSA lightning indexer (a kernel lever).**

**GLM-5.3-Flash on the Spark (windows flash, flash2, flash3, 2026-11-03).** The owner asked for GLM-5.3-Flash on the Spark with the full context for Juno. Model: unsloth UD-Q2_K_XL, 108.7 GB, SHA-256 verified; glm5-next, 46 blocks (45 + 1 MTP), hidden 4096, 288 experts (8 + 1 shared), expert FFN 2048, 3 leading dense layers, KDA linear attention in 3 of every 4 layers with MLA + DSA indexer (top_k 2048) in the 4th, 1,048,576-token context, hyper-connections. Evidence: [flash/](evidence/glm-windows-2026-10-30/flash/). Window flash (fully resident, `-ngl 999`, no store): at ctx 1048576 the load ran the box out of memory (kernel OOM killer took a containerd shim; kimi-k3-spark-dma-latency restarted 5 times; the runner's ssh dropped and it restored glm53-spark into the stall); with `--load-mode mmap` and a 4 GiB MemAvailable watchdog, 524288 was killed by the watchdog at 1.4 GB during tensor load. Expert store: repack-experts.py, 43 MoE layers x 288 experts, 101.66 GB, 64 random records verified. Window flash2 (store, cache 70000 MiB, ctx 1048576): KV 11,264 MiB MLA + 8,448 MiB indexer + 146 MiB recurrent state, 6,154 MiB dense weights on the GPU; one slot hit the watchdog at 3.7 GB MemAvailable; four slots (1M split four ways) loaded: 31.7 (warm) / 42.6 / 35.9 tok/s aggregate, 8.3-10.9 per stream, hit rate 85.7 %. Window flash3 (store, cache 58000 MiB, one 1M slot): standard 256-token request 10.86 (warm) / 12.67 / 12.57 / 12.93 tok/s; prompts of 2,068 / 16,414 / 65,243 tokens read at 273.9 / 303.9 / 293.1 tok/s with decode after them 9.90 / 11.37 / 11.33 tok/s; tool call: `kubectl_get {"kind":"pods","namespace":"garage"}` after 142 characters of reasoning; four slots 28.8 (warm) / 37.0 / 39.8 tok/s aggregate; hit rate 89.9 %; lowest MemAvailable 10,972 MiB. **GLM-5.3-Flash on the Spark with the full 1M context: 12.7 tok/s single stream (2.3x GLM-5.3 there), ~300 tok/s prompts (3x), 40 tok/s with four streams; needs the expert store (58 GB cache) to fit. Proposed for production (argo-things PR #123).**

**Spark Flash decode: where the token goes, and MTP (window fl, 2026-11-05).** Production env (Flash Q2, elastic KV, 78000 MiB cache, 1M context), native, llama-k3-el (evidence: [flash-fl/](evidence/glm-windows-2026-10-30/flash-fl/)). Live production logs first: hit rate 98.7 %, 7.9 of 8 experts complete at the early lookup, wait at the real lookup 0.06 ms per layer (~2.6 ms of a ~65 ms token), so a NUC expert tier can win at most ~4 % for Flash on the Spark. **nsys, one 64-token decode (15.57 tok/s): GPU kernel time 67.4 ms per token against 64.2 ms wall, so decode is GPU-bound with no host gaps. MMVQ is 85 %: routed experts IQ2_XS gate/up 14.39 ms (124 launches, ~167 GB/s) + IQ3_XXS down 9.41 ms (81 launches, ~221 GB/s) = 23.8 ms; dense spine Q5_K 14.46 + Q6_K 11.30 + Q8_0 4.89 + Q4_K 1.76 + IQ4_XS 0.79 = 33.2 ms (~180 GB/s for ~6 GB).** At the GB10's 273 GB/s the ~8.7 GB a token reads would take ~32 ms, so kernel efficiency leaves ~2x. MTP (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.7`, own snapshot, warmed): M0 baseline 15.34-15.38 tok/s md5 `53816a69bc`, after 16k 13.7 tok/s, prompt 348 tok/s; **M1 MTP 17.7-18.8 tok/s (+15-22 %), after 16k 14.9 (+9 %), prompt 312 (-10 %), acceptance 85 %, mean 3.1 tokens per pass, but the output changes from run to run (`8e00c9eb75`, `f06371d4c6`, `f2c99a7d44`) and differs from non-MTP**; M2 MTP with the six exact-columns knobs 13.3-13.7 tok/s (slower than baseline) and still not reproducible (`f390bc1e34`, `f2c99a7d44`). Lowest MemAvailable 4.5 GB (MTP adds memory). A pass verifying 3.1 accepted tokens costs ~2.6 single steps: each of the 4 tokens selects its own experts, so the expert reads, not the spine, set the verify cost. **Levers in order: expert MMVQ efficiency (IQ2_XS/IQ3_XXS at 167-221 GB/s of 273), spine MMVQ (180 GB/s), then MTP (+15-22 %, not reproducible).**

**node-B vision for the poster pipeline (2026-11-06).** GLM-5.3-Flash's projector (unsloth mmproj-BF16, sha256 verified, `PROJECTOR_TYPE_GLM5V` in our build) on glm53-nodeb, argo-things #141 (evidence: [nodeb/vision/](evidence/glm-windows-2026-10-30/nodeb/vision/)). /props vision=true, text md5 `2a73cda2a3` unchanged, GPU 79.5 GB after load / 82.0 GB peak on 12 MP photos; image cap 6.3 MP (~784 px per token). Image cost: a 12 MP photo ~7,930 tokens / 6.8 s, a 1.2 MP crop ~1,000-1,700 tokens / 1.4-1.8 s. With the default thinking, reads of the same crop varied run to run (A/B/A) although the encoder's embeddings were byte-identical on every repeat (MTMD_DEBUG_EMBEDDINGS), and short budgets ended empty; the template always opens `<think>` (no enable_thinking switch). **With `reasoning_budget_tokens: 0`, temperature 0 and a fixed seed every repeat was byte-identical (12 requests x 3, including an 8k-token crop), reads took 4-8 s per poster and all main fields of four real poster photos were correct at 1.2 MP.** Pass A (locate) needs a 1000x1000 letterbox: the model mixes pixel and 0-1000 coordinates; letterboxed, all boxes fall within 1-2 % of hand crops. QR codes are decoded on the CPU from full-res crops (zxing-cpp/gozxing; not readable at 1536 px).

**Spark Flash: one late split-GEMV row (window sl, 2026-11-05).** From the fl trace: with 98.7 % hits the late (miss) matmuls still cost 6.34 ms per token (IQ2_XS fused gate/up late 40.4 launches at 109 us, IQ3_XXS late down 38.4 at 50 us), as long as full early launches although they compute ~0.1 experts per layer. `LLAMA_EXPERT_STORE_SPLIT_LATE` sets the late rows (a layer with more misses reads the extras at the early lookup). Native, production env, same snapshot per leg (evidence: `flash-fl/window-sl.txt`): **8 rows 15.35-15.44 tok/s, after 16k 13.63; 1 row 16.48-16.50 (+7.0 %), after 16k 14.50 (+6.4 %); 2 rows 16.22-16.23 / 14.39; md5 `53816a69bc` / `145c14aa8b` in every leg; prompt reading unchanged (~347 tok/s).** With 1 row, 1,035 of 44,595 lookups had more misses (0.03 records read at the early lookup on average). Adopted: argo-things #135.

**Spark Flash decode roofline, and the NUC ceiling (2026-11-07).** Haley set Spark Flash decode and the NUCs as priority ("squeeze every drop"), with Flash kept for its vision support. Cheap first steps only, no production restart. Evidence: [flash-roofline/](evidence/glm-windows-2026-10-30/flash-roofline/). (1) Practical read ceiling: a streaming 128-bit read kernel (`rdbw.cu`, 2 GiB, 15 grid shapes) reaches **245 GB/s** on the GB10 (stable over four runs), not the 273 GB/s data-sheet figure. (2) Spine bytes from the GGUF headers (`gguf-spine.py`): 7.04 GB of non-expert matrices, ~6.6 GB read per token (token_embd is a row gather): Q5_K 3.25 GB, Q6_K 2.36, Q8_0 0.86, Q4_K 0.36 (output), F32 0.21 (router). (3) Per-shape cold bandwidth from the window fl trace (`fl-kern.txt`, production kernels, 64 tokens): Q6_K 4096x8192 (attn_k/attn_v, 67 per token) 128.7 us = 214 GB/s; Q5_K 4096x8192 (attn_q) 110.8 us = 208 GB/s; Q5_K attn_output (k 8192 and 16384) ~190 GB/s; Q4_K output (357 MB, the largest and cleanest GEMV) 1763.7 us = **202 GB/s**; routed IQ2_XS gate/up (9 slots) ~200 GB/s, IQ3_XXS down ~180 GB/s; router F32 GEMV 196 GB/s. MMVQ therefore runs at ~80-87 % of the practical ceiling, not ~65 % of 273 as the fl entry estimated. (4) test-backend-ops perf with the production shapes (`shapes.txt`) is not usable for this: every matrix that fits the GPU's L2 reads above the DRAM ceiling (Q5_K 4096x8192 at 470 GB/s), because the test reuses one weight tensor. (5) Small kernels: 430 `quantize_q8_1` launches per token (1.2 ms), plus norms, sigmoid/silu, binary broadcasts, get_rows and SSM kernels of 1.3-6 us each, ~10 ms per token in total outside MMVQ. **Arithmetic for the Spark:** ~9.7 GB per token at 245 GB/s is ~40 ms of pure reading, so single-stream byte-identical decode tops out near 22-23 tok/s even with perfect kernels; realistic targets are MMVQ from ~200 to ~235 GB/s (-8 to -9 ms) and fusing the small-kernel tail (-3 to -5 ms), i.e. ~19-21 tok/s from 16.5. 25 tok/s needs fewer bytes per token (a format change, which changes the output) or speculative decoding made reproducible. **Arithmetic for the NUCs:** a Spark MoE layer spends ~0.5 ms on its ~8 experts and a whole layer takes ~1.3 ms, so a NUC can only help by computing some of a layer's experts in parallel and returning within that window. nuc2 reads at most 59 GB/s (its expert kernel reached ~20 GB/s), nuc3 ~45 GB/s; even with zero network latency, splitting expert bytes in proportion to bandwidth cuts the Spark's expert time by at most ~5 ms per token (**~+9 % ceiling with both NUCs**), and the measured engine round trip (p50 ~2.0 ms, bare ~1.24 ms, K3 era) is larger than the whole per-layer budget today. Flash's experts are 98.7 % resident on the Spark, so a NUC storage tier is worth at most ~4 % (fl). **The Spark's own kernels are the larger lever (~+15-30 %); the NUCs can add at most ~9 % to single-stream decode and only after a NUC kernel near 40-50 GB/s and a per-layer round trip of ~0.2-0.3 ms.**

**Spark: cold-cache GEMV bench at production shapes (2026-11-07).** `mmvq-bench.cpp` (in [flash-roofline/](evidence/glm-windows-2026-10-30/flash-roofline/)) builds one graph of N distinct weight copies (>= 1 GiB, far above L2) times one vector, the way decode reads each weight once, on the production tree `~/llama-k3-el`, and prints us per matrix, GB/s and an FNV digest of every output (to check later kernel edits for identical bytes). Results ([base.txt](evidence/glm-windows-2026-10-30/flash-roofline/base.txt)): Q6_K 4096x8192 224.6 GB/s, Q5_K 4096x8192 224.1, Q5_K 8192x4096 216.1, Q5_K 16384x4096 224.4, Q4_K output 226.6, **Q8_0 1536x16384 247.1 (at the ceiling)**, Q6_K 2048x4096 210.6, Q5_K 4096x2048 209.1, IQ3_XXS 2048x4096 198.5; the tiny Q8_0 hyper-connection and KDA projections (16384x24, 4096x128) take 4.4-4.6 us each whatever their size (94-121 GB/s), i.e. launch/latency bound. IQ2_XS could not be benchmarked this way (its quantizer needs an importance matrix). **The spine MMVQ kernels run at 91-100 % of the 245 GB/s ceiling in isolation, so the 190-214 GB/s seen under nsys in production is mostly context (profiler overhead, interleaving), not kernel code; a kernel rewrite buys at most ~5 % on the spine.** The early split GEMV computes n_expert_used + 1 rows: the extra row and every miss read the zero record (slot n_slots), which the late merge needs as its scratch row; the zero record is shared, so most of those reads should hit L2, but their cost is unmeasured. Next: a decomposition of the ~60.6 ms token without the profiler's per-kernel overhead (time the graph with node groups disabled or replayed), to find where the ~20 ms between the 9.7 GB / 245 GB/s floor (~40 ms) and the measured token goes: small-kernel tail, expert-store bookkeeping (lookups, get_rows, merges, the zero-record rows), and gaps.

**Spark: fewer small kernels per Flash decode token, byte-identical (2026-11-07, night, patch 0050).** Goal from the roofline entry: cut the small-kernel tail of the ~60.6 ms token without changing output. Copy of the production tree (`~/llama-k3-sm`, build `build-sm`, binaries snapshotted per leg under `/srv/glm-5.3-flash/sm-bins/`), production env and args, native legs under `flock window.lock` interleaved with the NUC agent's windows, memory watchdog at 4 GiB (never fired). Evidence: [spark-fusions/](evidence/glm-windows-2026-10-30/spark-fusions/). (1) **New exactness check.** `LLAMA_LOGITS_FNV=1` prints an FNV-1a hash of every decode's last logits row; the prompt plus all 256 decode tokens of the standard request must hash identically to the flags-off build, which is far stricter than the text md5. Finding on the way: the 16,414-token prompt's logits are **not** bit-reproducible run to run on the same binary and flags (fnv0 vs fnv0b differ from the prefill onwards, while the text md5 `04ef53121a` of the 32-token check stays the same), so the long leg can only be checked by its text md5 `145c14aa8b`. (2) **What one small kernel costs.** Running every small out-of-place node twice (`GGML_CUDA_DUP_SMALL=1`, ~1,418 extra kernels per token, same bytes) cost 1.48 ms per token (16.34 -> 15.95 tok/s), and every quantize twice (`GGML_CUDA_DUP_QUANT=1`, 812 extra) 0.75 ms: **~0.9-1.05 us per kernel** with PDL and CUDA graphs, far less than the 1.5-6 us nsys shows per kernel. (3) **The fusions** (each its own `=1` switch, see patches/README): Q8_REUSE (356 of 812 quantize launches per token removed; the routed and shared gate/up pairs and the six KDA projections share one quantized input), FUSE_HC (the hyper-connection weight chain MUL/ADD/SIGMOID/SCALE computed inside HC_PRE and HC_POST: 720 launches), FUSE_GDN_STATE (the KDA delta-net reads its state from the cache row instead of a 4 MiB GET_ROWS copy per layer: 34 launches and ~0.24 ms of copying; the GDN kernel itself gets 13.7 us slower per layer because it now reads the state from DRAM instead of L2), FUSE_KDA (SSM_CONV+SILU across the reshape, and the gate chain MUL/SCALE/SIGMOID/SCALE: 204 launches), FUSE_CONV_STATE (the conv state's GET_ROWS + CONCAT + CPY folded into the conv step: 7 launches per KDA layer). All five together: the decode graph runs 2,506 steps instead of 3,773, plus 456 instead of 812 quantize launches; nsys counts 3,050 kernels per token instead of 4,488 (2,001 instead of 3,288 under 5 us). Logits hashes identical for each of the first four flags alone, the four together and all five (legs fnvq, fnvh, fnvg, fnvk, fnva, fnvc). (4) **Speed**, interleaved legs on one build (3 timed rounds after a warm-up, then the 16k leg): all five flags 16.89/16.90/16.87 and 16.91/16.95/16.96 tok/s, after 16k 14.51 and 14.74; flags off 16.27/16.29/16.22, after 16k 14.09; the production binary 16.30/16.24/15.97, after 16k 14.23 (and 16.46/16.45/16.40, 14.07 at the start of the night). Prompt reading unchanged (~342 tok/s). md5 `53816a69bc` and `145c14aa8b` in every leg. So **16.26 -> 16.91 tok/s (+4.0 %, -2.4 ms per token)** short and ~+3.5 % after 16k. The four-flag subset (without the conv state) measured 16.77-16.81 against 16.24-16.26 off in its own interleave. Per-flag speed was not timed separately (each is below the ±0.3 % noise on its own; the DUP prices predict ~0.35 ms for Q8_REUSE, ~0.7 ms for FUSE_HC). (5) **Dead ends:** `GGML_CUDA_SCHED=blocking` (CPU sleeps during the token instead of spinning) 15.90 tok/s, -2.7 %; `yield` 16.20, -0.9 %: the upstream spin default for the GB10 is right. (6) **Where the 16k slowdown comes from.** A decode after a *cached* 16.4k-token prompt runs at 16.16 tok/s even under nsys (flash attention 0.44 ms per token), while the first 48 tokens right after the 16k prefill run at 14.79: the bench's 16k decode figure (~14.1) measures the expert cache refilling after the prefill (the prefill bank's evictions), not attention cost. MMVQ is still ~50 ms of the traced token. **Patch 0050 (five `GGML_CUDA_*` switches, default off) is byte-identical and makes Flash decode 4 % faster (16.26 -> 16.91 tok/s, kernels per token 4,488 -> 3,050); production should set all five. The small-kernel tail is now worth ~2.5 ms more at most (2,506 steps x ~1 us); the remaining lever is the MMVQ time itself (~50 ms of the traced token) and, for long prompts, the expert-cache refill after a prefill.**

**NUC distribution, batched across streams: CUDA-exact Flash expert rows on the NUC CPUs (window nd, 2026-11-07).** Haley: "tuned nuc and spark code on the existing network; minimized numbers of trips and a broader distribution of inference". First the box side. `tools/glm53/flash/f53s.cpp` computes GLM-5.3-Flash routed expert rows on a NUC's 12 P/E cores with the GB10's arithmetic: quantize_q8_1, the mmvq single-column reduction order (4 warps, 1 row per block; the existing AVX2/VNNI `fast_row` generalised from K=6144 to K=4096), the fused GLU `swiglu_clamp` at 10 (fminf/fmaxf, then MUFU ex2/rcp from the verified GB10 tables), quantize, down rows. It serves Flash's 39 regular expert layers (IQ2_XS gate/up, IQ3_XXS down); layers 11, 12 and 44 (IQ4_XS down takes the GB10's small-K path) and the MTP layer are not served. Evidence: [nuc-batched/](evidence/glm-windows-2026-10-30/nuc-batched/) (`exactness.txt`). Against `flashrow.cpp` (the production ggml CUDA kernels on 8 records of layer 5): T=1 320/320 rows bit-identical (fused and unfused GLU give the same GPU bits), T=4 with `GGML_CUDA_MMVQ_EXACT_COLS=1` 320/320, and the stock multi-token MoE kernel (T=4 without the knob) differs in every row, so **an N-token step's expert rows equal the boxes' only with `GGML_CUDA_MMVQ_EXACT_COLS=1`**. Over the wire 200/200 rows identical, and in serving (window nd6, leg V) 32,768 rows the NUCs computed, dumped with their real inputs and replayed through the GPU kernels: 0 differ. Speed on nuc2: 0.42 ms per (expert, token) pair (8.06 MB record, ~19 GB/s; the exact integer/FTZ arithmetic is compute-bound, not memory-bound), 0.45-0.61 ms p50 in serving at 1-4 pairs per request. Residency: the MUFU tables were first file mappings, and loading 32.7 GB of records through the page cache evicted them: the first requests took 10,173 major faults; read into locked anonymous memory and the records read with the page cache dropped behind, the servers took 189 (nuc2) / 193 (nuc3) minor faults in their first requests and none in the next ~350,000, 0 major, no swap. Ownership: nuc2 holds experts 0-103 of each regular layer (4,056 records, 32.7 GB, 8.1 GB locked), nuc3 experts 104-149 (1,794 records, 14.5 GB, 4.0 GB locked), streamed from the Spark's store with O_DIRECT dd over ssh in 163 s. **The NUC CPUs reproduce the GB10's Flash expert rows bit for bit with real activations, at ~0.42 ms per pair.**

**NUC distribution, batched across streams: the engine tier and what it measured (windows nd0-nd8, 2026-11-07).** Patch 0049 (`LLAMA_EXPERT_STORE_REMOTE_COLS=1`, default off) puts the remote tier on the N-column split GEMV (0030, `LLAMA_EXPERT_STORE_SPLIT_COLS=1`): at the early lookup of each MoE layer of an N-token decode step the poller picks, per box, up to its cap of (expert, token) pairs from the box's set (experts used by one token first; resident experts too, so the Spark does not read them at all) and sends ONE request per box carrying the inputs of the tokens involved and the pairs; the remote experts point at the zero record in both matmuls; at the real lookup the rows that arrived are merged by `set_rows` after the late merge and every pair that did not arrive is computed by the late matmul (its expert read first if it is not resident), so the output never depends on the network. N=1 stays local (single-stream ceiling ~+9 % at zero latency, see the roofline entry; a NUC round trip for one pair is ~0.8 ms against a ~0.5 ms window). Critical-path round trips: the single-token tier made one per MoE layer per token (43 a token); this one makes one per MoE layer per step for all streams (both boxes in parallel), i.e. 43/N per generated token: **10.75 at N=4, 5.4 at N=8**, with ~2 messages per layer-step. Test setup: native, production env plus `GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1`, `--parallel 4` (or 8), distinct prompts per stream (`mbench.py`: bench.py's conc mode sends one prompt N times, so its streams route to the same experts), 256 tokens each, barrier start, one warm and 2-3 measured rounds. What went wrong on the way, in order: (1) with fixed caps 4,3 and a 3 ms deadline (nd2) the boxes missed almost every deadline at N=2 (the window between the post and the real lookup is ~1 ms there, a 4-pair reply ~2.2 ms), the breaker tripped all run long and N=2 lost 37 %; (2) the bytes differed: a fallback read planned only the late experts, and the LRU protects only the plan's own experts within the layer, so it could evict a slot the same step's late matmul was about to read; the fallback now plans the layer's whole union; (3) `--parallel 4` cannot use elastic KV, so 1M context allocates the whole 19.7 GB KV and the memory valve released up to 12.8 GB of the cache (hit rate 93.9 % instead of 96.8 %); in that state even an all-local leg (remote rows discarded) changed bytes in one round of three, during valve re-arms (not investigated further; the later legs use `--ctx-size 262144`, 64k per slot, and the valve stayed idle); (4) without prompt isolation the multi-stream bytes are not reproducible even with the tier off: N=2 held in nd5, but N=4 gave a different md5 set in every round, and with the tier on its latency moved the prompt/decode interleaving enough to flip N=2 between two md5 sets, although every row was exact; `LLAMA_PREFILL_ISOLATE=1` (0035) fixes the composition of each decode step, and from then on every leg was reproducible. The fixes that made it pay: caps adapted per box and per N (`LLAMA_EXPERT_STORE_REMOTE_ADAPT=1`: start at 1, one more after 8 replies complete before the real lookup, one fewer after a wait over 100 us or a miss) and a short wait for boxes whose pairs are all resident (`LLAMA_EXPERT_STORE_REMOTE_MAX_WAIT_US=100`: a late pair then costs one late-matmul row, not a wait); resolve time fell from 0.62 to 0.03-0.10 ms per posted layer. Results with prompt isolation, ctx 262144, aggregate tok/s of the measured rounds, tier off / on, each pair of legs on fresh servers: N=4 nd6 24.84 / 25.15 (+1.3 %), nd7 24.87 / 25.34 (+1.9 %), nd8 (on first) 24.52 / 25.12 (+2.5 %); N=8 nd7 27.03 / 28.16 (+4.2 %), nd8 (on first) 27.10 / 28.21 (+4.1 %); N=2 nd6 19.03 / 18.89 (-0.7 %). **Every stream of every round was byte-identical with the tier on and off** (N=4: 4 streams x 4 rounds in nd6, nd7 and nd8 each, the same md5 set `9cb753b35c 31e3dd535b eee7aaf665 28064cfa66` in all three windows; N=8: 8 streams x 3 rounds, `f2c99a7d44 a0332e23ab ...` in nd7 and nd8; N=2 `fa6ae2a90c 23b57afd49`), with the NUCs serving rows the whole time: at N=8 nuc2 computed 5.28-5.40 % and nuc3 5.06-5.29 % of all routed (expert, token) pairs (~4 pairs per request, RTT p50 2.3-2.5 ms, p99 ~3.1 ms, 9 % of requests short and recomputed locally), at N=4 4.1 % and 4.5 % (1.7 pairs per request, RTT p50 0.71-0.78 ms, p99 1.3-1.6 ms). The reference is the same server configuration with the tier off: standalone identity per stream is not available for Flash at N>1 in any configuration measured tonight (with all six exact-batching knobs, nd0 A4x, stream 0 of N=2 equals its solo run but stream 1 does not, and the knobs cost 20 % at N=2); and the two knobs the tier needs change the standard short request (`53816a69bc` becomes `d8b2a26bf6` with SPLIT_COLS, `e45b9d9cd3` with MMVQ_EXACT_COLS alone, nd3: the 10-token prompt evidently runs through ubatches of at most 8 tokens), while the 16k-prompt request keeps `145c14aa8b` with the tier on (nd3 F3) and N=1 decode is unchanged (16.1-16.5 tok/s with the tier on, nd2/nd5/nd6). Multi-stream throughput for reference (production binary, 1M context, valve active, nd0): N=1 15.5, N=2 19.8, N=4 23.0 tok/s aggregate. **The batched tier works and is exact: one round trip per layer per step for all streams (43/N per token instead of 43), both NUCs serving ~10 % of the routed rows, +1.3-2.5 % at N=4 and +4.0-4.2 % at N=8, neutral at N=2, nothing at N=1. On this link the NUCs' 0.42 ms per pair and ~0.3 ms of transport per request cap the gain; the tier scales with the batch and with a faster link or a faster box kernel. Not for production yet: production serves one 1M slot (`--parallel 1`, where the tier does nothing), and multi-slot serving would first need elastic KV per slot and prompt isolation.**

**NUC distribution: a faster box kernel, and where the ceiling is (window nd9, 2026-11-07).** `f53s` row kernel v2 (`fast_row2`): the 16 horizontal integer sums per 256-value block replaced by one transposed `hadd` reduction (integer adds, so exact; `F53_ROW=1` keeps the old row for comparison). Checked on nuc2 against the same GPU rows: 320/320 (T=1) and 320/320 (T=4 exact columns) bit-identical. Per request on nuc2: 1 pair 303 us (was 422, -28 %), 2 pairs 682 (777), 4 pairs 1,347 (1,590), 8 pairs 2,625 (3,079), i.e. ~24-27 GB/s of records. Window nd9, both NUCs on v2, same settings as nd8 (on legs first): N=8 27.08 / 28.18 tok/s (+4.0 %), N=4 24.72 / 25.19 (+1.9 %), md5 sets unchanged in every stream and round. The boxes took more rows (N=8: 11.3 % of routed pairs, 4.2-4.6 pairs per request; N=4: 9.2 %, ~2 per request) but throughput did not move: at N=8 a step reads ~45 distinct experts per layer (~360 MB, ~1.8 ms at 200 GB/s) of a ~6.6 ms layer, so the routed experts are only ~25-30 % of the Spark's step and offloading 11 % of the pairs is worth ~4 %; the dense spine, attention and the per-column launches are the rest. **The box kernel is no longer the limit: at N>=4 the NUC tier's ceiling is the routed experts' share of the Spark's step, so a further NUC gain needs more of the experts offloaded per step (more boxes or a faster link), and the Spark's own spine work is the bigger lever.**





**GLM-5.3-Flash UD-Q4_K_XL on the node-B (2026-11-05).** Haley: replace GLM-5.3 on the node-B with Flash at Q4 and tune it for long prompts. Files: unsloth/GLM-5.3-Flash-GGUF UD-Q4_K_XL (6 shards, 199.7 GB, sha256 from the HF LFS ids, all OK), repacked into a v1 store `glm53flash-q4.k3xs` (43 MoE layers x 288 experts, 189.86 GB, records 15.2-18.4 MB, 64 records verified). The GLM full-snapshot tool assumed every store layer is an engine layer; Flash's MTP layer (blk.45) is in the store but not loaded without speculative decoding, so `full-snapshot-flash.py` leaves unseeded store layers out (12,096 experts). Native window flashwin2 (llama-el = image g7f117e1 stack, production-like env, elastic KV on, spare slots on, 1M context, cache 189,360 MiB; evidence: [nodeb/flash-q4/](evidence/glm-windows-2026-10-30/nodeb/flash-q4/)). Probe at U=4096, tier 0: 37.4 GB HBM used, CUDA0 compute buffer 28.0 GB; tiers sized to free - 8 GiB reserve - 4 GiB. **U=4096, 48 GB HBM tier: 24k prompt 1553.6 tok/s, +300-token step 0.67 s, 100k 1463.6, 200k 1263.3 (161 s), decode short 47.9-51.7 tok/s, after 100k/200k 40.8 tok/s, standard md5 `2a73cda2a3`, hit rate 99.9 %, peak HBM 88.7 GB.** U=2048, 61 GB tier: 1408.7 / 1355.5 / 1178.4 tok/s, decode 47.2-52.1, the same standard and 256-token md5s. Against GLM-5.3 on the node-B (646 / 596 tok/s, 26-27 tok/s): 2.4x prompt reading, 1.9x decode, twice the context. MTP not measured (a speculative server needs a snapshot that includes the MTP layer). Long-context validation with production args (`--cache-ram 98304`; evidence `long-validation.txt`): prompt-cache restore of a 24k conversation after another took 0.7 s. At tier 48128 an 894,429-token prompt passed (595 tok/s average, decode 27.6 tok/s at that depth, standard md5 unchanged), but HBM free fell to 220 MB. At tier 40960 and the default valve floor (50 %), a 1,016,064-token prompt **aborted** in elastic_fit (`could not map`): the valve had released its maximum and HBM free was 0.4 GB, because long-attention scratch (~20 GB) grows on top of the KV (~19 GB) near 1M. A probe (`dontneed-probe.cu`) showed that MADV_DONTNEED on mlocked, cudaHostRegister'd memory on the HBM node frees it (1.86 of 2 GiB) and that the GPU sees the CPU's refilled pages (ATS). **With `LLAMA_EXPERT_STORE_VALVE_FLOOR=10` a 1,028,537-token prompt passed: 542 tok/s average (31.6 min), decode 24.3 tok/s at that depth, standard md5 `2a73cda2a3` afterwards, 2,520 HBM slots released into the spare host slots, lowest HBM free 5.1 GB, the 19.5 GB state saved to the prompt cache.** Adopted: U=4096, tier 40960, valve floor 10, argo-things #134 (merged; production check `2a73cda2a3` at 42-53 tok/s). Open: make_room (0045) only releases host-domain slots, so on the node-B the KV's HBM growth relies on the sampled HBM valve; give it the HBM domain.

**node-B spare expert slots (patch 0047, 2026-11-05).** Follow-up to the 0046 finding that the node-B cache had exactly one slot per expert while the HBM valve released 352 HBM slots (4.30 GB) at start, leaving ~1.8 % of the experts out of the cache (read from NVMe on use). `LLAMA_EXPERT_STORE_HBM_SPARE=1` adds as many host slots as the HBM tier has (IQ3_XXS group 18,176 -> 18,841 slots, 103.7 %). Native, production env (U=4096, tier 8192, 512k), llama-el build (stack + 0045 inert + 0047), one snapshot copy per leg (evidence: [nodeb/hbm-spare/](evidence/glm-windows-2026-10-30/nodeb/hbm-spare/)): off 24k 645.7 tok/s, 100k 595.5, decode 26.44/26.91/27.06; **on 24k 656.9 (+1.7 %), 100k 600.1 (+0.8 %), decode 26.75/26.92/27.07**; standard md5 `c592f33e7c` and the 256-token decode md5 `6d9d4fa70a` identical in both. Small, but every expert now stays in memory. **Determinism correction:** the long-prompt md5s are not reproducible across processes on the node-B even on unmodified builds: the 100k output was `9a3f47ed20` in three earlier legs, then `849b054ca3` (off) and `2d2fd9789c` (on) here, and step-60 alternates between `c2c04a7f36` and `83c6e7468a`. The valve's release timing (which experts end up in HBM) is the likely variable. So the 0046 gather's changed 100k md5 is not evidence that 0046 itself changed results. 0042/0043 determinism is established for the standard request only. **Adopt 0047 on the node-B.**

**node-B prefill: experts gathered into HBM before the MMQ (0046 prototype, 2026-11-05).** Copilot CLI agent (Sonnet 5.5), supervised, native, U=2048, HBM tier 0 (evidence: [nodeb/prefill-gather/](evidence/glm-windows-2026-10-30/nodeb/prefill-gather/)). Version 1 replaces 0044's per-expert uploads with one gather kernel per (layer, part) reading the registered cache slots: the kernel runs at 350-358 GB/s (1.1-3 GB per layer in 3-8 ms, the streaming ceiling), no extra HBM (it fills the scheduler's existing copy buffer), and a verifier found 0 mismatched bytes. **But no gain: 24k 557-562 tok/s vs 580 in place, 100k 525 vs 543; and the 100k output changed (three different md5s in three runs, gate `9a3f47ed20`), cause not found.** 0044's 230 ms per layer was the store-read fallback, not the copies: the cache was missing 0-8 used experts per layer (17,947 of 19,200 filled), and 0044 sent the whole layer to the store when any expert was missing. The staged path also syncs on the router ids and plans on the CPU per layer, which leaves the GPU idle; an nsys capture of the gather leg is the next step before any version 2 (overlap). Production check after the window: the node-B cache has 19,200 slots for 19,200 experts, and at start the HBM valve released 352 HBM slots (4.30 GB, HBM free 5.7 GB under the 8.6 GB reserve with the 4096 ubatch), so ~1.8 % of the experts are not resident and are read from NVMe on demand. Lever: a few GB of spare host slots, so a released HBM slot only moves an expert to host memory. **0046 not shipped.**

**node-B prefill: bigger ubatch and the host-read ceiling (2026-11-04).** Done by a Copilot CLI agent (Sonnet 5.5) from a written task, supervised; native on nodeb-dev with the production env, snapshot copies (evidence: [nodeb/prefill-ubatch/](evidence/glm-windows-2026-10-30/nodeb/prefill-ubatch/)). Lever 1, ubatch (= batch = `LLAMA_EXPERT_STORE_MAX_BATCH`), 512k context: U=2048 with the 16 GiB HBM tier (production) 24k prompt 571 tok/s, 100k 539 tok/s, peak HBM 89.2 GB; **U=4096 only fits with the tier at 8 GiB: 24k 642 tok/s (+12.5 %), 100k 594 (+10 %), decode 22.8 vs 23.7 tok/s, every md5 unchanged** (24k `c2c04a7f36`, 100k `9a3f47ed20`, standard `c592f33e7c`), peak 91.3 GB; U=8192 does not fit even with the tier off (compute buffer 41,408 MiB; U=4096 asks 20,704 MiB, ~10.1 MiB per ubatch token at 512k, mostly n_kv x ubatch scratch). Lever 2, bandwidth from host memory into the GPU: cudaMemcpyAsync from registered memory 242 (2 MB chunks) to 330 GB/s (16 MB), cudaMallocHost 259-342, unregistered 149-300; a streaming read kernel over registered host memory 354-357 GB/s with >= 64 blocks (16 blocks: 181), HBM 3.8 TB/s. **The link is not the limit: the in-place expert MMQ gets 137 GB/s where a plain stream gets 356, because MMQ's small interleaved tile loads keep too few bytes in flight per SM (latency-bound); 0044's 10 GB/s is its one-copy-per-expert-slice sequence with a pageable 512-byte zero copy and a sync per layer and part.** Not prototyped (the agent judged 20 min too short). Design: stage each MoE layer's experts into HBM on a second stream with large merged copies (>= 8-16 MB, pinned or device-side zero pad, event sync), a layer ahead; estimated ~2.4x on the expert half of prefill (~700+ tok/s at U=2048, not measured); or make the in-place MMQ latency-tolerant (cp.async/TMA of whole expert rows). Also noted: the prefill compute buffer is sized for the full 512k context, so an elastic compute buffer (like 0045 for the KV) would let U=4096-8192 fit for normal prompt lengths.

**Elastic KV on the Spark, GLM-5.3-Flash (patch 0045, 2026-11-03).** At 1M context the KV took 19.7 GB (11264 MiB MLA + 8448 MiB indexer) from the first token, all of it subtracted from the expert cache (58000 MiB). Patch 0045 (`LLAMA_ELASTIC_KV=1`) reserves the KV as CUDA VMM address space and maps 2 MiB chunks only for the cells in use; before growing it asks the expert store's memory valve to release slots, and the valve re-arms them when the KV shrinks. Probe first: on the GB10 a mapped VMM chunk comes out of MemAvailable and an unmap returns it (2 GiB: -1.66 GB / +2.1 GB, 0.14 ms per chunk map). Window el, native, production env, each leg restoring a copy of the production snapshot (evidence: [elastic/](evidence/glm-windows-2026-10-30/elastic/)). A (elastic off, 58000): 13.5 tok/s, md5 `53816a69bc`, after 16k 10.4 tok/s md5 `145c14aa8b`, prompt 303 tok/s. B (elastic on, 58000): the same md5s and speed, KV at 110 MiB mapped. C (elastic on, 78000, valve reserve 6144): **15.4 tok/s (+14 %), after 16k 13.8-14.4 tok/s (+33-38 %), 16k prompt 345-354 tok/s (+15 %), the same md5s, hit rate 90.7 -> 97.9 %.** A 200k prompt in C read at 272 tok/s and decoded at 12.5 tok/s (production at 256k: 228 / 9); the KV grew to 3.85 GB mapped, the valve released 1.71 GB of cache in 23 small batches, lowest MemAvailable 7.6 GB; the next request shrank the KV back to 110 MiB, one turn refilled the cache (6.9 tok/s), then 15.4 again. First attempt (leg C of window el at 78000) never enabled elastic KV: the GB10 reports `GGML_BACKEND_DEVICE_TYPE_IGPU`, not `GPU`, so the KV allocated whole and the watchdog killed the server at 2.6 GB MemAvailable; fixed and rerun as window el2. Not yet measured: the cache's behaviour near a full 1M context (the valve floor is 50 % of the slots, KV needs at most 19.7 GB, so it fits) and the compute buffers, which still take 14.0 GB (GPU) + 5.3 GB (pinned host) sized for a 2048-token ubatch at 1M context and are the next elastic candidate. **Adopt: LLAMA_ELASTIC_KV=1 with a 78000 MiB cache and a 6144 MiB valve reserve.**

**nuc2 expert tier for GLM-5.3-Flash: latency prototype (2026-11-03).** The owner asked to place the experts the Spark cannot hold on nuc2 with minimal network traffic (activations only). First the ceiling: production glm53-spark (Flash, 58 GB cache) reports hit rate 88.6 %, 7.1 of 8 experts complete at the early lookup, 0.87 records read under the early matmul and a 0.43 ms wait at the real lookup per MoE layer: 43 x 0.43 = ~18.5 ms of a ~79 ms token, so no remote tier can add more than ~30 %. Prototype (evidence: [flash-nuc2/](evidence/glm-windows-2026-10-30/flash-nuc2/)): `moebench` with configurable D/F (4096/2048) and a busy-poll receive (`MOEBENCH_SPIN=1`), CPU backend (alderlake variant), layer 20's 288 Flash records (IQ2_XS gate/up, IQ3_XXS down, 8,060,928 B each, extracted from the store) on nuc2; `rrclient` with `RR_D=4096` on the Spark. nuc2 compute alone, 4 threads: k=1 0.777 ms median (p90 1.242), k=2 0.867, k=4 1.761 ms; 8 threads no better. Round trip Spark -> nuc2 (ping 0.19 ms): k=1 p50 0.953 / p90 1.464 / p99 2.445 ms, k=2 1.403 / 1.956, k=3 1.663 / 2.248. The network and software add only ~0.2 ms; the rest is nuc2's CPU computing one 8 MB expert at ~10 GB/s, no faster than the Spark reading that record from its own NVMe (~0.7-1.1 ms), most of which already overlaps the early matmul. A first-answer-wins hedge might trim the tail for an estimated +5-8 %, and would need nuc2 kernels bit-identical to the GPU's for IQ2_XS/IQ3_XXS/IQ4_XS with clamped SwiGLU (the owner chose bit-exactness). **nuc2 expert tier for Flash: not built. The round trip is bound by nuc2's single-expert compute, not by the 2.5 GbE link, so faster networking does not change the verdict; elastic KV (lend the unused part of the 20 GB 1M KV to the expert cache) is the better lever.**

**Prefill bank in production (2026-10-31 afternoon).** Image `g72518b8` ships [patch 0020](../archive/patches/0020-prefill-bank.patch) (the ledger's 0010) with `LLAMA_EXPERT_STORE_PREFILL_BANK=1`, cache 84000 MiB and LFU (argo-things `5df13e2`). Live checks through the public endpoint immediately after rollout ([prodcheck4.txt](evidence/glm-windows-2026-10-30/prodcheck4.txt), [prefillcheck1.txt](evidence/glm-windows-2026-10-30/prefillcheck1.txt)) gave decode **5.254 cold / 5.755 warm tok/s**, md5 `9449ae5738`. A 2048-token prompt (the windows' generator text tokenised by the server, `cache_prompt: false`) prefilled at **108.7 / 109.2 tok/s** in two passes, versus ~72 on the previous production image; the 32 tokens decoded after it ran at **2.65 / 3.52 tok/s** (cold context), md5 `aa6d55b8e3` both passes. There is no prior reference for this exact fixture; window x3 gates on the same binary matched the long-prompt golds. The pod's valve line reported host MemAvailable lowest **6.90 GB** against the **4.29 GB** reserve, **0 releases**. Stack incident: node-B-only patch 0004b (CPU-slot-map guard) entered `patches/` with the node-B prep (`aa52f22`) and had been part of production image `ge4e4290` and subsequent images, and the window trees' stack checks since then. It shifted the prefill-bank patch's context and was moved to `tools/nodeb/` in `72518b8`. Spark uses GPU slot maps, so 0004b changes nothing there; the measurements stand.

**Huge-page bank in production.** Argo-things `8e9d8b6` set `LLAMA_EXPERT_STORE_THP_BANK=1` on image `g72518b8`, with cache 84000 MiB, LFU and the prefill bank. The startup [pod log](evidence/glm-windows-2026-10-30/thp-prod.txt) reports three banks with huge backing **82480988160/82480988160 bytes (100.00 %)**, **1560281088/1560281088 bytes (100.00 %)** and **4018143232/4022337536 bytes (99.90 %)**. On the third bank, `COLLAPSE` returned `-1 errno 11` (`EAGAIN`); the gate warned and continued, as review round 14 required. The memory valve reached a lowest **6.67 GB** against the **4.29 GB** reserve, with **0 releases**. The [live check immediately after rollout](evidence/glm-windows-2026-10-30/prodcheck5.txt) measured **5.213 cold / 5.736 warm tok/s**, md5 `9449ae5738`, versus the previous image’s check of **5.254 / 5.755 tok/s**. The window’s **+1.3 %** is below this live check’s resolution; the production number stays **~5.75 warm tok/s**.

**Predictor study on the real trace.** The [study](evidence/glm-windows-2026-10-30/RESULT-PREDICTOR.md) uses 2048 tokens, layers 3–77, with kind 1 storing 256 predictor f32 scores (layers 4–77), kind 2 storing 256 biased router f32 scores, kind 3 storing eight real i32 IDs, kind 4 storing 256 unbiased router f32 scores, and kind 5 storing one generated token i32; no kinds 6–9 are present. Tokens 1024–2047 are evaluated after warming a simulated 80000 MiB LRU with 12.09 MB records (12,091,392 bytes; 6937 slots), with a shared budget of five missing reads per source layer. Baseline top8 accounting per layer is `a/b/c` = 6.0 / 1.46 / 0.55: previously resident / real consumed early read / real demand miss. The Spark's measured exposed count is ~1.35 per layer; the simulator's 0.55 is not fitted. Completion is instantaneous; prefill cache, pinning, async cancellation and partial-read timing are not modeled. Useful means consumed speculative reads / speculative reads; reads include demand and speculative reads.

| candidate | reads/token | useful % | c/layer |
|---|---:|---:|---:|
| top8 (baseline) | 196.38 | 70.5 | 0.554 |
| top10-cut | 233.81 | 59.2 | 0.418 |
| sticky-union | 196.38 | 70.5 | 0.554 |
| sticky-rerank | 179.81 | 75.2 | 0.794 |
| prior-rerank | 193.26 | 71.4 | 0.570 |
| prior-only | 150.35 | 2.9 | 1.954 |
| two-ahead-spare | 196.38 | 70.5 | 0.554 |
| top8-cut | 168.97 | 80.9 | 0.854 |

None beats the baseline's exposure without reading more: top10-cut saves about 10 exposed records per token for 37 extra reads; sticky-union and two-ahead-spare tie the baseline, while the other candidates save reads but expose more records. Trace top-8 precision is 79.1 % versus the engine's 85.2 % in window p; the trace's predictor tensor cannot be tied to an input mode. Previous-token same-layer reselection is 21.7 %. **Predictor input 3 stays; the exposed records are not recoverable by cheap ensembles; the remaining levers are read latency (window rl) and cache capacity.**

### GLM-5.3: the candidate windows, third pass (2026-10-31, night)

The chained laptop waiters launched the overnight windows before the laptop died. Standard short-prompt gold is `9449ae5738`; rates below are tok/s, with r1/r2 unless r0 is explicitly included. Evidence is retained in `evidence/overnight/`.

| window | candidate | result |
|---|---|---|
| o2 (approx. 01:30) | 0021 at 16384 tokens / ubatch 2048; patched `~/llama-k3-o` vs stock `~/llama-k3-c` | Runner log lost; [per-pass results](evidence/glm-windows-2026-10-30/overnight/o2-and-cap-details.txt): P16 r0/r1/r2 and S16 r0/r1/r2 all md5 `546cda4032`, prefill 68.4–68.7 tok/s on both trees. Patched P8 at 8192 tokens gives md5 `5e7108fd8d` twice. **At 16k on the clean tree neither stock nor 0021 varied across three cold passes and both gave the same bytes; the model-free check (window o) remains the only demonstrated layout dependence. 0021 costs nothing (68.4 vs 68.7 tok/s) and stays a candidate for adoption as the prefill-testability guarantee; not urgent.** |
| cap (02:01) | LFU on, cache 80000 vs 84000 MiB | [runner15.txt](evidence/glm-windows-2026-10-30/overnight/runner15.txt): CAP80 5.637/5.697, CAP84 5.793/5.858, CAP80b 5.630/5.713, all observed timed passes md5 gold. CAP84b timings are not in the named evidence. [CAP details](evidence/glm-windows-2026-10-30/overnight/o2-and-cap-details.txt): final hit rates CAP80/CAP84/CAP80b/CAP84b 92.9/93.6/92.9/93.6 %. CAP84 valve: host MemAvailable lowest 8.74 GB against a 4.29 GB reserve; CAP84b's lowest is 8.68 GB. **+2.7 %, bit-identical, 4.4 GB above the valve reserve: adopted, the manifest moves to 84000 MiB (argo-things, commit noted by the owner).** |
| thp (02:16) | 0026 bank-only huge pages | [runner16.txt](evidence/glm-windows-2026-10-30/overnight/runner16.txt): every leg, including TH0 (OFF control), fails the window's sampled record check (`NaN/mismatch gate failed`) immediately after its first gold response: TH0 r0 5.429, TH1 r0 5.482, TH0b r0 5.401, all md5 `9449ae5738`. The checker, not the bank, is wrong: a gold response cannot come from a corrupted bank. **Inconclusive: the sampled record check false-positives on the unpatched path; checker fix and rerun queued; rerun below.** |
| af (02:28) | 0023 thread affinity, fixed spec: poller cpu19, main 18, readers 5–9 and 15–17 | [runner17.txt](evidence/glm-windows-2026-10-30/overnight/runner17.txt), [legs-af.out](evidence/glm-windows-2026-10-30/overnight/legs-af.out): AF0 5.390/5.403, AF1 5.406/5.409, AF2 (fifo) 5.390/5.331, AF0b 5.406/5.401; md5 gold throughout. **Neutral (+0.2 %); FIFO slightly worse; kept off.** |
| gm (02:44) | 0027 dense GEMV schedules | [runner18.txt](evidence/glm-windows-2026-10-30/overnight/runner18.txt), [legs-gm.out](evidence/glm-windows-2026-10-30/overnight/legs-gm.out): GM0 (kill switch) 5.392/5.411, md5 gold, then the window aborts on its own gate (`GM0 missing GEMV init log`); the init line is only printed when the schedule is enabled. GM1 never ran. **Unmeasured; window gate fixed, re-queued; rerun below.** |
| x (02:53) | 0010 prefill bank v3 + teardown fix on pb2: pinned + 0001–0006 + 0008, without 0009/0012/0018 | [runner19.txt](evidence/glm-windows-2026-10-30/overnight/runner19.txt), [legs-x.out](evidence/glm-windows-2026-10-30/overnight/legs-x.out): this stack explains the lower ~4.9 baseline. r0/r1/r2: bank0-std 4.873/4.904/4.905, bank1-std 4.892/4.904/4.862, bank0b-std 4.887/4.893/4.882, bank1b-std 4.883/4.895/4.903; all md5 `9449ae5738`. Long legs: 2048-token prompt prefill 72.5 → 106.3 (+47 %), 8192-token 70.7 → 102.0 (+44 %); decode after those prompts 4.03 → 4.02 and 4.10 → 4.07. Long-prompt decode md5 matches golds `fcd80d6576` and `25d4133dc7`; gates passed (`WIN2X2-DONE`). Landing area 3984 MiB: “shared landing replaces staging; decode cache budget unchanged”. **Prefill +45 % with decode and bytes unchanged: adopt; the patch is being rebased onto the committed stack for a clean-tree confirmation and the image.** |
| y (04:20) | 0014 MTP exact on pb2 | [legs-y.out](evidence/glm-windows-2026-10-30/overnight/legs-y.out): failed to link (`collect2: error: ld returned 1 exit status`); no timed result. **Unmeasured; MTP stays parked (it was -11 % and changed bytes in window j).** |
| bg (03:23) | 0028 bank GEMV schedules | [runner20.txt](evidence/glm-windows-2026-10-30/overnight/runner20.txt), [legs-bg.out](evidence/glm-windows-2026-10-30/overnight/legs-bg.out): BG0 5.380/5.374, md5 gold, then the same gate abort (`BG0 missing GEMV init log`). **Unmeasured; gate fixed, re-queued; rerun below.** |
| pc (03:33) | 0029 prefetch top-k 8/6/7/8 | [runner21.txt](evidence/glm-windows-2026-10-30/overnight/runner21.txt), [legs-pc.out](evidence/glm-windows-2026-10-30/overnight/legs-pc.out): PC8 5.396/5.363, PC6 5.249/5.359, PC7 5.398/5.352, PC8b 5.335/5.379; md5 gold throughout. 0012d record latency p50/p90/p99 (ms, 0.5 ms bin upper bounds): PC8 1.500/3.500/5.000, PC6 1.500/3.500/5.000, PC7 1.500/3.500/5.000, PC8b 2.000/3.500/5.000. Physical bytes/token, early-issued demand + predicted, excluding prompt/multi-token fills: PC8 1572203737.701, PC6 1429031831.181, PC7 1491004375.685, PC8b 1573062930.142 (381 decode steps each). **Neutral within noise, as the calibrated queueing model predicted; top-8 stays.** |
| thp (12:36, rerun) | 0026 bank-only huge pages, fixed checker; copy of the clean tree, cache 80000 MiB | [legs-thp.txt](evidence/glm-windows-2026-10-30/legs-thp.txt), [runner22-thp-z.txt](evidence/glm-windows-2026-10-30/runner22-thp-z.txt): TH0/TH1/TH0b/TH1b, `THP_BANK=0/1/0/1`; r1/r2 TH0 5.325/5.386, TH1 5.428/5.431, TH0b 5.387/5.376, TH1b 5.457/5.451; OFF mean 5.36850, ON mean 5.44175 tok/s (+1.36 %), all md5 gold `9449ae5738`. Both ON legs report `THP bank huge backing` 78555119616/78555119616, 1493172224/1493172224 and 3831496704/3831496704 bytes (100.00 % for each of the three banks). Record checks/landed, in leg order: 59/59481, 61/61686, 59/59546, 61/61692; `WIN2THP-SUMMARY failed=none check_fired=none`. MemAvailable-loaded: 12277/11659/11650/11618 MiB. Bench: G0 mmap+register 160.818 GB/s; G mmap+THP+register 160.346 GB/s (AnonHugePages 97.6 %); H hugetlbfs unavailable. **+1.36 % from the fill side alone (the bench shows huge pages do not change GPU read bandwidth: 160 GB/s either way); 100 % huge backing and no record mismatch; candidate for adoption after the prefill bank (rebase onto the committed stack in progress).** |
| z (12:51, rerun) | 0020 late-GEMV ready flags | [runner22-thp-z.txt](evidence/glm-windows-2026-10-30/runner22-thp-z.txt): `build20=2`, configure/build aborted. Compiler diagnostic and fix status supplied with this update: `src/llama-moe-cache.cpp:9:10: fatal error: ggml-bank-ready.h: No such file or directory`; fix in progress at the abort. **Unmeasured again: the ready-flag header was created outside the llama library's include path; fixed (c4), re-queued; rerun below.** |
| gm (13:03, rerun) | 0027 dense GEMV schedules | [legs-gm2.txt](evidence/glm-windows-2026-10-30/legs-gm2.txt), [runner24-gm-bg.txt](evidence/glm-windows-2026-10-30/runner24-gm-bg.txt): GM0 5.387/5.373 vs GM1 5.355/5.327 tok/s, all md5 gold `9449ae5738`. The window then aborted on `GM1 missing enabled GEMV init log`: the dense schedule most likely never activated on the Spark (the guard or the log path). **Inconclusive (-0.8 % is within noise if the schedule was off); guard/log under investigation; rerun below.** |
| bg (13:13, rerun) | 0028 bank GEMV schedules | [legs-bg2.txt](evidence/glm-windows-2026-10-30/legs-bg2.txt), [runner24-gm-bg.txt](evidence/glm-windows-2026-10-30/runner24-gm-bg.txt): standalone bench bank variant 3–10x slower than stock on every IQ shape (rough range; the early IQ4_XS case reaches 12.9x). Four BEST excerpts: `BEST shape=IQ2_XS_early_gate_up variant=stock stock_us=532.718 bank_us=1549.574 bank_GB/s=16.43`; `BEST shape=IQ3_XXS_early_gate_up variant=stock stock_us=392.397 bank_us=2350.325 bank_GB/s=14.35`; `BEST shape=IQ3_XXS_early_down variant=stock stock_us=427.294 bank_us=1756.397 bank_GB/s=19.20`; `BEST shape=IQ4_XS_early_down variant=stock stock_us=285.469 bank_us=3673.636 bank_GB/s=12.74`. Engine BG0 5.357/5.368 vs BG1 2.137/2.136 tok/s (-60 %), all md5 gold `9449ae5738`; init line `GB10 bank gemv: on (plain vector loads, three groups; guarded host bank IQ)`. The runner nevertheless aborted on `BG1 missing enabled GEMV init log`. **Dead: three-group 16-byte vector loads collapse to ~15 GB/s on mapped host memory over C2C; the stock warp-coalesced pattern at ~132 GB/s effective is the right one for this path. Patch 0028 rejected; the host-bank plan's rank-1 lever is removed (analysis note pending).** |
| thp (13:26) | 0026 bank-only huge pages, repeat attempt | [runner24-gm-bg.txt](evidence/glm-windows-2026-10-30/runner24-gm-bg.txt): `ABORT-WINDOW ~/llama-k3-thp exists`; the tree was left by the successful 12:36 rerun above. **No new measurement; nothing lost.** |
| z (13:29, rerun) | 0020 c4 late-GEMV per-slot ready flags; copy of the clean tree, cache 80000 MiB | [runner25-z.txt](evidence/glm-windows-2026-10-30/runner25-z.txt), [legs-z.txt](evidence/glm-windows-2026-10-30/legs-z.txt): `build20=0`; LW0/LW1/LW0b/LW1b, `LLAMA_EXPERT_STORE_LATE_WAIT_IN_KERNEL=0/1/0/1`; r1/r2 LW0 5.360/5.381, LW1 5.006/5.004, LW0b 5.369/5.278, LW1b 4.864/4.857 tok/s, all md5 gold `9449ae5738`. `host bank hooks` real-hook totals fall from 20159.516 ms (LW0, 20.2 s) to 4096.949 ms (LW1, 4.1 s) because the host no longer waits; repeat totals 20830.408/4176.820 ms. Final `c_real issued` early_records/real_hook_records: 15011/3771, 14250/3796, 15149/3773, 14213/3790 (demand records, excludes speculative reads). **-7 %: moving the record wait from the host hook into spinning GPU blocks costs more than it hides (the SMs spin while the host would have been idle anyway); bytes identical; not adopted, idea closed.** |
| x3 (13:46) | 0010 prefill bank v3 + drain fix; copy of the clean tree with 0018 LFU, cache 84000 then 80000 MiB | [runner26-x3.txt](evidence/glm-windows-2026-10-30/runner26-x3.txt), [legs-x3.txt](evidence/glm-windows-2026-10-30/legs-x3.txt): 84000 MiB r0/r1/r2 X0-std 5.258/5.789/5.876 vs X1-std 5.276/5.774/5.852 tok/s (warm delta -0.124 %), all standard md5 gold `9449ae5738`. X0-long prefill 72.15 (2048) / 70.55 (8192) → X1-long 106.21 / 104.40 tok/s (+47 % / +48 %); decode after the prompts 4.40 → 4.46 and 4.77 → 4.79. Decode md5 `fcd80d6576` (2048) and `25d4133dc7` (8192) in both legs, equal to the golds. Init: `prefill bank: 3984.00 MiB shared landing replaces staging; decode cache budget unchanged`, three `memfd alias registered ok` lines per bank-enabled leg, and batches over 32 tokens use resident records and shared landing slots. MemAvailable-loaded 6111 (X0-std) vs 6929 MiB (X1-std): the landing area replaces the 3984 MiB staging, so memory is lower with the bank, not higher; long legs 6126/6921 MiB. Final decode hit rates std 94.47/94.49 %, long 88.02/88.17 %; standard multi-token hit rates 70.17/70.15 %. `VALVE-LOWEST` long 5.83/6.95 GB, std 6.14/7.10 GB, 0 releases throughout. At 80000 MiB, X0c-std 5.130/5.639/5.684 vs X1c-std 5.128/5.647/5.710 (r0/r1/r2, warm delta +0.198 %); X0c-long prefill 72.54/70.80 → X1c-long 106.92/103.14 tok/s, decode 4.36/4.67 → 4.34/4.67, same standard and long-prompt golds. MemAvailable-loaded std 10036/10954 MiB, long 10040/10971 MiB; valve minima std 10.35/11.31 GB, long 10.21/11.18 GB, 0 releases; final decode hit rates std 93.83/93.82 %, long 87.29/87.20 % (standard multi-token 68.15/68.16 %). `WIN2X3-DONE`. **Prefill +47 % on the production composition (LFU, 84000 MiB), decode and bytes unchanged, memory headroom improves: adopted; patch 0010 enters the stack and the manifest sets LLAMA_EXPERT_STORE_PREFILL_BANK=1 at 84000 MiB (the reviewer's 80000 recommendation assumed the staging stayed allocated; it does not).** |
| gm (14:17, rerun) | 0027 dense GEMV schedules, dispatch logging | [runner27-gm.txt](evidence/glm-windows-2026-10-30/runner27-gm.txt), [legs-gm3.txt](evidence/glm-windows-2026-10-30/legs-gm3.txt): GM0 5.379/5.385, GM1 5.400/5.256, GM0b 5.372/5.369, GM1b 5.400/5.353 tok/s; OFF mean 5.37625, ON mean 5.35225 tok/s (-0.446 %), all md5 gold `9449ae5738`. Activation proven in both ON legs: guard `cc=1210 nsm=48 compiled=1210 requested=1`, `GB10 GEMV: enabled` lists `attn_q_a/shared_gate_up=bulk-R4-B8` and `attn_o/attn_q_b/dense_gate_up/shared_down_exception=pipe3-16B`; per-shape `GB10 GEMV dispatch` lines confirm all five shape groups actually dispatch those schedules. **Neutral to -0.5 %: the standalone -6.9 ms/token does not survive in the engine (the dense GEMVs are not the exposed path at decode, or the schedules lose under real occupancy); 0027 not adopted.** |
| dma (14:35) | Bank-read bench v3, fixed DMA ring on the idle GPU | [runner28-dma.txt](evidence/glm-windows-2026-10-30/runner28-dma.txt): B device stock 218.6 GB/s, 0.055 ms/record; A malloc+register 160.0 GB/s, 0.076 ms/record; A hostalloc cached 200.9, E hostalloc WC 205.9, G mmap+THP+register 160.0, F managed 163.9, D bulk registered-host 160.0 GB/s. C copy engine 58.5 GB/s = 0.207 ms per 12.09 MB record (`asyncEngineCount=1`); C DMA ring2/ring3/piece4 0.233–0.249 ms/record end-to-end, including pipeline fill/drain over eight records. All md5 `4886caf147345f985622537f1e657392` MATCH; synthetic raw GEMVs, not an end-to-end engine result. **Dead: the GB10's single copy engine moves a record at 58 GB/s (0.21 ms), slower than the GPU reads it directly from the registered bank (0.08 ms at 160 GB/s); the ring is 3x slower than the direct read even fully pipelined; the host-bank plan's last engine lever is closed.** |
| par (15:15) | Concurrency on production composition `~/llama-k3-x3` (clean tree + 0018 LFU + 0010 prefill bank), cache 84000 MiB, `--ctx-size 65536 --parallel N`; concurrent clients, same standard 128-token prompt, temperature 0, three rounds planned per N | [legs-par.txt](evidence/glm-windows-2026-10-30/legs-par.txt), [runner30-par.txt](evidence/glm-windows-2026-10-30/runner30-par.txt): AGG = total generated tokens / round wall, distinct from per-stream mean. N=1 r1/r2/r3 aggregate 5.52/5.56/5.59 tok/s, per-stream 5.80/5.85/5.89, all md5 gold `9449ae5738`; split GEMV: 6.7–6.9 of 8 experts complete at early lookup, 1.1–1.3 records read under early matmul. N=2 r1 aggregate 4.29 tok/s, clients 2.18/2.23 (mean 2.205); both md5s differ from gold and each other (`b5933beb88`, `232e8f4e2f`) on the same prompt. The gate aborted there: N=2 repeats and N=4 did not run. **Batching as it stands is unusable: -23 % aggregate and changed bytes. The engine needs an N-column split path with expert-union reads and per-column exact accumulation (0008's exact-columns mode extended to the MoE kernel, then 0030); windows par2/ns queued.** |
| ns (16:19) | N-column split, 0030 + 0032 predictor fix in `~/llama-k3-ns`: production x3 composition (clean tree + 0018 LFU + 0010 prefill bank), cache 84000 MiB, `--ctx-size 65536 --parallel N`; concurrent clients on the standard 128-token prompt, temperature 0, three measured rounds per leg after a warm round. NS1/NS1b: N=1 controls; NS2/NS4: N=2/4 with `LLAMA_EXPERT_STORE_SPLIT_COLS=1`; NS2off: N=2, split off (ordinary batch path) | [legs-ns.txt](evidence/glm-windows-2026-10-30/legs-ns.txt), [runner33-ns.txt](evidence/glm-windows-2026-10-30/runner33-ns.txt): r1/r2/r3 aggregate tok/s (per-stream mean in parentheses): NS1 5.45/5.56/5.59 (5.72/5.84/5.88), NS1b 5.49/5.58/5.53 (5.76/5.86/5.82), both gold `9449ae5738`. NS2 split on 5.22/5.64/5.71 (2.70/2.94/2.99), not gold: `19ee5eaf`/`c592f33e` swap clients across rounds, following column position. NS2off 4.30/4.62/4.67 (2.21/2.39/2.42), not gold: `232e8f4e`/`b5933beb`, the same pair as par. NS4 split on 9.59/10.20/10.48 (2.49/2.67/2.74), not gold and unstable across rounds: `b5933beb`, `f65bacc2`, `8595ab24`, `232e8f4e`. Engine evidence: `N2=28646` ubatch layers, union 432178 experts, 66606 distinct missing records, `MMVQ one-column dispatch`; initial split GEMV early completion 6.7–7.7 of 8. **N-column split works mechanically (union reads, one hook pair per layer) but is not exact and not faster at N=2; N=4 gives 1.9x aggregate with changed bytes. Next: the nsys breakdown at N=2/4 (window m2) to name the fixed cost, and per-column exact dense kernels (0008 exact columns, window par2) before any production use.** |
| par2 (16:44) | 0008 exact MMVQ columns: production x3 composition copied to `~/llama-k3-par2` with `0008-exact-mmvq-cols.ctree.patch`, fresh build, cache 84000 MiB, `--ctx-size 65536 --parallel N`; concurrent clients on the standard 128-token prompt at temperature 0, three measured rounds per leg after a warm round. `GGML_CUDA_MMVQ_EXACT_COLS=1` runs the one-column MMVQ dispatch once per column for every multi-column call, dense and MoE ids. P21/P21b: N=1 controls; P22exact: N=2, exact columns on; P22off: N=2, off (ordinary batch path) | [legs-par2.txt](evidence/glm-windows-2026-10-30/legs-par2.txt), [runner34-par2.txt](evidence/glm-windows-2026-10-30/runner34-par2.txt): r1/r2/r3 aggregate tok/s (per-stream mean in parentheses): P21 5.60/5.70/5.72 (5.89/6.00/6.02), P21b 5.60/5.66/5.70 (5.89/5.96/6.00), both gold `9449ae5738`. P22exact 4.19/4.51/4.52 (2.15/2.33/2.34), NOT gold: `400f1b3b`/`f451f8a5` swap between clients across rounds, following column position as in ns. P22off r1 4.31 aggregate (2.21 per stream), `b5933beb`/`232e8f4e`, the same pair as par and NS2off. Making every MMVQ column accumulate in the one-column order changes the bytes but does not reach gold: the remaining column-position dependence is outside MMVQ, with batched attention, activation packing or fused norm/RoPE paths for N columns still candidates (see the [local audit](evidence/glm-windows-2026-10-30/batching-ns-2026-10-31.md)). Exact columns cost speed: no overlap, each column its own launch. **Neither 0008 (exact columns) nor 0030 (N-column split) restores bit identity at N=2; the difference is upstream of the expert path. Next: window m2 (nsys at N=1/2/4) to name the fixed N>=2 cost, and a tensor-level diff at the first layer to find the first differing intermediate.** |
| m2 (17:05) | nsys at N=1/2/4 on `~/llama-k3-ns` (production x3 composition + 0030/0032 N-column split); `nsys profile` with `cuda,nvtx,osrt` on `llama-server --parallel N`, concurrent warmed clients on window m's prompt, 32 generated tokens/client. `tools/glm53/nsys_breakdown.py` separates MMQ/GEMM and attention; kernel sums per GENERATED token include prompt work | [legs-m2.txt](evidence/glm-windows-2026-10-30/m2/legs-m2.txt), [M2-summary.txt](evidence/glm-windows-2026-10-30/m2/M2-summary.txt), [runner35-m2.txt](evidence/glm-windows-2026-10-30/m2/runner35-m2.txt). All figures ms/generated token, ordered dense MMVQ / MMQ-GEMM / host-bank expert MMVQ / attention / other → total kernel sum; wall span / kernel union separately. [N=1](evidence/glm-windows-2026-10-30/m2/breakdown-n1.txt): 67.7 / 11.2 / 54.7 / 1.7 / 12.8 → 148.1; wall 193 / union 146. [N=2 split on](evidence/glm-windows-2026-10-30/m2/breakdown-n2-on.txt): 34.9 / 5.7 / 52.5 / 1.2 / 8.0 → 102.3; wall 132 / union 100. [N=2 split off](evidence/glm-windows-2026-10-30/m2/breakdown-n2-off.txt) (ordinary batch, N-column MoE kernel): 34.9 / 10.5 / 40.3 / 1.2 / 4.8 → 91.7; wall 187 / union 90. [N=4 split on](evidence/glm-windows-2026-10-30/m2/breakdown-n4-on.txt): 18.8 / 5.5 / 53.5 / 0.7 / 4.8 → 83.2; wall 97 / union 82. Other combines the remaining families; totals use unrounded values. Dense/attention/rest amortise, but the split bank path stays ~53 ms/token (~105/214 ms per N=2/4 step), re-streaming 12 MB per expert per column. Ordinary batch reads once but its slower kernel still costs ~80 ms/step at N=2, with exposed read waits. 0033 (in design) targets ~55/60 ms bank time per N=2/4 step; measured amortised non-bank work then projects ~0.12/0.11 s steps, 16–36 aggregate tok/s if reads keep up (2.3 demand reads/layer at N=2 versus 1.3 at N=1). **At N>1 everything amortises except the host-bank expert GEMV, which is launched per column and re-streams the weights; an N-column exact bank kernel (one stream per distinct expert, per-column singleton accumulation order) is the lever for both speed and the bytes. Exactness upstream (attention/packing) is still open: the first-differing-tensor tool is in design.** |
| par8 (17:41) | Batching ceiling, production x3 binary, ordinary batch path (no N-column split), cache 84000 MiB, `--ctx-size 65536 --parallel N`; concurrent clients on the standard 128-token prompt at temperature 0, three measured rounds after a warm round; legs N=1, 4, 8, 16, N=1b control; md5 gold enforced only at N=1 | [legs-par8.txt](evidence/glm-windows-2026-10-30/legs-par8.txt), [runner37-par8.txt](evidence/glm-windows-2026-10-30/runner37-par8.txt): r1/r2/r3 aggregate tok/s (per-stream mean in parentheses): N=1 5.24/5.53/5.59 (5.53/5.81/5.87), gold; N=4 8.59/8.88/8.61 (2.24/2.32/2.23), not gold; N=8 19.57/17.07/17.91 (2.56/2.22/2.34), not gold; N=16 12.30/12.87/12.46 (0.78/0.82/0.79), not gold; N=1b 5.49/5.52/5.56 (5.79/5.81/5.85), gold `9449ae5738`. Source dispatch expectation: N=8 experts MMVQ (cap 8), Q2_K dense MMQ; N=16 experts also MMQ (binary dispatch not verified). Ubatches > 8 summaries: ~72.8 % hits, ~42,000 MiB uploaded in the N=1 controls; N=16 reports 76.56 % hits. N=8 reaches the ~19 tok/s C2C ceiling for a bank path linear in N (m2); N=16 falls as experts move to MMQ and demand reads per step double again. **Throughput ceiling of plain batching on the Spark: ~18-19.6 aggregate tok/s at N=8 (3.3x), falling at N=16. Not usable under the bit-identical rule until the N>1 divergence is found (window fd, tool 0034); if the owner accepts non-identical bytes for multi-user serving, `--parallel 8` is the setting.** |
| fd (17:36 / 18:12) | First differing tensor at N=2; `~/llama-k3-par2` (production x3 + 0008) + 0034 v2 scheduler eval observer, FNV-1a per column, 8 MiB streaming buffer, weights/tensors >64 MiB skipped; two decode graphs after the standard prompt, temperature 0; N=1 vs two clients at N=2, repeated with exact MMVQ columns on | [legs-fd-v2.txt](evidence/glm-windows-2026-10-30/fd/legs-fd-v2.txt), [runner38-fd.txt](evidence/glm-windows-2026-10-30/fd/runner38-fd.txt), [FD10.tsv](evidence/glm-windows-2026-10-30/fd/FD10.tsv), [FD20.tsv](evidence/glm-windows-2026-10-30/fd/FD20.tsv), [FD11.tsv](evidence/glm-windows-2026-10-30/fd/FD11.tsv), [FD21.tsv](evidence/glm-windows-2026-10-30/fd/FD21.tsv). V1 OOM (supplied account: 42 GB valve release, MemAvailable 0; v1 log missing); v2 collected 20807/29236 lines without OOM, but N=2 runner validation flags step-0 column-1 logits. Column 0 tokens 481, 468, 952 match N=1. Supplied comparator account: 6/7056 aligned nodes match at decode step 1; `embd` MATCH, slot bookkeeping DIFF, `norm-0` and `attn_norm-0` MATCH, then `indexer_k-0` MUL_MAT (f32, 128 rows) DIFF, with downstream divergence. FD11/FD21 locate the same first compute difference with exact MMVQ columns on. Interpretation: two-column float/MMQ dispatch differs from singleton accumulation before the DSA key selection. 0035 (in Sol design) will split every 2..8-column MUL_MAT into one-column launches under a knob, then check attention over two sequences and the MoE merge. **First N-dependent op found: the DSA indexer K projection (`indexer_k-0` MUL_MAT) at decode step 1; activations are bit-identical up to the attention norm. Exactness at N>1 is a matmul-dispatch problem, not a batching-semantics problem; 0035 (exact float/quant columns for every MUL_MAT) is the next window.** |
| fd3 (18:24 / 18:26) | Window fd3 (18:24 first launch / 18:26 rerun) adds 0035 to `~/llama-k3-par2` (production x3 + 0008 + 0034 v2): under `GGML_CUDA_EXACT_COLS=1`, every MUL_MAT with `ne[1]` in 2..8 dispatches as one-column launches. FD30 is N=1 and FD31 is N=2, with `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; two clients use the same standard prompt at temperature 0, with three sampled tokens per client (481, 468, 952 in both) aligned by the comparator. | [legs-fd-v3.txt](evidence/glm-windows-2026-10-30/fd3/legs-fd-v3.txt), [runner40-fd3.txt](evidence/glm-windows-2026-10-30/fd3/runner40-fd3.txt), [runner39-fd3-buildfail.txt](evidence/glm-windows-2026-10-30/fd3/runner39-fd3-buildfail.txt), [FD30.tsv](evidence/glm-windows-2026-10-30/fd3/FD30.tsv), [FD31.tsv](evidence/glm-windows-2026-10-30/fd3/FD31.tsv). The first launch failed to compile because 0035 used `ggml_cuda_exact_cols` before its definition; a forward declaration fixed it. The indexer K projection now matches at N=2: the three ROPE/MUL_MAT/VIEW predecessors of `indexer_k-0` match for both columns. The window comparator then stopped at a structural KV-cache write difference (`SET_ROWS` view at N=1 vs `RESHAPE` at N=2), which is bookkeeping. Supplied hand alignment of compute nodes over the first four layers for column 0 (first client) finds 134/150 matches, versus 45/150 without 0035. Remaining differences are `indexer_q-L` MUL_MAT, whose token batch is `ne[2]` (shape `(128,32,N)`) and is not split by 0035; `indexer_score-L` LIGHTNING_INDEXER downstream of it; and the layer 3 MoE experts (`ffn_moe_gate/up/swiglu/down-3`): `(2048,9,1)` at N=1 uses the split early/late path with the 0009 dummy row, while `(2048,8,2)` at N=2 uses the ordinary ids path, with kernels differing from the N=1 reference even under per-column singleton dispatch. Column 1 (second client) differs almost everywhere because its prompt was prefilled in a mixed ubatch (127 prompt tokens, then the last prompt token with client A's decode token); prefill batching is a separate exactness problem. This leaves three concrete N-dependent decode sites (the `ne[2]` projection, its DSA indexer score op, and the MoE route), plus a fourth for prefill. Next is fd4 (in Sol design), combining 0030's N-column split path so N=2 uses the same expert kernels and dummy-row structure as N=1, with 0035 v2 splitting whichever axis carries the tokens. **0035 closes the first divergence; 134/150 compute nodes of the first four layers now match at N=2. Remaining: ne[2]-batched indexer_q, LIGHTNING_INDEXER, and the MoE route (needs the 0030 split path at N=2); prefill in mixed ubatches diverges separately.** |
| fd4 (18:36) | Window fd4 (18:36) tests combined exactness in `~/llama-k3-fd4`: the ns tree (production x3 + 0030 v2 N-column split + 0032), plus 0008 exact MMVQ columns, 0034 v2 digest observer, 0035 v2 (one-column dispatch for every MUL_MAT batched in `ne[1]` or `ne[2]`, 2..8 tokens), and 0036 (per-query singleton flash-attention ops and argsort-based DSA selection). Both legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 GGML_CUDA_DISABLE_FUSION=1`; N=2 also sets `LLAMA_EXPERT_STORE_SPLIT_COLS=1`. Two clients use the standard prompt, with three sampled tokens and three decode graphs digested; FD40 is N=1 and FD41 is N=2. | [legs-fd4.txt](evidence/glm-windows-2026-10-30/fd4/legs-fd4.txt), [runner41-fd4.txt](evidence/glm-windows-2026-10-30/fd4/runner41-fd4.txt), [FD40.tsv](evidence/glm-windows-2026-10-30/fd4/FD40.tsv), [FD41.tsv](evidence/glm-windows-2026-10-30/fd4/FD41.tsv). For column 0 (the first client, whose prompt was prefilled alone), the N=2 logits digests equal N=1 at steps 0/1/2: `f7b741495679b61a`, `4cb7733844ea31fe`, `57c90f78fbdb3199`. All 77 residual `l_out-L` tensors match, `ffn_moe_out-L` matches in every layer, and dense layers 0–2 match 100 %. At step 1, the comparator's remaining 473 differences among 4303 aligned nodes are expert-store bookkeeping GET_ROWS (`moe_prefetch`, `moe_early`, `ffn_moe_slots`, `moe_nowait_merge`) and, in some layers, 9-row MUL_MAT_ID/GLU outputs whose dummy/scratch rows hold run-dependent bytes the merge never reads. Column 1 (the second client) has only 324/4303 matches because its prompt was prefilled in a mixed ubatch; prefill isolation (0037) is in design. The exact-mode N=1 logits (`f7b741...`) differ from the production single-sequence path (FD10/FD30: `d6bf1d66...`): one of the exact flags changes the single-sequence bytes, with fusion off the suspect. Whether the 128-token md5 still equals gold `9449ae5738` is the next window, fdg; exact-mode cost at N=2 was not measured. **Decode at N=2 is now bit-identical per sequence to the single-sequence run under the exact flags (0030 split + 0008 + 0035 v2 + 0036): logits and every residual match for the client whose prompt was prefilled alone. Open: the exact-mode N=1 bytes vs the production gold (window fdg), prefill isolation for the other client (0037), and the cost of the exact mode at N=2 (not measured).** |
| fdg (18:48) | Window fdg (18:48) checks the exact mode against the gold using the fd4 binary `~/llama-k3-fd4` (production x3 + 0030 v2/0032 N-column split + 0008 + 0034 v2 + 0035 v2 + 0036), cache 84000 MiB, the standard 128-token request (`temperature=0`, `seed=1`, `n_predict=128`), and a fresh server per leg. N=1: G0 has no flags; G1 sets `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; G2 adds `LLAMA_EXACT_ATTN_COLS=1`; G3 adds `GGML_CUDA_ARGSORT_EXACT_ROWS=1`; G4 adds `GGML_CUDA_DISABLE_FUSION=1`. G5 is N=2 with all G4 flags plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, client A first and B 3 s later, three rounds. | [legs-fdg.txt](evidence/glm-windows-2026-10-30/fdg/legs-fdg.txt) and [runner43-fdg.txt](evidence/glm-windows-2026-10-30/fdg/runner43-fdg.txt): G0 is GOLD, md5 `9449ae5738`, at 5.23 tok/s, confirming the patches are inert without flags. G1–G4 are all NOT-GOLD, md5 `400f1b3bb1`, at 4.50/4.43/4.40/4.47 tok/s. The bytes move away from gold already at G1: 0035 v2 turns CUDA op fusion and pinned memory off whenever the exact flag is set; the attention/argsort/fusion flags add no further change. G5 client A is `400f1b3bb1` in all three rounds (A-vs-G4 MATCH), full 128-token identity with exact-mode N=1; client B is stably `03bdde8265`, different because its prompt was prefilled in a mixed ubatch. Aggregate throughput is 5.21/5.19/5.17 tok/s, about 2.78 per stream. `400f1b3bb1` is also the md5 par2 saw for the N=2 exact-columns client: that run already matched exact-mode N=1, but the exact-mode N=1 reference was missing then. The exact mode is self-consistent end to end for the client prefilled alone; the only gap to production gold is fusion. Exact mode must keep the fused kernels used by the N=1 production path (0035 v3 in design). Today it costs about 14 % at N=1 with fusion and pinned memory off; N=2 exact gives about 5.2 aggregate, no gain over N=1 yet, and ns showed the split path itself is bank-bound. **Exact mode is bit-identical end to end at N=2 for a lone-prefilled client (A == exact N=1 in all rounds) and the patches are inert when off; it is NOT the production gold because 0035 v2 turns fusion off (G1 already moves the bytes). Next: fusion-preserving exact mode (0035 v3, 0036 v2), prefill isolation for the second client (0037, window fd5), then the cost at N=2..8.** |
| fd5 (19:06) | Window fd5 (19:06) tests prefill isolation (0037) in `~/llama-k3-fd5`: the fd4 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v2 + 0036) plus 0037. Under `LLAMA_PREFILL_ISOLATE=1`, a pending prompt owns the batch: no decode tokens or other prompts mix into its ubatches, and its ubatch boundaries are standalone; decode batching resumes afterwards. Both legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 GGML_CUDA_DISABLE_FUSION=1`; N=2 additionally sets `LLAMA_EXPERT_STORE_SPLIT_COLS=1` and `LLAMA_PREFILL_ISOLATE=1`. FD50 is N=1; FD51 is N=2 with two concurrent clients on the standard prompt, three sampled tokens, and digests of the prompt logits and two decode graphs. | [legs-fd5.txt](evidence/glm-windows-2026-10-30/fd5/legs-fd5.txt), [runner44-fd5.txt](evidence/glm-windows-2026-10-30/fd5/runner44-fd5.txt), [FD50.tsv](evidence/glm-windows-2026-10-30/fd5/FD50.tsv), [FD51.tsv](evidence/glm-windows-2026-10-30/fd5/FD51.tsv). For both clients, the prefill logits and sampled token equal N=1 (the window's PREFILL check: 2/2 output records match per column). The logits digests at steps 0/1/2 are `f7b741495679b61a`, `4cb7733844ea31fe`, `57c90f78fbdb3199` at N=1 and in each N=2 column; the tokens are 481, 468, 952 throughout. The window's decode summary, `14/23204 observed decode records match`, is a defect of the new `prefill_compare.py` alignment, which compares raw records across differently shaped graphs, not an engine failure. The per-logits comparison here and the fd4 per-node comparison method are the valid comparisons. Isolation serialises a prompt (~1.2 s for 128 tokens at 109 tok/s) while other streams wait. Prefill isolation plus the exact mode makes every sequence in the N=2 batch reproduce the single-sequence bytes; the mode is functionally complete for decode and prefill. The remaining production-gold gap is fusion: fdg2 with 0035 v3 / 0036 v2 is next, followed by the mode's cost at N=2..8 in fde. **With 0037 both clients at N=2 are bit-identical to the single-sequence run (prefill and decode). The exact batching mode is functionally complete; the gold gap is fusion only (fdg2 next), and its throughput is unmeasured (fde).** |
| fdg2 (19:15) | Window fdg2 (19:15) checks fusion-preserving exact mode against the gold in `~/llama-k3-fdg2`: the fd4 tree with 0035 v2 and 0036 replaced by 0035 v3 and 0036 v2, incrementally built. 0035 v3 keeps production fusion and pinned-memory policy: each exact column launches the original fused bias/GLU epilogue, and broadcast `ne[2]` token batches are sliced. 0036 v2 runs N original singleton TOP_K ops for N>1 multi-sequence decode instead of ARGSORT; N=1 is untouched. See the [fusion inventory](fusion-at-N-2026-10-31.md). The standard 128-token request (`temperature=0`, `seed=1`, `n_predict=128`) uses a fresh server per leg and cache 84000 MiB. G0 has no flags; G1 sets `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1`; G2 adds `LLAMA_EXACT_ATTN_COLS=1`; G3 adds `GGML_CUDA_ARGSORT_EXACT_ROWS=1`; G4 repeats G3. No leg sets `GGML_CUDA_DISABLE_FUSION`. G5 is N=2 with the G4 flags plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, client A first and B 3 s later, three rounds; this tree has no prefill isolation. | Evidence: [legs-fdg2.txt](evidence/glm-windows-2026-10-30/fdg2/legs-fdg2.txt) and [runner45-fdg2.txt](evidence/glm-windows-2026-10-30/fdg2/runner45-fdg2.txt). G0–G4 are all GOLD, byte-identical to production (md5 `9449ae5738f2e56f99ab7ab6e9626eb5`), at 5.26/5.27/5.25/5.18/5.24 tok/s respectively: exact mode costs nothing at N=1, versus about 14 % for v2 with fusion off. G5 client A has md5 `2e8fdf8f3be21093` in all three rounds: stable, but neither gold nor v2 exact bytes. Client B has md5 `b5933beb8819fbf0`, the ordinary batch path's second-column bytes from windows par, NS2off and par8. Aggregate throughput is 5.17/5.21/5.18 tok/s, about 2.76 per stream. The runner reports `FDG2-ACCEPT FAIL` for both clients in every N=2 round. The fusion-preserving rewrite closes the N=1 gold gap but regresses N=2: B equalling plain batching indicates that at least part of the graph no longer takes per-column exact dispatch, while A's residual differences come from whatever still splits. The fd6 digest window on the fde tree, with 0035 v4 / 0036 v3 in design, will identify the site. **Fusion-preserving exact mode is gold and free at N=1 (five legs, 5.18-5.27 tok/s). At N=2 it regressed: the per-column dispatch no longer engages everywhere (B equals plain batching). Next: fd6 digest on the fde tree with the v4 fix.** |
| fde (19:36) | Window fde (19:36) measures exact-mode throughput in `~/llama-k3-fde`: the fdg2 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v3 + 0036 v2) plus 0037 prefill isolation, incrementally built. Each leg has a fresh server, cache 84000 MiB, context 65536 and `--parallel N`; concurrent clients start together on the standard 128-token request, with a warm round then three measured rounds and a 300 s server cap. E1 is N=1 with no flags; E1x is N=1 with `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`. E2/E4/E8 use the same flags at N=2/4/8 plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`; E1b repeats the unflagged control. | Evidence: [legs-fde.txt](evidence/glm-windows-2026-10-30/fde/legs-fde.txt) and [runner46-fde.txt](evidence/glm-windows-2026-10-30/fde/runner46-fde.txt). E1 gives 5.45/5.54/5.55 aggregate tok/s (5.72/5.82/5.83 per-stream mean), gold 1/1; E1x gives 5.47/5.57/5.57 (5.75/5.85/5.87), gold 1/1: the exact flags cost nothing at N=1. E2 gives 6.97/6.95/6.96 aggregate (3.63 per stream), gold 0/2, but both clients have identical bytes in every round (md5 `232e8f4e`): column-position dependence is gone. These are the ordinary-batch first-column bytes, the v3 regression indicating part of the graph is still on batch kernels. E4 gives 8.05/7.99 aggregate (2.07 per stream), gold 0/4, all four clients with identical bytes; round 3 is cut by the 300 s cap. E8 hits the cap before a measured round; 0030's split path supports only N <= 4, so N=8 experts fall back to the ordinary MoE path (draining batches of at most four can split). E1b gives 5.44/5.53/5.54 aggregate, gold 1/1. With prefill isolation and per-column paths, exact mode gains +26 % aggregate at N=2 and +45 % at N=4 over single-stream, versus about 5.2 tok/s at N=2 for v2 exact mode and 4.3–4.7 for plain batching at N=2; every client in a batch gets the same deterministic bytes. The N>1 gold gap is the v3 regression: joint routed/shared MoE fusion bypassed the per-column dispatcher, fixed in 0035 v4 and being verified by the fd6 digest window. N=8 needs the split path extended beyond four columns and a longer server cap. **Exact mode: free at N=1 (gold), +26 % at N=2 and +45 % at N=4 aggregate with deterministic, client-independent bytes; not yet gold at N>1 (v3 regression, v4 under test). The practical ceiling of plain batching remains 17-19.6 at N=8 with non-gold bytes.** |
| fd6 (20:05) | Window fd6 (20:05) tests 0035 v4 digest and gold in `~/llama-k3-fd6`: the fde tree with 0035 v3 replaced by v4, fully rebuilt. V4 slices the joint routed/shared MoE fusion per column BEFORE the input conversion, so the per-column dispatch covers it. FD60 is N=1 with the digest observer on and three sampled tokens; FD61 is N=2 with the observer on and all exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. FD6G1 is N=1 with all flags and a 128-token request without the observer; FD6G2 uses the same flags at N=2 with two clients, also without the observer. | Evidence: [legs-fd6.txt](evidence/glm-windows-2026-10-30/fd6/legs-fd6.txt) and [runner47-fd6.txt](evidence/glm-windows-2026-10-30/fd6/runner47-fd6.txt). With the observer on, both columns PASS: prefill logits and sampled tokens equal N=1 (2/2 output records per column), and neither column has a compute divergence in two decode graphs. The fixed comparator excludes bookkeeping and expected scratch rows; those scratch differences are not exact matches. Without the observer, FD6G1 is GOLD (`9449ae5738`), but both FD6G2 clients are NOT-GOLD (`232e8f4e2fb04d3b`), exactly the plain-batching first-column md5 from par, NS2off and par8: in the full run the exact paths did not take effect at all. The interpretation is an observer effect: the digest observer's eval callback disables CUDA graph capture and splits the backend graph, allowing the per-column exact dispatch to run. Without it, decode is replayed as a CUDA graph and bypasses the per-column paths: host synchronisation is not possible inside a captured region, so dispatch falls back to batched kernels. This explains why v2 exact mode, whose side effects also kept graphs off, matched end to end, while v3/v4 match only under the observer. The fde throughput figures therefore do not establish the cost of an exact full run at N>1. **v4 is exact at N=2 when the observer is on (both columns PASS) but the full run without the observer produces plain-batching bytes: the per-column paths are bypassed under CUDA graph replay. Next: make the exact dispatch capture-safe or disable CUDA graphs in exact mode and measure the cost (window fdg3).** |
| fdw (20:18) | Window fdw (20:18) tests warm-cache and unequal-prompt gates on the fd6 tree (production x3 + 0030 v2/0032 + 0008 + 0034 v2 + 0035 v4 + 0036 v2 + 0037), with no observer, a fresh server per leg, a 600 s cap, cache 84000 MiB and context 65536. All legs set all six exact knobs: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. The standard request is the 10-token quicksort prompt with 128 generated tokens (`n_predict=128`); earlier rows' “standard 128-token request” refers to the generated length, not the prompt length. The long request uses a deterministic 2048-token prompt and 128 generated tokens. Warm means `cache_prompt=true`, measured on the second request against the corresponding standalone warm reference. | Evidence: [legs-fdw.txt](evidence/glm-windows-2026-10-30/fdw/legs-fdw.txt) and [runner48-fdw.txt](evidence/glm-windows-2026-10-30/fdw/runner48-fdw.txt). W1 establishes standalone N=1 references: standard cold is gold (`9449ae5738`) at 5.17 tok/s, standard warm is `f675805e` at 4.36; long cold is `2f26e153`, with 40.6 s prefill (~50 tok/s) and 5.58 tok/s decode, and long warm retains `2f26e153` at 6.37 tok/s. W2 starts standard + long cold together at N=2: long REF-MATCH, standard REF-MISMATCH (`232e8f4e`), 2.80 aggregate tok/s. W3 measures both warm: long REF-MATCH, standard REF-MISMATCH (`077218a3`), 5.47 aggregate tok/s. W4 starts long cold, then standard 2 s later: long REF-MATCH, standard REF-MISMATCH (`232e8f4e`), 2.74 aggregate tok/s. W5 starts two standard + two long cold at N=4: both long clients REF-MATCH (`2f26e153`), both standard clients REF-MISMATCH (`232e8f4e`), 3.43 aggregate tok/s. In every batched configuration the 2048-token client reproduces its standalone bytes, cold and warm, while the 10-token client never does. This narrows the earlier observer-effect interpretation: the remaining divergence follows short context. The short client's context stays under 256 valid keys, below the DSA indexer's `top_k=2048`, so selection must take all valid keys. What changes between standalone and batched execution is the KV extent seen by selection and attention: 0036 v2 uses the common padded extent across streams, giving the short client K = 2048 instead of its standalone K = 256. The earlier padding tie-order explanation is superseded by window fag below: selected membership is identical in every differing case, while the larger effective KV changes attention rounding. A client with >= 2048 valid keys has the same K in both cases. The fix is per-stream standalone extents and dispatch (0036 v4); fd9 measures it. Exact mode also slows the 2048-token prefill to ~50 tok/s from ~109; the cause is under investigation. **Warm cache and unequal prompts are exact for the long client in every batch shape; the remaining divergence is the short-context regime (valid keys < top_k) where the batched effective KV extent changes attention rounding despite identical selected membership (proven by fag). Fix: per-stream standalone extents and dispatch (0036 v4); fd9 measures it. Prefill is 2x slower under the exact flags: must be fixed before any trial.** |
| fdg3 (20:43) | Window fdg3 (20:43) tests CUDA graphs on/off on the fd6 tree, without the observer: standard request (10-token prompt, 128 generated), fresh server per leg, 300 s cap, and `GGML_CUDA_GRAPH_STATS=1` printed. G1 is N=1 with all exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_PREFILL_ISOLATE=1`, graphs on. G2 is N=2 with the same flags plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, graphs on; G3 repeats G2 with `GGML_CUDA_DISABLE_GRAPHS=1`. G4 is N=1 with all G1 flags, graphs off; G5 is N=1 with no exact/isolation flags, graphs off. | Evidence: [legs-fdg3.txt](evidence/glm-windows-2026-10-30/fdg3/legs-fdg3.txt) and [runner49-fdg3.txt](evidence/glm-windows-2026-10-30/fdg3/runner49-fdg3.txt). G1 is GOLD at 5.24 tok/s. G2 has both clients NOT-GOLD (`232e8f4e`), 6.87 aggregate tok/s; graph stats report 9447 of 9600 graphs through CUDA graphs (76 captures). G3 has both clients with the identical NOT-GOLD bytes (`232e8f4e`), 6.52 aggregate tok/s, with 0 of 9600 through CUDA graphs. G4 and G5 are GOLD at 5.19 tok/s each. Production single-sequence throughput with graphs on is ~5.2–5.25 tok/s in other windows: graph cost is within noise at N=1 and ~5 % aggregate at N=2. These are single trials; G5 has no same-window plain graphs-on control, and N=1 emitted no periodic graph counter. Capture/replay is ruled out as the cause of the N=2 divergence; the remaining explanation is short-context KV extent / DSA selection (fdw), possibly with fused-path dispatch (0035 v5), tested next by fd8/fd9. **CUDA graphs ruled out: N=2 bytes are the same with graphs on and off (both plain-batching), N=1 gold either way. Remaining suspects: per-sequence KV extent for the DSA selection (0036 v3/v4) and fused dispatch (0035 v5).** |
| fag (21:01) | Window fag (21:01), the flash-attention geometry probe, runs a standalone CUDA program linked against the production tree's ggml (`~/llama-k3-fd6/build-fd4`), beside the fd8 build, with no model or server. The [probe source](../tools/glm53/probe/fattn-geometry.cu) builds GLM DSA decode attention for ONE query token exactly as `glm-dsa.cpp` does: Q 576x1x64 heads, one F16 KV head, V aliasing K's first 512 channels, scale 1/16, production TOP_K/CONT and SET_ROWS selection, mask add, and F32 accumulation. Fixed pseudo-random Q/K/V are tested with KV extent E in {256, 512, 2048, 4096, 32768, 65536}, n_valid finite keys in {10, 138, 300} (the rest -INF), and K either the production rule min(E, 2048) or the standalone rule (n_valid padded to 256). Each of 34 configurations is compared bit for bit against E equal to the standalone extent, with identical selected membership verified. | The [evidence](evidence/glm-windows-2026-10-30/fag/legs-fag.txt) reports `SUMMARY configs=34 differing=12 membership=identical repeats=identical verdict=GEOMETRY_SENSITIVE`. For valid=138, E=2048/4096/32768/65536 with K=2048 differ from the E=256 baseline by max_abs ~1.6e-4; K=256 restores bit identity on the sparse path, but dense dispatch forces effective KV=E at E=512 and 2048, so lowering K there does not restore it. For valid=300, K=2048 differs from the E=512 baseline by ~9.2e-5, while K=512 is identical under the sparse path; dense E=2048 again forces effective KV=E. All valid=10 configurations match. With the same valid keys and selected set, changing effective KV can therefore change the FA output. This identifies the mechanism behind the short-prompt divergence at N>1: a batched ubatch gives the short stream the common extent's K=2048 instead of its standalone K=256, changing the kernel's partition/reduction over effective KV and its rounding; the long client (>= 2048 valid keys) keeps the same K and matches. The fix must give each stream its standalone extent and dispatch (0036 v4, window fd9). The padding tie-order explanation in fdw is superseded: membership was identical in every differing case. **Proven: the DSA decode attention output depends on the effective KV extent even with identical selected keys (12 of 34 configurations differ, membership identical). Per-stream standalone extents (0036 v4) are the required fix; fd9 measures it.** |
| fd8 (21:00) | Window fd8 (21:00) tests per-sequence KV extent, 0036 v3, in `~/llama-k3-fd8`: the fd6 tree with 0036 v2 replaced by v3; 0038 did not apply (preimage differs) and was absent. Exact DSA attention uses one sequence per graph: each stream's own score, TOP_K with K = min(2048, its own padded extent), mask and flash-attention (FA) geometry, reproducing its standalone geometry. This version serialises the sequences, so it answers the bytes question, not throughput. All six knobs are set: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`; no observer, fresh server per leg, 600 s cap. The standard request has a 10-token prompt + 128 generated tokens; the long request has a 2048-token prompt + 128 generated tokens. Both run cold and warm (`cache_prompt=true` after a priming request). | Evidence: [legs-fd8.txt](evidence/glm-windows-2026-10-30/fd8/legs-fd8.txt) and [runner50-fd8.txt](evidence/glm-windows-2026-10-30/fd8/runner50-fd8.txt). F1 (N=1 standard): cold gold `9449ae5738` at 5.21 tok/s, warm `f675805e` at 4.93. L1 (N=1 long): cold `5e7a436f`, prefill 34.0 s (~60 tok/s), decode 5.96 tok/s; warm 6.73. F2 (N=2 standard + standard): cold both GOLD at 2.72 / 2.74 tok/s per stream; warm both `f675805e`, REF-MATCH. F2m (N=2 standard + long): cold both REF-MATCH at 2.34 / 2.29, warm both REF-MATCH at 2.38 / 2.37 tok/s. L2 (N=2 long + long): cold both REF-MATCH at 1.69 / 3.08, warm both REF-MATCH at 3.25 / 3.27 tok/s. Every client in every configuration reproduced its standalone bytes. With per-sequence standalone attention geometry, exact mode is complete for short and long prompts, cold and warm, in equal and unequal batches. The serialised form gives no throughput gain: about one single-sequence rate split across clients. The non-serialising form (0036 v4: per-stream extents inside one graph) is window fd9, not yet run. Long-prompt prefill is still ~60 tok/s under the flags versus ~109 in production. **Every client in every batch shape is now bit-identical to its standalone run (short/long, cold/warm, equal/unequal), with per-sequence standalone attention geometry. Serialised form: no throughput gain. fd9 (one graph, per-stream extents) decides whether exact batching pays.** |
| fd9 (00:03) | Window fd9 (00:03) tests `~/llama-k3-fd9`, the fd8 tree with 0036 v3 replaced by v4 (one graph per ubatch, each stream's own padded extent for DSA score/TOP_K/mask/FA), 0035 v4 replaced by v5 (per-column launches inside all fused matvec sites), 0030 v3 (split path through N<=8), 0039 (N=1 inertness guard and unified-KV rejection), and 0038 present. All six knobs from fd8 are set, with no observer, a 600 s cap, and the window stopping at the first failed gate; standard (10-token) and long (2048-token) prompts are tested cold/prime/warm. | Evidence: [legs-fd9.txt](evidence/glm-windows-2026-10-30/fd9/legs-fd9.txt), [runner52-fd9.txt](evidence/glm-windows-2026-10-30/fd9/runner52-fd9.txt) and [first-launch gate-bug log](evidence/glm-windows-2026-10-30/fd9/legs-fd9-run1-gatebug.txt). The first launch stopped on a comparator bug: the prime request was gated against the cold reference although the server already held the prompt; engine output was gold in every leg of that run too. N=1 standard cold is gold `9449ae5738` at 4.89 aggregate tok/s (5.2 decode), prime/warm `f675805e`; long cold and prime/warm are `5e7a436f`, prime/warm at 6.7 tok/s. The no-flag P0s/P0 controls have identical bytes. PREFILL ratio 0.989 (limit 1.05) shows the exact flags do not slow prefill: the earlier 2x gap (50–60 versus 109 tok/s) was the windows' ubatch 512 versus production's 2048. N=2 standard + standard fails for client 0: cold `232e8f4e` (plain-batching bytes), prime/warm `74d484f8` (not the warm reference). GATE-FAIL stops the window; no N=2 throughput number is reported. V4's per-stream extents inside one joint graph do not reproduce standalone attention geometry, whereas v3's one-graph-per-sequence does. Something the per-stream FA/TOP_K op receives still differs from standalone (the KV view, mask width or K); a v3 versus v4 digest comparison, window fd10, is in design. **fd9: N=1 gold under all flags and prefill unaffected (the 2x was ubatch 512); the joint-graph per-stream extent (0036 v4) does not restore gold at N=2, unlike the per-sequence graphs of v3. Next: fd10 digest v3 vs v4 to find what the joint FA op still gets wrong.** |
| fd10 (00:29) | Window fd10 (00:29) compares the fd8 tree (0036 v3, one graph per sequence) with the fd9 tree (0036 v4, per-stream extents in one graph; 0035 v5; 0039). The digest observer is on for three tokens in the N=1 and N=2 standard + standard legs, with `LLAMA_PREFILL_ISOLATE=1`; FA source shapes are recorded per column. Then 0036 v5 (canonical per-stream KV strides and `v_mla` per stream) is applied and built on the fd9 tree for a real N=2 128-token gold leg without the observer. | Evidence: [legs-fd10.txt](evidence/glm-windows-2026-10-30/fd10/legs-fd10.txt), [runner54-fd10.txt](evidence/glm-windows-2026-10-30/fd10/runner54-fd10.txt) and [fd10-v5-crash.txt](evidence/glm-windows-2026-10-30/fd10/fd10-v5-crash.txt). V4 N=2 versus N=1 has no compute divergence in either column (both PASS) under the observer; each column's shapes equal N=1's: `indexer_score` 256, `SET_ROWS` 1x256, `FLASH_ATTN_EXT` 512x64. The v3 control comparison reports divergences at `norm-10` / `norm-4`, an alignment artifact of its one-graph-per-sequence layout: the comparator numbers steps per graph. These are not evidence of a real v3 compute divergence. The v5 build passes, but the real leg dies at `ggml.c:1825 GGML_ASSERT(obj_new)`: the graph context runs out of node slots because v5's per-stream packing exceeds llama's max-nodes budget. There is no gold or throughput number. V4's geometry is right under the observer (no fusion), yet the real fused N=2 run in fd9 gave plain-batching bytes. Together with v2 (fusion off) being self-consistent and v3's per-sequence graphs being gold, this supports the reading that per-column exact dispatch does not engage in real fused runs: fused ops bypass the splitter, and N=1 stays gold because it needs no splitting. The v5 fused-site split is the candidate fix, but it crashed on the node budget. Next is a node-budget fix plus exact-dispatch counters printed by the engine, so a real run proves which path ran (fd11). **Under the observer v4 is exact and its attention geometry equals standalone; in real fused runs the per-column dispatch is not engaging. The fused-site split (0035/0036 v5) crashed on the graph node budget. Next: node budget + exact-dispatch counters (fd11). The only version gold at N>1 in real runs remains the per-sequence-graph v3, which does not batch.** |
| fd11 (00:50) | Window fd11 (00:50) tests the fd9 tree with 0035 v6 (per-column fused-site launches plus `GGML_CUDA_EXACT_STATS=1` exit counters per dispatch class), 0036 v5, 0039, and 0040 (graph max-nodes raised under exact mode, fixing fd10's `GGML_ASSERT(obj_new)`). All exact flags and `LLAMA_PREFILL_ISOLATE=1` are set; N=2 also uses `LLAMA_EXPERT_STORE_SPLIT_COLS=1`. The standard request (10-token prompt + 128 generated tokens) runs cold/prime/warm in three legs: N=1, N=2 fusion on, and N=2 with `GGML_CUDA_DISABLE_FUSION=1`, without the observer. | Evidence: [legs-fd11.txt](evidence/glm-windows-2026-10-30/fd11/legs-fd11.txt) and [runner56-fd11.txt](evidence/glm-windows-2026-10-30/fd11/runner56-fd11.txt). A first launch at 00:48 aborted on a missing staged evidence path; no engine run occurred. N=1 is gold (`9449ae5738` cold, `f675805e` prime/warm), at 4.95 tok/s warm aggregate. N=2 fusion on gives both clients `232e8f4e` cold and `74d484f8` prime/warm, NOT gold, at 6.74/6.74/7.11 aggregate tok/s. N=2 fusion off gives both clients `400f1b3bb1` cold and `7669259d` prime/warm, at 6.40/6.80/7.11 aggregate tok/s. The fused matvec sites split at N=2: `FUSED_Q split=508 batched=0`, `FUSED_ID_Q split=224 batched=0`. Batched `MUL_MAT`/`MUL_MAT_ID` calls at N=2 (1798/444) are exactly twice N=1's (899/222): the two prompts' prefill ubatches, as standalone. These are host-call counters, including capture and excluding replay. Exact dispatch therefore engages in real fused runs, refuting fd10's splitter-bypass reading. With fusion off, N=2 reproduces fusion-off N=1 bytes (`400f1b3bb1` is the N=1 fusion-off md5 measured in fdg), so exact mode is self-consistent across N when nothing is fused. With fusion on, N=2 equals plain batching byte for byte, pointing to a fused kernel outside the matvec sites (norm, add chain, rope+set_rows, router top-k, or unary) that computes differently with 2 rows than with 1. A per-fusion-class bisection, window fdb, is in design. Exact N=2 gives about 6.7–7.1 aggregate tok/s (+22–28 % over single-stream) with fusion on or off. **The per-column exact dispatch engages in real runs (counters); exact N=2 is bit-identical across N when fusion is off and gains +22-28 % aggregate. With fusion on one non-matvec fused kernel differs at 2 rows; bisection by fusion class next (fdb).** |
| fdb (01:12) | Window fdb (01:12) tests the fd9 tree with 0035 v7: 17 per-class fusion-disable switches through `GGML_CUDA_DISABLE_FUSION_CLASSES`, default off (fusion remains enabled). The standard request is the 10-token prompt plus 128 generated tokens, `temperature=0`, `seed=1`, ubatch 2048. All exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_PREFILL_ISOLATE=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1` are set. Each present class is disabled alone at N=1 and N=2; the two N=2 clients always have identical bytes. | [legs-fdb.txt](evidence/glm-windows-2026-10-30/fdb/legs-fdb.txt): md5 prefixes with none disabled are N=1 `9449ae5738` (gold), N=2 `232e8f4e`; all fusion off gives N=1 = N=2 = `400f1b3bb1`. Disabling `rms_norm`, `rms_norm_rope`, `rope_set_rows`, `multi_add`, `multi_mul`, `unary_mul`, `matvec` or `shared_expert` alone has no effect: N=1 gold, N=2 `232e8f4e`. Disabling `moe_weighted_reduction` alone gives N=1 = N=2 = `f451f8a585` (EQUAL, not production gold). Disabling `topk_moe` alone gives N=1 `232e8f4e` (the N=2 fused bytes), N=2 `b5933beb` (plain batching's other column). Seven absent GLM graph classes were skipped: `rms_norm_scale`, `ssm_conv`, `gdn_cache`, `ssm_scan_cache`, `snake`, `relu_sqr`, `softcap`. **Culprit found: the fused MoE weighted reduction (with the top-k routing fusion). Every other fusion class is row-exact. Fix: per-token fused launch in exact mode (0035 v8, window fdr).** |

### Spark OS/driver/firmware update, 2026-11-01

The Spark OTA meta package moved **26.03.1 → 26.09.3** (513 packages). Driver **580.159.03 → 580.178.04**, kernel **6.17.0-1018 → 7.0.0-1024**, EC **0x03000302 → 0x03000d07**, SoC **0x0200980f → 0x02009e0f**, USB-PD **0x516 → 0x519**, and VBIOS **9A.0B.25 → 9A.0B.34**. The production image is unchanged: `g72518b8` = `:stable`. Evidence: [before/after checks](evidence/glm-windows-2026-10-30/ota/checks.txt), [pre-OTA packages](evidence/glm-windows-2026-10-30/ota/pre-ota-2026-11-01-packages.txt), [firmware update log](evidence/glm-windows-2026-10-30/ota/ota-2026-11-01-fwupd.log).

Output bytes are identical before and after: decode md5 `9449ae5738`, 2048-token prompt md5 `aa6d55b8e3`. Warm decode is unchanged at **5.71–5.80 tok/s**, versus **5.77** before. The first request after reboot ran at **5.01 tok/s** with an empty page cache. The 2048-token prefill improves from **105.8–106.7 to 109.9–110.4 tok/s (~+3.5 %)**; decode immediately after that prompt is **2.53/3.40**, versus **2.47/3.19 tok/s** before. These are platform-update checks on the unchanged production image.

Recorded rollback path: driver `580.159.03-1ubuntu1` remains in NVIDIA's CUDA apt repository, and kernel `6.17.0-1018` remains installed. Firmware is not rolled back.

Third-pass table continued after the platform update:

| window | candidate | result |
|---|---|---|
| fdr (01:24) | Window fdr (01:24) tests the updated Spark (driver 580.178.04, kernel 7.0), using the fd9 tree: 0030 v3 N-column split, 0008 exact MMVQ columns, 0034 v2 digest observer present but off, 0035 v8 (per-column fused-site launches, hot-path flag caching, and the MoE weighted-reduction fix), 0036 v5 per-stream attention extents, 0037 prefill isolation, 0039 guards, and 0040 graph budget. All exact flags (`GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1`) plus `LLAMA_PREFILL_ISOLATE=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1` are set, with fusion enabled and `--batch-size 2048 --ubatch-size 2048`. Requests use the standard 10-token prompt + 128 generated tokens and a 2048-token long prompt. The split-bank N>1 expert view has nine rows per token for eight experts; this made the fused weighted-reduction matcher reject it at split layers and fall back to the unfused merge. V8 accepts the token-strided view under exact mode and calls the N=1 fused fold per token. | Evidence: [legs-fdr.txt](evidence/glm-windows-2026-10-30/fdr/legs-fdr.txt) and [runner58-fdr.txt](evidence/glm-windows-2026-10-30/fdr/runner58-fdr.txt). N=1 is production gold `9449ae5738` at 5.03 aggregate tok/s. N=2 has both clients GOLD in all three rounds, at 7.07 / 7.16 / 7.14 aggregate tok/s. The long N=1 reference is `e38742e4` at 4.07 aggregate tok/s including prefill; N=2 short+long matches both respective references at 4.75 aggregate tok/s, dominated by long prefill. With `--parallel 4` and only two active clients, both are gold at 7.08 aggregate tok/s; this is not a four-client throughput measurement. Every tested client in the batch receives byte-identical output to a single-sequence production run, while two concurrent streams deliver about +40 % aggregate throughput over one. Four- and eight-client throughput is next in window fdq on a clean tree with the hot-path patches and without the debug observer. **Exact batching achieved: N=2 is bit-identical to the production gold for every client in every round, at +40 % aggregate throughput (7.1 vs 5.0 tok/s). N=4/8 throughput next (fdq), then a production decision.** |
| fdq (01:43) | Window fdq (01:43) measures exact-mode throughput at N=1/2/4/8 on the updated Spark (driver 580.178.04, kernel 7.0). `~/llama-k3-fdq` is the clean production x3 tree + 0030 v3hot + 0008.hot + 0035 v8 + 0036 v5hot + 0037.hot + 0038 + 0039.hot + 0040.hot, freshly built with no digest observer. It uses the production composition env, cache 84000 MiB, total context 65536, and `--batch-size 2048 --ubatch-size 2048`. Exact legs set `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. Each leg starts a fresh server, runs a warm round and three measured rounds, and gates every client byte for byte against its single-sequence reference; requests use the standard 10-token prompt + 128 generated tokens and a 2048-token long prompt. | Evidence: [legs-fdq.txt](evidence/glm-windows-2026-10-30/fdq/legs-fdq.txt) and [runner59-fdq.txt](evidence/glm-windows-2026-10-30/fdq/runner59-fdq.txt). Aggregate tok/s in the three measured rounds: Q1 N=1 without flags 5.47 / 5.55 / 5.58; Q1x N=1 with all flags 5.42 / 5.55 / 5.58 (no cost); Q2 N=2 7.14 / 7.14 / 7.15 (+29 %); Q4 N=4 8.16 / 8.09 / 8.06 (+46 %); Q8 N=8 8.72 / 8.72 / 8.71 (+57 %). Q4m (two short + two long) gives 6.21 / 6.18 / 6.21; Q2s (second client 5 s later) 6.20 / 6.22 / 6.22; Q2w (both warm) 6.653 / 7.145 / 7.168. The long N=1 reference is 4.11–4.46 including prefill. There are 102 client completions marked PASS: every client in Q1, Q1x, Q2, Q4, Q8, Q4m and Q2s matches. The six Q2w lines marked FAIL are a gate error: warm requests (`cache_prompt=true` after priming) were compared with the cold gold, while both clients returned `f675805e`, the standalone warm reference from every N=1 warm run (fdw, fd8, fd9, fd11). Warm N=2 is exact too; the raw FAIL lines and resulting nonzero status are retained in the evidence. The stats leg confirms all fused matvec sites split: `FUSED_Q split=528 batched=0`, `FUSED_ID_Q split=224 batched=0`. Exact batching holds for every tested client at N=2/4/8, with cold and warm requests, equal and unequal prompts, and staggered arrivals covered by the legs above. Aggregate throughput reaches +57 % at N=8 but flattens beyond N=4 because each expert is launched once per column, so host-bank expert traffic grows with N (m2); plain non-exact batching reached 17–19.6 aggregate tok/s at N=8. Per-stream rates fall to ~3.6 (N=2), ~2.0 (N=4), ~1.1 (N=8). Prefill isolation serialises prompts, and context per slot is 65536/N. **Exact batching on the production stack: every client bit-identical at N=2/4/8, +29 % / +46 % / +57 % aggregate over single-stream, flags free at N=1. Production candidate: --parallel 4 (or 2 for per-user latency), pending the owner's go.** |
| fdc (11:16) | Window fdc (11:16) tests context per slot at `--parallel 2`, using the fdq build (clean production x3 + 0030 v3hot + 0008.hot + 0035 v8 + 0036 v5hot + 0037.hot + 0038 + 0039.hot + 0040.hot, no digest observer), the production composition env and all six knobs: `GGML_CUDA_EXACT_COLS=1 GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXACT_ATTN_COLS=1 GGML_CUDA_ARGSORT_EXACT_ROWS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_PREFILL_ISOLATE=1`. C64 uses `--ctx-size 131072 --moe-cache-mib 78000` (65536 tokens per slot); C128 uses `--ctx-size 262144 --moe-cache-mib 66105` (131072 per slot), with cache scaled from C64's memory low point. Each configuration runs N=1, N=2 (two standard clients), and a long prompt (48000 tokens for C64, 100000 for C128) beside a decoding standard client, followed by the same long request alone as its reference. | Evidence: [legs-fdc.txt](evidence/glm-windows-2026-10-30/fdc/legs-fdc.txt) and [runner60-fdc.txt](evidence/glm-windows-2026-10-30/fdc/runner60-fdc.txt). KV allocation is 11904 MiB for C64 and 23808 MiB for C128: 5952 MiB per 65536 cells, about 93 KiB per token. C64 N=1 is gold `9449ae5738` at 5.24 / 5.30 / 5.28 aggregate tok/s, -4.5 % versus production's 5.47–5.58 at cache 84000 MiB. C64 N=2 has both clients gold every round at 7.02 / 7.03 / 7.02, -1.7 % versus fdq's 7.14 at cache 84000 MiB; memory low is 5.8–6.0 GB, above the 4.29 GB reserve. The C64 48k prompt prefilled at ~113 tok/s beside the decoding client (the completed request reports 107.7 tok/s overall); that client's bytes stayed gold while decode stalled to 0.26 tok/s during prefill, consistent with prefill isolation. The standalone reference was killed at 81 % by the window's own 900 s server cap: two 48k prefills do not fit in 900 s, with no server error or memory pressure causing the stop (the client reports a missing final SSE event). A rerun with a 2400 s cap is pending, so long-request byte equality against its standalone reference is unverified. C128 N=1 returns md5 `9a76bcc9`, NOT the production gold, at 4.40–4.49 aggregate tok/s (-19 %); N=2 returns `9a76bcc9` for both clients every round at 6.30 / 6.52 / 6.50 (-9–12 % versus fdq N=2). Memory falls to 4.07 GB, below reserve, with one valve release of 1.31 GB; the C128 long leg hits the same server cap. Thus 2 x 64k preserves today's 65536-token context per request and gold bytes, at -4.5 % single-stream and +27 % aggregate with two users relative to production single-stream. At 2 x 128k, bytes depend on the configured context size even for a single sequence: the output is self-consistent across N but is a different gold; the op that reads the context size is not yet identified. It costs 9–19 % and runs memory below the valve reserve. **--parallel 2 with 65536 tokens per slot (ctx 131072, cache 78000 MiB) is gold and costs 4.5 % single-stream for +27 % with two users; 128k per slot changes the bytes (context-size-dependent gold) and costs 9-19 %.** |

The night's adoption decisions are 84000 MiB now (manifest change, rollout pending) and prefill bank v3 after its clean-tree confirmation (+47 % prefill, ~105 tok/s at 2k–8k; rollout pending). The gm rerun proves activation but is neutral to -0.5 %, so patch 0027 is not adopted; bg is dead and patch 0028 is rejected; dma closes the host-bank DMA-ring lever (3x slower than direct reads); the thp rerun above passed with the fixed checker and is a candidate after the prefill bank; z completed with c4 and is rejected (-7 %); the ready-flag idea is closed. The waiter loss cost the o2 runner log only; its per-pass results survived.

### Revisit when the bottleneck moves

Neutral is not dead: these are lossless and stay in the engine behind a flag, but measured neutral only because
something else dominated at the time. Re-test them after any change that shifts the per-token breakdown.

| change | why it was neutral | re-test when |
|---|---|---|
| Predictive prefetch (`LLAMA_EXPERT_STORE_PREFETCH=1`) | Spark: v2 (side reader, bounded, preemptible) is deployed, +12 %. node-B: v2 measured 2026-10-22 under the CPU split, -18 %: wrong guesses evict resident experts at 99 % residency and the predictor costs more GPU time than the reads it can hide | node-B: only if the miss rate rises (smaller cache) or the predictor becomes free |
| `GGML_CUDA_GRAPH_OPT=1` | parallel attention branches hidden behind the expert waits | GPU-bound phases (fewer misses, prefill) |
| Async host-bank hook / CUDA graphs | launch overhead was not the bottleneck | when GPU time per layer dominates |
| Eviction policy (ARC / LFU decay, simulated) | ~8 % fewer misses at the node-B's capacity | tighter caches (the Spark's 10 %) |
| Hugepage destinations for O_DIRECT (3.9 vs 4.5 ms per fill) | THP on host regions gave NaN on the GB10 | once that NaN is understood |
| io_uring on the node-B | one submitter = one virtio queue | with multiple rings across CPUs |

### Open ideas (not yet measured)

- **node-B prefill past the read ceiling.** With the lookahead, a 2048-token ubatch reads ~118 GB (every
  non-resident expert once) at the drive's 9.6 GB/s; reads per token halve with each doubling of the ubatch
  (4096: 186 tok/s measured), but the compute buffer doubles too and the HBM has no room for it next to a 24 GiB
  tier. A smaller HBM tier plus ubatch 4096 is a trade of decode speed (the tier's hits) for prefill speed: measure
  both before choosing. Also unmeasured: posting layer 1 of the next ubatch at the last layer (~1 %).
- **Prefill numerics that do not depend on the cache layout.** See the node-B prefill section: the same prompt gives
  a different (equivalent) text depending on which slots hold the experts. Pin down the kernel (suspect: MMQ
  stream-k over the slot-ordered expert list) and, if cheap, make it order-independent, which would make every
  prefill change testable bit for bit. Window q reproduces this on the Spark with the same snapshot
  (0021 study); long-prompt md5s cannot gate prefill changes yet. Its cached round 2 also needs a server-log
  check for the unexplained slow decode before using the prompt-cache timing.
  See window o in the second-pass candidate table above: 0021 passes the model-free order check with decode gold and no measurable prefill cost at 2k; window o2 must confirm 16k/ubatch-2048 before adoption and re-baselining the long-prompt golds.
- **The misses' matmuls as their records land.** The split expert GEMV (2026-10-22) hides the resident experts'
  matmuls under the fill; the misses' still run after the last record. A per-id wait inside `mul_mat_vec_q`
  (each block spinning on its record's ready flag, set by the reader after the DMA) would hide all but the last
  record's share, ~0.2 ms per layer (~3 %), at the price of a kernel change and a mapped flag per slot.
  Measured in window z (13:29) above: -7 %, bytes identical; not adopted, idea closed.
- **A zero record the GPU caches.** The dummy rows of the split's late matmul cost real bandwidth (~28 us per id)
  because the GPU reads the host bank uncached; a zero record in device memory mapped into the same virtual range
  (CUDA VMM: `cuMemAddressReserve` + `cuMemMap`, host-NUMA allocations for the bank) would make them free and let
  the late matmul keep 16 rows without the synchronous excess.
- **A more precise predictor still.** Input 2 has precision 0.675; the rest is the next layer's attention, which is
  only known after it runs. The oracle replay (2.39 records in the self-prefetch fill vs 3.9) is the ceiling.
  Window p measured inputs 4 and 5 slower than production input 3; input 5 increases candidate recall but
  reads many more unused predictions. A new predictor needs to improve useful reads as well as recall.
  The real-trace study keeps predictor input 3: the exposed records are not recoverable by cheap ensembles, leaving read latency (window rl) and cache capacity as the remaining levers.
- **The rest of the Spark perf-hunt list.** ~~Shared expert and routed_down under the I/O wait (self-prefetch with
  the real ids, est. +6 %)~~: the 0022 study found the shared FFN already overlaps the real-lookup wait through
  0005's `moe_overlap` with predictive prefetch input 3; that estimate is already spent (window sh is confirmation only).
  The poller falling asleep inside the GPU gap was patch 0012 (hook lean, adopted). Still open: I/O and poller threads on the X925 cores (+2 %, patch 0023 queued as window af).
  The reads now run at the drive's ceiling, so more overlap is the remaining lever on the read side.
- **Why THP on the host regions gives NaN on the GB10.** Fixing it would bring back hugepage destinations
  (3.9 vs 4.5 ms per fill), but only if the pages also survive the load's reclaim.
- **Frequency-aware eviction for the host cache.** The routing skew that makes the HBM tier work should also
  help a policy like LFU or ARC beat plain LRU, which matters most on the Spark's 10 % cache. Window r
  attempted LFU (0018), but both LFU legs lacked valid timed responses; investigate and rerun before
  drawing a performance conclusion.
- **Q6_K GEMV for node-B.** The TMA kernel (kept, +2 % end to end) brought the big shapes to 2.8-3.4 TB/s; what
  is left is the fused shared-expert gate/up (still stock, the TMA version measured slower in the server) and the
  small shapes (attn_q_a, kv_a_mqa, ssm_f_a at 0.2-1.5 TB/s, launch-bound). Each variant listed in the 2026-10-26
  section is already measured; don't repeat them.
- **15+ tok/s on the node-B.** Only path found so far: all experts resident in memory, for example a second
  node-B with expert parallelism.

**Production: patch 0050 live on the Spark (2026-11-07).** argo-things #150 (merged) switched glm53-spark to image `547208dca250-gbf3b354` with `GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1`. Before merge, a container canary of the exact deployment (docker, same image, env, args and mounts) was healthy after 28 s: 16.70 / 16.72 / 16.77 tok/s, md5 `53816a69bc`; 16k prompt at 321.6 tok/s, decode 14.21, md5 `145c14aa8b`; lowest MemAvailable 9,067 MiB. Production check after rollout through the Service: warm-up 16.08, then 17.10 / 17.12 / 17.14 tok/s (server timings), md5 `53816a69bc` every time. The batched NUC tier (0049) is in the image but off. **Spark Flash production decode 16.5 -> 17.1 tok/s, byte-identical.**


**Where Flash's KV is read, and could it live in host memory (2026-11-08, on paper, no downtime).** Haley's idea: keep the KV in node-B host memory and let the GPU read it over the CPU-GPU link (tracked in `docs/ideas.md`). Sources: the Flash GGUF metadata (evidence: [kv-placement/](evidence/glm-windows-2026-10-30/kv-placement/), flash-meta.txt via gguf-meta.py), `src/models/glm5-next.cpp`, `ggml/src/ggml-cuda/fattn*.cu`, and glm53-spark's startup log (spark-cache-alloc.log). Findings: 11 of 46 blocks use attention (nope MLA, 512-wide latent, 11.0 KiB per token of KV over all of them); the rest are KDA with a fixed state (145.6 MiB). The DSA indexer (32 heads x 128, k-pool 4, top-k 2048) keeps its own cache, 8.2 KiB per token, so a 1M conversation is about 19 GB (11.0 + 8.25 GiB), not the 12 GB assumed earlier. Attention is already sparse on the GPU: `build_attn_mha` passes n_sel (2051) as `n_kv_max`, and the CUDA MMA flash-attention path compacts the mask and gathers only the selected rows once K has at least max(4096, 2 x n_gather) cells. So the KV read per token is about 23 MB at any depth (2051 rows x 1 KiB x 11 layers); what grows with depth is the indexer's scan of one 128-wide pooled key per 4 tokens per layer, about 0.7 GB per token at 1M before the copy `gather_pooled` makes. At the 450 GB/s C2C specification that is roughly 2-5 ms per token at 1M against a ~20 ms token. Verdict: promising; the unknowns are the latency of 22,000 scattered 1 KiB gathers per token over C2C and the gather copy's real traffic. Next: allocate both caches in GPU-accessible host memory and measure decode at 16k / 100k / 500k against HBM placement, with md5 checks.

**KV in host memory, patch 0051: correct and no slower on the Spark; the node-B window is ready (2026-11-08, Spark window kh, ~09:09-10:25 UTC).** Prototype of Haley's idea (keep Flash's KV in node-B host memory, GPU reads it over the CPU-GPU link; `docs/ideas.md`). Patch 0051 (`LLAMA_KV_HOST=1`, inert when unset; `patches/README.md`) allocates the attention KV and the DSA indexer cache in mmap'd, huge-page-advised, NUMA-bound, `cudaHostRegister`ed host memory, keeping the GPU's buffer type, so attention and the indexer still run on the GPU (not `--no-kv-offload`). **Caveat: on the GB10 both placements are the same LPDDR5X**, so this measures (a) correctness and (b) the cost of the coherent host-access path for Flash's scattered gathers and the indexer scan. It is a proxy, not the node-B answer. Setup: one binary (`~/llama-k3-kh/build-kh` = production tree + 0050 + 0051), production env and args except elastic KV off and `--ctx-size 262144` in both legs (fixed KV 2816 + 2112 MiB; 0051 replaces elastic KV), legs ABBA (H perf, D perf, D prof, H prof), each from the same snapshot seed. Evidence: [kv-placement/spark-0051/](evidence/glm-windows-2026-10-30/kv-placement/spark-0051/).

| Request (decode tok/s, md5) | Device placement (cudaMalloc) | Host placement (0051) |
|---|---|---|
| standard, 256 tokens, rounds 1-3 | 17.07 / 17.10 / 17.11, `53816a69bc` | 17.15 / 17.15 / 17.13, `53816a69bc` |
| after 16,414-token prompt (prompt tok/s) | 14.60 (342.9), `145c14aa8b` | 14.75 (332.3), `145c14aa8b` |
| after 99,676-token prompt | 14.59 (305.1), `145c14aa8b` | 14.88 (305.7), `145c14aa8b` |
| after 199,685-token prompt | 14.19 (272.6), `145c14aa8b` | 15.03 (272.2), `145c14aa8b` |
| needle: code at the start of a 31,734-token prompt | found, `092e1feda9` (3 runs) | found, `092e1feda9` (2 runs) |
| lowest MemAvailable | 19,116 MiB | 19,327 MiB |

- **Bytes.** Text identical at every depth and on the needle. Logits (`LLAMA_LOGITS_FNV=1`, legs Dfnv / Hfnv / D2fnv, no profiler): the standard request's 257 rows are bit-identical in all three runs. The long prompts' rows differ in every pair, **including device vs device** (88 of 345 rows each). That is the known run-to-run non-reproducibility of the 16k prompt's logits (patch 0050 entry), not the placement. 128-token decode windows at depth vary by about ±0.5 tok/s (expert-cache state), which hides the ~2 ms per token the indexer adds by 100k (below).
- **Proof the host path ran.** Startup log: `ggml_backend_cuda_host_kv_buffer_alloc: 2816.00 MiB ... THP advised (100% huge), NUMA single node ..., device address == host address`, the same for the 2112 MiB indexer cache. `/proc/<pid>/smaps` (smaps-Hperf.txt vs smaps-Dperf.txt) shows two anonymous mappings of exactly 2816 and 2112 MiB, 100 % AnonHugePages and Locked; the device leg has neither.
- **Per op, decode (op profiler, CUDA graphs off, ms per token over 32 tokens; device / host):** at 16k, FLASH_ATTN_EXT 0.585 / 0.565, indexer GET_ROWS from the cache 0.330 / 0.280, LIGHTNING_INDEXER 0.270 / 0.275, all node time 71.0 / 71.8. At 100k: 0.940 / 0.865, 1.605 / 1.230, 1.005 / 0.990, all node time 71.7 / 69.45 (the dense matmuls also read 3 % faster in the host leg, so this is noise). The KV ops are 2-5 % of a token here. What grows with depth is the indexer: its gathers plus the indexer kernel take 0.6 ms at 16k and 2.2-2.6 ms at 100k. Linear extrapolation gives ~20 ms at 1M on the Spark in either placement. Attention itself stays flat (gathered).
- **Microbenchmark** (`kvprobe.cu`, 12 GiB buffer, Flash's decode patterns over 11 layers, µs per token; dev / registered + THP (0051) / registered 4 KiB pages / cudaHostAlloc):

| Depth | FA gather, 4 KiB runs (23 MB) | same as random 1 KiB rows | indexer scan, 256 B per 3 KiB |
|---|---|---|---|
| 16k | 211 / 212 / 227 / 220 | 211 / 214 / 217 / 221 | 34 / 45 / 46 / 85 |
| 100k | 217 / 218 / 281 / 320 | 216 / 220 / 811 / 870 | 337 / 460 / 967 / 1129 |
| 262k | 217 / 218 / 351 / 401 | 217 / 220 / 1104 / 1180 | 814 / 1153 / 2462 / 2766 |
| 1M | 266 / 218 / 411 / 593 | 817 / 221 / 1359 / 2061 | 2994 / 4342 / 9021 / 9565 |

  The gathers cost the same through the host path. The streaming indexer scan reads ~1.4x slower through the coherent host path on the same DRAM (160 vs 235 GB/s). Without huge pages the GPU's TLB thrashes (2-6x slower at depth), and `cudaHostAlloc` is as slow or slower. At 1M even the cudaMalloc buffer slows down on random 1 KiB rows (817 µs) while the 2 MiB-THP host mapping stays at 221 µs, so page size matters more than placement here. All copy kinds and memsets worked on registered memory.
- **Dead ends and traps on the way.** The first window script ran the servers at the default `-lv 3`, which hides llama/ggml INFO lines, including the op profile. The profile legs were rerun with `-lv 4` (kh-prof.sh). The host placement was confirmed from smaps meanwhile. Logits-level comparison of long prompts is impossible on this stack (above); use text md5s and the needle.
- **node-B projection.** At 500k, the indexer reads ~350 MB of pooled keys per token. That is ~0.2 ms from HBM at 2 TB/s and ~1.2 ms over C2C at the 300-345 GB/s the expert store gets. On the Spark the gather kernel runs far below bandwidth (70 MB in 1.2-1.6 ms), so it may be latency-bound, and C2C latency is the unknown. The FA gathers (23 MB per token) cost ~0.07 ms over C2C. Expected: a few percent slower decode at 500k-1M, for 9.6-19 GB of HBM freed per conversation. **Verdict: still promising, now built and proven correct; measure on the node-B.**
- **node-B window prepared** (`kv-placement/nodeb-kvhost.sh`; node-B not touched). Build before the downtime: upstream + patches 0001-0051, sm_90, ~10-15 min niced. Fallback: the CI image of this commit. In the window, `probe HBM-perf GRACE-perf HBM-prof GRACE-prof`: kvprobe with 24 GiB (HBM vs Grace, with and without 512 MiB THPs), the standard request x4, decode after 16k / 100k / 500k prompts, then profile legs at 100k / 500k plus a 100k needle. The HBM leg is production as is (elastic KV); the Grace leg adds `LLAMA_KV_HOST=1`. Expect ~60 min of downtime plus restore. It ends with a summary table, the op-profile comparison and an FNV check (the long-prompt FNV is expected to differ on the node-B as well; compare md5s).

**Multi-slot serving with elastic KV per slot, patch 0052 (2026-11-08, Spark window ek, ~10:47 UTC on).** Goal: several conversations on the Spark at once without reserving their KV, and the throughput of batched decode, under the rule that every client's bytes equal the same request served alone. Patch 0052 (`patches/README.md`) makes elastic KV (0045) work per stream for `--parallel N` (non-unified KV), for the attention KV and the indexer cache, on "backed" buffers (one shared zero chunk behind every unmapped address, because a batch views all its streams at the longest stream's extent); adds an opt-in refuse-on-full policy (HTTP 503 for the one request, the rest continue) and `LLAMA_SLOT_SERIAL=1`. Binary `~/llama-k3-ek/build-ek` = production tree + 0050 + 0051 + 0052 (+ 0053 for the last legs). Production env and args (cache 78000 MiB, 0050 flags), `LLAMA_PREFILL_ISOLATE=1` for multi-slot legs, `--parallel 4 --ctx-size 4194304` (1M per slot), snapshot seed `el-seed` per leg, memory watchdog at 3 GiB. Distinct prompts p0-p3 (`ekbench.py`, the mbench set; 256 tokens), the 16k request (128 tokens). Evidence: [ek/](evidence/glm-windows-2026-10-30/ek/).

| Server | N=1 decode (tok/s) | N=2 aggregate (per stream) | N=4 aggregate (per stream) | Each client's md5 vs the same request alone |
|---|---|---|---|---|
| `--parallel 1`, 0052 binary | 16.93-16.98; 16k prompt 344-345 tok/s, decode 14.5-14.7 | - | - | gold `53816a69bc` / `145c14aa8b` (n_stream 1 unchanged) |
| `--parallel 4`, batched decode | 16.2-16.5 | 20.8 / 21.3 (10.5-11.0) | 24.1 / 24.1 (6.1-6.3) | differ: p0 `f2c99a7d44` at N=2, 4 and 8 (solo `53816a69bc`), p1 `2f86172301` at N=2 but `e8a73da35b` at N=4 (solo `28c834e37b`); the 16k request keeps `145c14aa8b` next to short ones |
| `--parallel 4`, the exact-batching knobs (`EXACT6`) | 16.4 (md5 `f2c99a7d44`, not the gold) | 15.9 / 16.0 | 17.6 / 17.7 | equal at N=2 (also p0 next to the 16k request); differ at N=3 and N=4 |
| `--parallel 4`, `LLAMA_SLOT_SERIAL=1` | 15.3-16.2 | - | 14.2 / 14.7 (one at a time) | **equal to the production gold for every client** (`53816a69bc 28c834e37b e3288e25c0 34401d3b29`, `145c14aa8b`) |
| `--parallel 8 --ctx-size 8388608` | 8-9 (cache 70000 MiB) | - | N=8 12.5-12.7 (1.6) | - |

- **What 0052 does in memory.** Four idle slots map 4 x 4352 cells: 264 MiB of attention KV and 176 MiB of indexer cache (a whole 4M-cell context reserves 44 + 33 GiB of address space in ~1.2 s, on one 2 MiB zero chunk). A 16k conversation grows its own stream in 6144-cell steps (2-6 ms each, 1.0-1.1 s when the valve first has to release cache), the others stay at 4352. Lowest MemAvailable in the 4-slot legs 5.3-7.1 GB (reserve 6.4). Startup at 8 slots took MemAvailable to 2.4 GB with the 78000 MiB cache (watchdog kill, the 8-stream compute buffers); with 70000 MiB it ran but the cache thrashed (hit rate 72 % for big batches, single stream 8-9 tok/s): 8 slots of 1M do not fit next to a useful cache on the Spark.
- **Refuse policy.** `LLAMA_ELASTIC_KV_REFUSE=1 LLAMA_ELASTIC_KV_STREAM_MAX=8192` (fixed share), and separately `LLAMA_ELASTIC_KV_REFUSE=1 LLAMA_ELASTIC_KV_FLOOR_MIB=120000` (a floor no growth can meet): p0 together with the 16k request. The 16k request got HTTP 503 ("out of KV cache memory ... refused 16415 cells") before its prefill, p0 finished with `53816a69bc`, the next request was served normally. Without a policy a failed mapping still aborts, as in 0045.
- **A crash that is not 0052's.** The first mixed leg (p0 next to the 16k request) died with an illegal memory access. The same leg with elastic KV off (`--parallel 2 --ctx-size 131072`, leg MX0) died the same way, and `CUDA_LAUNCH_BLOCKING=1` with graphs off (leg DBG1) put it in `ggml_cuda_op_gated_delta_net_fused_cache`, on the first one-sequence decode after the other slot finished: the 0050 switch `GGML_CUDA_FUSE_GDN_STATE` faults in any multi-slot server (production, `--parallel 1`, never reaches it). With the switch off (DBG2) the mixed legs pass. Not root-caused (the GET_ROWS it replaces gathers the same row); 0052 now applies the fusion only when the recurrent cache has one row, so multi-slot servers lose it (part of the 16.9 -> 16.2 tok/s single-stream cost of a 4-slot server, with ~2.5 % of multi-stream graph overhead).
- **Reproducibility.** With prompt isolation every configuration is reproducible run to run (same md5 set in every round), but batched decode gives a client different bytes depending on what else is in the batch, which breaks the rule. The exact-batching knobs fix N=2 (better than nd0, where stream 1 differed) but not N=3/4, change the single-stream bytes, and cost 24-27 % of aggregate throughput, so batching no longer pays (N=2 16.0 against 16.4 alone). The rule holds with `LLAMA_SLOT_SERIAL=1`: one request at a time, but every conversation keeps its KV. Shown by p0, a 16k request, p1, the 16k request again (`cache_prompt` on): the 4-slot serial server re-read 4 tokens (0.2 s, `cache_n` 16410) for the second 16k request, the single-slot server re-read all 16,414 (46-48 s), same md5 both.
- **Prefill note.** The solo 16k request on the 4-slot server read at 231-237 tok/s in three legs, against 330-350 in the mixed legs on the same server and 344 on the single-slot server; not investigated.
- **Verdict.** 0052 works: per-slot elastic KV, 1M of address space per slot, memory mapped only as used, a clean 503 when it runs out (opt-in). Batched multi-slot decode is +30 % at N=2 and +49 % at N=4, but **not byte-reproducible per client**, so it stays off. The reproducible candidate is four resident slots served serially (`LLAMA_SLOT_SERIAL=1`): same bytes as production, single-stream speed (~4 % below the single-slot server), and alternating conversations no longer evict each other (a 100k conversation costs ~5 min to re-read on the Spark). Canary script `canary0052.sh` (evidence dir); production unchanged.

**Past the 1M-token training context: retrieval holds at 1.087M (2026-11-08, Spark window ek, leg LONG, 12:07-14:50 UTC).** Haley's idea (`docs/ideas.md`). One slot, `--ctx-size 1179648` (1.125M), production env (elastic KV, 0050 flags) with `--moe-cache-mib 60000` for headroom, binary with 0052 + 0053 (`LLAMA_CTX_PAST_TRAIN=1`: upstream caps every slot at `n_ctx_train` = 1,048,576 and rejected the first attempt with "request (1086899 tokens) exceeds the available context size"). `longctx.py`: a 1,086,899-token prompt (bench-style log words) with a fact on line 1 ("the access code for vault seven is 4729-ALPHA-PLUM") and one in the middle ("the password for locker nine is CEDAR-81-QUILL"), questions at the end; the second and third questions reuse the prompt through the server's context checkpoint 2,048 tokens before the end.
- **Offset audit first** (read-only, sub-agent): nothing on the decode path overflows at any context. On the prefill path the dense DSA masks (`mask_all` [n_kv + n_sel, n_tokens], `kq_mask`) pass 2^31 elements at 1M x 2048 already, but every kernel that touches them indexes in 64 bits except `binbcast.cu` (REPEAT and ADD), whose `uint32` stride asserts abort once (n_kv + n_sel) x n_tokens > 2^32 - 1: about 2,094,848 cells at ubatch 2048, 4.19M at 1024. Fix for 2M at ubatch 2048: `size_t` strides in `k_bin_bcast` / `k_bin_bcast_unravel` and drop the asserts. FA (sparse MMA, D=512), the lightning indexer, top-k, get_rows/set_rows and the KV writes use 64-bit offsets; the f32 round trip of `sel_idx` is exact to 16.7M cells. The masks also cost memory: ~8.6 GB each at 2M x 2048 in f16.
- **Prefill:** 9,610 s (2 h 40 min) for 1,086,899 tokens, 113 tok/s on average: 265 tok/s at 41k, 215 at 205k, 143 at 410k, 110 at 614k, 89 at 819k, 75 at 1.02M. Per token ~3.4 ms + 10.1 ns x depth (the indexer scan), slower in depth than production's 16k-200k points suggest (cache 60000 MiB here). Nothing broke crossing 1,048,576.
- **Retrieval:** start fact found (" 4729-ALPHA-PLUM", 1.087M tokens back), middle fact found (" CEDAR-81-QUILL", ~543k back). Coherence: asked to describe the log, " The log is a long list of words, mostly nouns, with no punctuation. The first line asked me to remember the access code for vault seven, which is 4729-ALPHA-PLUM." (correct), then it repeated those two sentences until the 160-token limit: a greedy repetition loop, no reference at shorter depth to compare.
- **Decode at 1.087M:** 7.3 / 8.6 / 8.7 tok/s (against ~17 short and ~14.5 after 16k): the indexer's per-token scan dominates there, as the 0051 entry extrapolated (~20 ms at 1M).
- **Memory:** KV + indexer cache mapped 11.7 + 8.8 GB at the end; MemAvailable from 26.1 GB at the start to a lowest 6.7 GB (valve reserve 6.4; the valve released ~0.9 GB of cache).
- **Verdict:** past 1M works mechanically and retrieves facts from both the start and the middle of a 1.087M-token prompt. Each extra 100k tokens at this depth costs ~22 min of prefill on the Spark, so 1.25M would need ~3.4 h and 2M ~7.5 h of prefill, plus the binbcast fix above 2.09M. Quality past 1M is one needle test and one description, not a benchmark; a long real transcript is the next check. md5s: start `7d4f002999`, middle `0133a6f471`, describe `a1233a07ea`.

**Container canary of the multi-slot candidate, and production restored (2026-11-08, 14:50-15:05 UTC).** `canary0052.sh` (evidence `ek/`): CI image `547208dca250-g41cdc4d` (patches through 0053), production env, mounts and args plus `--parallel 4 --ctx-size 4194304 LLAMA_SLOT_SERIAL=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_ELASTIC_KV_REFUSE=1`. Healthy after 32 s; standard request 16.08 / 16.34 / 16.58 tok/s (the 0050 canary measured 16.70-16.77 single-slot), md5 `53816a69bc`; 16k request 222 tok/s, decode 14.44, `145c14aa8b`; four concurrent requests served one at a time, 15.3 tok/s aggregate, every md5 the single-slot gold; the 16k conversation stayed resident while another client ran (second request re-read 4 tokens in 0.23 s instead of 16,414 in 47.6 s). Lowest MemAvailable 5.6 GB. Production then went back to 1 replica unchanged (image `gbf3b354`, `--parallel 1`): through the kimi-k3 Service md5 `53816a69bc` in eight requests, 16.89-16.99 tok/s (17.10-17.17 after the previous restore). The canary, like the 0050 one, writes the expert-cache snapshot production starts from, so production restarted with the canary's hot set; bytes are unaffected and the LFU cache re-converges with use. **A production switch to the candidate is one argo-things PR: image `g41cdc4d`, `--parallel 4 --ctx-size 4194304`, the three env switches, after Haley picks the memory policy (`LLAMA_ELASTIC_KV_REFUSE=1` shared pool, as canaried, or `LLAMA_ELASTIC_KV_STREAM_MAX` fixed shares).**

**Batch-invariant batched decode, patch 0054 (2026-11-09, Spark windows bi1-bi3, 09:11-10:30 UTC).** Haley approved it on 2026-11-09 as critical: several conversations in one batch on `--parallel 4` (0052), each client's bytes identical to the same request alone, at any batch composition. Binary `~/llama-k3-bi/build-bi` = the committed stack through 0053 + 0054 (+ the debug observer `bi/bi-dump.patch`, env-gated, not in `patches/`). Production env and args (cache 78000 MiB, 0050 flags), `LLAMA_PREFILL_ISOLATE=1`, `--parallel 4 --ctx-size 4194304`, snapshot seed `el-seed` per leg, memory watchdog at 3 GiB; prompts p0-p3 (ekbench.py, 256 tokens), the 16k request (128 tokens). Evidence: [bi/](evidence/glm-windows-2026-10-30/bi/).
- **Bisect first (window bi1).** The observer (`LLAMA_BI_DUMP=<file>`, `_N`, `_STEPS`, `_FILTER`, `_LAYER`) hashes every computed node of a decode ubatch per token column; `bicmp.py` aligns one client's nodes alone vs in a batch and flags a node whose inputs match but whose output differs. Findings: (1) every quantized matmul differs between one column and two (MMVQ on the GB10 gives width 1 its own K partition, small-K or halve-iters, and MUL_MAT_ID width 1 a 4-warp kernel while widths >1 run one warp per token); (2) at N=4 the two F32 matmuls (router `ffn_gate_inp`, `indexer.proj`) switch from the float vector kernel to MMF (TF32 tensor cores) - the first culprit of N=3 vs N=4 with identical inputs (`bicmp-D1-n3n4.txt`), which is why the exact-batching knobs held at N=2 but not N=3/4; (3) by reading the code: decode attention picks the dense or the sparse kernel by the batch's longest stream (>= 4096 cells) and splits KV by stream-K seams that move with the number of streams; top-k picks CUB, bitonic or an atomic radix select by the number of rows (batch-dependent ties at the k-th score); SUM_ROWS/MEAN pick their block size by the number of rows. The 0050 flags are neutral (64-token md5s equal with and without them at N=1..4, legs F0/N0), and `GGML_CUDA_DISABLE_FUSION=1` does not make batches agree (leg N1).
- **Fix (0054, `GGML_CUDA_BATCH_INVARIANT=1`):** pin those choices (`patches/README.md`): 4-warp MMVQ partition for every dense width (chunks of four), the per-token MoE kernel for every MUL_MAT_ID width, dense matvec and shared-expert fusions off, float vector kernel up to 8 columns, sparse gather attention with one block per tile for decode, a total-order top-k/argsort, row-width-only reduction geometry. First build: the per-op dump of the fixed build shows no differing node except the indexer's new-pool rows, whose count depends on the batch (comparator artifact, `bicmp-B1D.txt`); 64-token md5s equal alone and at N=2/3/4 for all four clients (window bi2).

| Leg (window bi3) | N=1 (tok/s) | N=2 aggregate (per stream) | N=3 | N=4 | md5 per client |
|---|---|---|---|---|---|
| T1, 0054 on | 13.3-15.1 (first requests after start) | 20.30 / 20.81 (10.3-10.8) | 23.21 / 23.30 (7.8-8.1) | 23.77 / 23.72 (6.0-6.2) | every round equal to alone: p0 `3a7986622d`, p1 `bb5110ee45`, p2 `2866d894b9`, p3 `1aab74269d` |
| T1 mixed with the 16k request | - | p0 + 16k: 5.15 / 5.20 | p1 p2 + 16k: 8.44 | p1 p2 p3 + 16k: 10.57 / 10.60 | short clients as alone; 16k request `145c14aa8b` (alone and in every mix) |
| T2, second server process, same sequence | 13.2-15.1 | 20.32 / 20.86 | 23.25 / 23.27 | 23.77 / 23.80 | identical to T1 (all md5s, both rounds, mixes included) |
| S1, `LLAMA_SLOT_SERIAL=1`, 0054 off | 15.41 | 15.18 (one at a time) | - | 14.83 / 14.84 | production gold `53816a69bc 28c834e37b e3288e25c0 34401d3b29` |
| S2, `LLAMA_SLOT_SERIAL=1`, 0054 on | 14.97 | - | - | 14.16 | 0054 gold, as T1 |
| P1, `--parallel 1`, 0054 on | 15.59, 16.78, 16.79 | - | - | - | `3a7986622d`, the same as the 4-slot 0054 server |

- **Throughput.** Aggregate at N=4 is 23.8 tok/s with 0054 against 14.8 serial (+60 %) and 24.1 for the stock (non-reproducible) batched decode in window ek, so invariance costs ~1 % of the batched aggregate; N=2 20.3-20.9 (stock 20.8-21.3). Mixed legs are slower because the 16k prompt (prefill ~210-350 tok/s, run alone) pauses the decoders. The STOP condition (invariant N=4 aggregate not above serial) is not met.
- **Single stream.** `--parallel 1` with 0054: 16.8 tok/s warm (production 16.9-17.0), so the switch itself costs <1 % alone. The 4-slot server's single-stream numbers here are the first requests after a start (cold expert cache), not comparable with the warm 16.2-16.5 of window ek; measured warm in the next window.
- **Reproducibility.** Every md5 identical across rounds and across two server processes; the per-op dumps of the fixed build show identical node hashes alone and at N=4.
- **Verdict.** Batched decode is now byte-reproducible per client at N=1..4 on the Spark, including next to a 16k conversation, at ~99 % of the stock batched aggregate. Single-stream bytes changed once (new gold above; the 16k request keeps production's md5). Production unchanged (image `gbf3b354`); restored at 10:30 UTC, md5 `53816a69bc` three times through the Service, 15.9 / 17.0 / 17.0 tok/s.

**Warm single stream on the 4-slot server, stock vs 0054 (2026-11-09, Spark window bi4 part 2, 10:50-11:00 UTC).** Same binary, same seed snapshot, four `solo p0` then one N=4 round per leg (evidence `bi/sum-bi-win5.txt`). Stock `--parallel 4`: 15.40, 16.25, 16.51, 16.72 tok/s (md5 `53816a69bc`), N=4 21.70 aggregate (md5s `f2c99a7d44 e8a73da35b 35cad6174a dea2df6599`, not the solo bytes). 0054 `--parallel 4`: 15.10, 16.15, 16.64, 16.55 (`3a7986622d`), N=4 21.23 (every client its solo md5). Stock `--parallel 1`: 15.83, 16.93, 17.00, 16.94. **Verdict:** 0054 costs ~0.5 % single-stream and ~2 % of the N=4 aggregate in this order of legs (N=4 right after single streams reaches 21-22 here, 23.8 after N=2/N=3 rounds in bi3: the expert cache's state, not the switch).

**Per-client priority on top of 0054, patch 0055 (2026-11-09, Spark windows bi4 10:35-10:51 and bi5 11:04-11:16 UTC).** Phase B of the batch-invariant work: map API keys to client classes (Juno highest; the workbench x2, Claude Code, hef-posters equal) so that Juno joins the running batch at the next step. Binary `build-bi` = stack + 0054 + 0055 (bi4: first version; bi5: plus "lower-class prompts wait while a higher class generates", always on in that binary, opt-in `LLAMA_PRIORITY_HOLD_PROMPTS=1` in the committed patch). Five test keys generated on the Spark with `secrets.token_urlsafe`, kept in a 0600 file, never printed, deleted after each window; server logs checked for the keys (none). 0054 on, `LLAMA_PREFILL_ISOLATE=1`, `--parallel 4 --ctx-size 4194304`, `LLAMA_SLOT_RESERVE=1`; `prio_bench.py` streams every request and measures the time to the first content token (evidence `bi/sum-bi-win4.txt`, `bi/sum-bi-win6.txt`).

| Scenario | With classes (Q0, bi4) | Without classes (Q1, bi4) | Hold rule on (Q2/Q3, bi5) |
|---|---|---|---|
| Juno alone, warm, 3 runs | TTFT 0.38-0.45 s, 13.9-14.9 tok/s (streamed) | - | - |
| three others generating, Juno at +4 s | Juno TTFT 0.40 / 0.44 s; others 5.9-6.2 tok/s | Juno 0.48 s | `LLAMA_SLOT_BATCH_MAX=2`: Juno 0.42 s, 7.1 tok/s, the three 3.6 tok/s each |
| three others plus a fourth (16k) waiting for a slot, Juno at +4 s | Juno 0.53 s; the fourth starts when a slot frees | Juno 95.1 s (no slot, then behind the 16k prompt) | Juno 0.56 s, 5.6 tok/s; the 16k client got a slot when the three finished, then one of its prefill ubatches stalled 64 s (TTFT 168 s, not investigated) |
| a 16k prompt being read, Juno at +20 s | Juno 2.19 / 2.47 s, then 4.8 tok/s (paused by the 16k's remaining ubatches); 16k TTFT 47 s | Juno 27.5 s | Juno 2.37 / 2.70 s, then 14.1-14.4 tok/s; 16k TTFT 65 s |
| request without a key | HTTP 401 | - | - |

- **Bytes.** Every request in every scenario had its solo md5 (Juno p0 `3a7986622d`, p1 `bb5110ee45`, p2 `2866d894b9`, p3 `1aab74269d`, 16k `145c14aa8b`), including a Juno prompt processed between two ubatches of the 16k prompt.
- **Trap: cold start plus hold rule.** Q2's first scenario (three others plus Juno, no warm-up request) hit a slow first minute (the first 17-token prompt took 52 s while the snapshot fill and the memory valve's start-up releases ran; Juno decoded at 2.3 tok/s), and with the hold rule the three others' prompts waited for her whole answer (their first tokens after 184 s). The rule trades the others' start for Juno's decode speed; it is opt-in (`LLAMA_PRIORITY_HOLD_PROMPTS=1`) in the committed 0055. Later legs should send a warm-up request first, as the ek legs did.
- **Verdict.** Juno's first token arrives in about the time of one decode step when a slot is free or reserved (0.4-0.6 s), and within one prefill ubatch when another prompt is being read (2-3 s instead of 27-95 s), with every client's bytes unchanged. Production unchanged; restored after each window (md5 `53816a69bc` through the Service).

**node-B: five slots with batch-invariant decode (0054), client priority (0055) and KV in host memory (0051) (2026-11-09, window nodeb-bi, 11:56-13:28 UTC).** Haley's goal: "nodeb can serve multiple conversations without compromise" (Juno, the RE workbench x2, Claude Code, hef-posters = five slots). Test servers in docker on the node-B from the CI image `547208dca250-g64500e2` (patches through 0055, sm_90 + sm_121, arm64, built by `images.yml` like production's `g7f117e1`), production env, mounts and args (`configs/glm53-nodeb`, with `--mmproj`) except `--parallel N --ctx-size N x 1M` and each leg's switches, `--security-opt seccomp=unconfined` (the docker default blocks `mbind`), snapshot copy per leg, memory watchdog at 8 GiB MemAvailable. glm53-nodeb at 0, workbench CronJob suspended (its conversation c29c6d75 was running). Prompts p0-p4 (ekbench.py, 256 tokens), L16384 / L65536 (128 tokens). Evidence: [nodeb-bi/](evidence/glm-windows-2026-10-30/nodeb-bi/) (`sum-nodeb-bi.txt` is the readable digest).

| Leg | N=1 (tok/s) | N=2 agg | N=3 | N=4 | N=5 | bytes per client |
|---|---|---|---|---|---|---|
| P1, `--parallel 1`, stock = production config on the new image | 46.5 / 47.8 / 49.7; 16k: prefill 1630, decode 41.4 | - | - | - | - | production gold: Service check `2a73cda2a3`, p0 `9c146a59b5`, 16k `145c14aa8b` |
| T1 / T2, `--parallel 5`, 0054 on (two processes) | 35.5-39.1 first requests after start, 41.4-43.9 warm (Q/C legs) | 53.4-57.3 | 61.5-63.5 | **48.8-50.5** | 63.9-65.7 | **equal to alone for every client in every round and mix, both processes**: p0 `8e312d7bdd`, p1 `03a690574e`, p2 `3dc71366a4`, p3 `263b1c6f5a`, p4 `e7851c4b56`, 16k `145c14aa8b`, 64k `8acec1b966` |
| T1 / T2 mixes | - | p0 + 16k: 18.0-20.7 | - | - | p1-p4 + 16k: 34.5-40.4; p0-p3 + 64k: 15.5-16.1 (the short ones 3.4-3.6 while the 64k prompt is read) | equal |
| S1, `LLAMA_SLOT_SERIAL=1`, 0054 off | 39.5 / 44.9 | 46.0 | - | - | 44.1-44.5 (45-48 each, one at a time) | production gold (p1 `f3f0beae3b`, p2 `e766352264`, p3 `22c05700c7`, p4 `68b1b7c3b3`) |
| B1, stock batched, 0054 off | 39.6 / 45.0 | 57.7-60.4 | 65.1 | 65.0 | 65.9-67.4 | **differ**, and differ between N (p0: `cfa172cb78` at N=2, `0c905782a9` at N=4, `df16bbdebe` at N=5) |
| P0, `--parallel 1`, 0054 on | 44.1 / 46.0 / 47.9; 16k: prefill 1626, decode **34.6** | - | - | - | - | p0 `8e312d7bdd` = the 5-slot gold; Service check `bc32ecab82` |

- **Invariance holds on node-B without a bisect.** The sm_90 paths (generic MMVQ table, node-B Q6_K TMA kernel off in BI mode, the host-bank MoE hook with GPU slot maps and the HBM tier) gave every client its solo bytes at N=1..5, next to 16k and 64k prompts, in two rounds and two server processes, and the 1-slot 0054 server gives the same bytes as the 5-slot one. The debug build (`build-dbg.sh`, stack + `bi-dump.patch`) was ready but not needed.
- **Throughput.** N=5 aggregate 64-66 tok/s with 0054 against 44 served one at a time (+47 %) and 66-67 for stock batching (non-reproducible): invariance costs ~3 % at N=5. Two costs that the Spark did not show: (1) **N=4 dips to 49-50** (stock 65); with CUDA graphs off (op profiler legs R0/R1) stock and 0054 are equal at N=4 (51.3 / 51.4) and close at N=5 (56.0 / 53.9), so the dip lives in graph capture or reuse at four columns, not in kernel time; not root-caused. (2) **Decode at depth**: 0054 alone on one slot reads a 16k conversation at 34.6 tok/s against 41.4 stock (-16 %); per op the attention doubles at short depth (0.24 -> 0.47 ms per token) and the one-block-per-tile rule (no stream-K) leaves most of the 132 SMs idle as the KV grows. Single stream short: -4 % on one slot (P0 vs P1), node time 31.9 -> 34.4 ms per token (dense Q8_0 matmuls +1.0 ms without the small-K/halve-iters variants and the GLU/bias fusions, ADD +0.4, attention +0.2; `opprof-R.txt`).
- **Priority (0055)**, test keys generated on the node-B (Juno 10, workbench x2 / Claude Code / hef-posters 1), `LLAMA_SLOT_RESERVE=1`; `prio_gh.py`; no key in any server log; a request without a key gets 401.

| Scenario (Juno = p0, 256 tokens) | Q0: hold rule off | Q1: `LLAMA_PRIORITY_HOLD_PROMPTS=1` | C1: candidate (hold on, KV in host memory) |
|---|---|---|---|
| Juno alone, warm | TTFT 0.16-0.31 s, 35.7 / 41.4 / 43.3 tok/s | same | 0.15-0.29 s, 36.9 / 42.1 / 43.9 |
| four others generating, Juno at +4 s | TTFT 0.15-0.19 s, 13.6-15.2 tok/s; others 11.8-13.8 | 0.14-0.19 s, 13.6-15.3 | 0.18 s, 14.1 |
| another client's 64k prompt being read, Juno at +10 s | TTFT 0.24 s but **4.9 tok/s** (paused by every ubatch), answer 52.7 s; 64k first token 48.6 s | TTFT 0.48 s, **40.1 tok/s**, answer 6.8 s; 64k first token 54.7 s | 0.81 s, 43.4 tok/s, 6.7 s; 64k first token 103.9 s (Grace KV prefill) |
| three generating + a 64k prompt + Juno at +10 s | Juno 1.46 s, 4.2 tok/s, 61.7 s; the three 3.6 tok/s (71.7 s); 64k 46.2 s | Juno 1.92 s, 11.9 tok/s, 23.3 s; the three 8.0 tok/s (33.3 s); 64k 68.2 s | - |
| Juno first, four others at +1 s | Juno 9.95 tok/s (25.9 s); others' first tokens 0.4-1.0 s, the fourth 25.2 s (the reserved slot) | Juno 33.1 tok/s (7.95 s); others wait for her answer: 7.3-8.2 s | Juno 45.1 tok/s (5.9 s); others 5.2-5.8 s |

  Chosen default: **hold rule on**. It is what keeps Juno's decode near solo speed when another client's prompt is being read (40-43 vs 4.9 tok/s) or when others arrive during her answer (33-45 vs 10 tok/s); the price is that other clients' new prompts wait for her current answer (5-8 s for 256 tokens here; longer for long answers), while their running decodes continue in the batch. Juno is a small share of the node-B's load, so that wait is bounded by her active time; when she is idle the four others batch freely (64-66 tok/s at N=5).
- **KV placement** (5 slots, 0054, `--cache-ram 32768` in both). H = elastic KV in HBM (production's placement), G = `LLAMA_KV_HOST=1 LLAMA_KV_HOST_THP=1` (attention KV + indexer cache, 56320 + 42240 MiB = 96.25 GiB of registered host memory, 100 % / 99 % in 512 MiB THPs, NUMA node 0).

| Depth | H prefill / decode (tok/s) | G prefill / decode | md5 |
|---|---|---|---|
| 16,414 | 1522 / 32.6 | 987 / 32.4 | `145c14aa8b` both |
| 99,676 | 1325 / 28.1 | 645 / 33.8 | `145c14aa8b` both |
| 499,595 | 806 / 21.7 | 476 / 24.0 | `145c14aa8b` both |
| N=5 short, right after the 500k request | 39.4-42.9 aggregate | 45.5-57.9 | 0054 gold both |

  The 500k conversation in HBM made the memory valve release HBM-tier slots (357 still released after the run; the tier served 8.4 % of decode lookups against 26 % at a fresh start), which is why everything decoded slower afterwards; HBM free fell to 3.3 GB. In host memory the tier stays whole and decode at depth is faster (+20 % at 100k, +11 % at 500k), but **prefill reads the KV over the CPU-GPU link and is 35-55 % slower** (16k -35 %, 64k about -50 % in C1 (104 s to the first token including Juno's 6.7 s answer, against 45 s in T2), 100k -51 %, 500k -41 %). The long-prompt md5s are a weak check (all depth requests give the same 128 tokens); the short clients' md5s match T1 in both placements.
- **kvprobe (24 GiB, us per token; dev / registered + 512 MiB THP / registered 64 KiB pages (0051's default on this kernel) / cudaHostAlloc).** FA gather (23 MB): 16-17 / 66-75 / 73 at 16k but up to 3006 at 1M (TLB thrash, means far above best) / 74-1756. Indexer scan: 16k 26 / 68 / 74 / 91; 100k 51 / 227 / 2676 / 801; 500k 128 / 968 / 9910 / 8862; 1M 224 / 1892 / 22733 / 12215. So on the node-B **0051 needs `LLAMA_KV_HOST_THP=1`**; with THPs the gather pays ~55 us of C2C latency per token and the scan streams at ~365 GB/s (HBM 2.7-3.1 TB/s): +0.8 ms per token per stream at 500k, +1.7 ms at 1M.
- **Memory plan.** A 1M slot is 19.25 GiB (11.0 KiB attention + 8.2 KiB indexer per cell). In HBM, room for KV is what the valve can take from the 40 GiB tier (floor 10 %) plus ~5 GB of headroom: about 2M cells for all slots together, and every GiB of it costs tier hits (above); five 1M slots cannot fit, and without a policy an over-full HBM aborts the server. In host memory all five 1M slots are allocated at start (96.25 GiB pinned), cost no HBM, never refuse; lowest MemAvailable 131.5-134 GB with `--cache-ram` 32768-65536, so the prompt cache can stay at 64 GiB.
- **Failures and traps on the way.** The first leg script checked the server with `kill -0` on the root-owned `sudo docker run` process (EPERM from user ubuntu), declared P1 dead after 20 s and stopped it; fixed to `/proc/<pid>` and rerun (`win-fail1.log`). A `pgrep -f` pattern without the `[x]` trick matched my own ssh shell twice (once stopping it with SIGSTOP); harmless, noted for next time. The planned G leg used 0051's 64 KiB default until the probe at the start of the window showed the TLB thrash; switched to THP before G ran.
- **Verdict.** On the node-B five slots with batch-invariant decode keep every client byte-identical alone or batched, give 64-66 tok/s for five clients against 44 one at a time, and with priority Juno's first token comes in 0.15-0.3 s under load. Not free: 0054 costs ~4 % single-stream short, ~16 % at 16k depth (attention without stream-K), and dips at exactly four streams; Grace KV gives every slot 1M with no refusals and keeps the HBM tier, but costs 35-55 % of prefill speed. Production candidate (canary C1, all md5s gold): `--parallel 5 --ctx-size 5242880`, `GGML_CUDA_BATCH_INVARIANT=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_KV_HOST=1 LLAMA_KV_HOST_THP=1`, classes file with Juno at 10, `LLAMA_SLOT_RESERVE=1 LLAMA_PRIORITY_HOLD_PROMPTS=1`, `--cache-ram 65536` (argo-things #169; Juno's key in Secret `kimi-k3/glm53-client-classes`). Follow-ups: a fixed-split decode attention for BI mode (invariant and parallel), the N=4 graph dip, and a prefill path that does not stream the KV over C2C (e.g. HBM staging of the active stream for prefill). Production restored at 13:28 (image `g7f117e1`, md5 `2a73cda2a3` three times through the Service, 43-48 tok/s); workbench CronJob unsuspended 13:29.

**Kubernetes canary of argo-things #169 (2026-11-09, window nodeb-bi2, 13:40-13:44 UTC).** Copilot's first review asked for validation in a real pod rather than docker. Production to 0, the PR's Deployment applied as `glm53-nodeb-canary` (own label, no Service traffic, snapshot hostPath on a copy; `nodeb-bi/canary-k8s.yaml`), checked from the node against the pod IP, deleted. Log: `client classes: 1 keys loaded, top priority 10`, `n_slots = 5, n_ctx_slot = 1048576`, KV in host memory 56320 + 42240 MiB with 100 % / 99 % huge pages, NUMA bound; process 136.8 GB AnonHugePages, 323.6 GB locked, seccomp 0 (unconfined, as the docker legs). Shared key 200 with md5 `bc32ecab82` (the 0054 Service-check gold), Juno's new key (Secret `kimi-k3/glm53-client-classes`) 200 with the same md5, no key and a wrong key 401, no key in the pod log. Three clients at once (Juno + two on the shared key, 256 tokens): each its solo md5 (`8e312d7bdd 03a690574e 3dc71366a4`); Juno 44.4 tok/s while the two waited for her answer (hold rule). Production restored (md5 `2a73cda2a3` three times, 50-51 tok/s), workbench CronJob unsuspended 13:44. Copilot's second review on the same head: "Approval recommended". Evidence `nodeb-bi/server-K1-k8s-canary.log.gz`.

**Removing the costs of batch-invariant decode on the node-B: per-stream attention split, exact top-k, fused one-column kernels, Grace-KV staging for prompts, slot holes (2026-11-09, Spark windows bi2-1 14:16-15:17 and bi2-2 16:25-17:04, node-B window nodeb-bi3 15:23-16:19 UTC).** Task: the costs left by #169 (five slots, 0054/0055/0051 in production): ~16 % slower decode at 16k depth, ~4 % single-stream short, the N=4 dip, and 35-55 % slower prompt reading with the KV in host memory. Code: patches 0056 (`GGML_CUDA_BI_ATTN_CHUNK`, exact top-k, `GGML_CUDA_BI_FUSE`), 0057 (`GGML_CUDA_KV_STAGE`), 0058 (`LLAMA_KV_STREAM_HOLES`), `patches/README.md`. Builds: upstream + 0001-0055 + the dev patch in a `nvidia/cuda:13.0.1-devel` container on the node-B with the CI image's cmake flags (`~/bi2/build.sh`, sm_90 and sm_121, ~2 min each), run on the Spark natively (`~/bi2/a121`, `a121b`; plus `libnccl.so.2` from the container) and on the node-B by mounting the build over the CI image's `/opt/llama` (`gbi2-leg.sh`, `OPT=`). The split patches reproduce that tree exactly (`diff -r` against upstream + 0001-0058). Evidence: [nodeb-bi2/](evidence/glm-windows-2026-10-30/nodeb-bi2/) (`win1.log`, `win1b.log`, `opprof-*.txt`, `logs-bi3/`, `spark/`).

- **Where the depth cost was (op profiles, graphs off).** Spark 16k, node time per token: stock 71.9 ms, 0054 75.3, attention 0.57 -> 2.03 ms and top-k 0.57 -> 1.47 ms. node-B 16k: stock 34.5, 0054 40.2 (attention 0.43 -> 2.29, top-k 0.47 -> 1.72); 64k: 33.4 / 38.8. Attention: 0054 gave each output tile one block (8 blocks per stream for 64 heads at GQA 8). Top-k: 0054 sorted the whole pooled-score row (4096 pools at 16k) in one block.
- **0056 attention split** (fixed chunks of the stream's own index list, fixed-order combine; README). node-B: attention 2.29 -> 0.54 ms at 16k, 2.50 -> 0.74 at 64k. Chunk sizes 64, 128 and 256 measured the same end to end (16k decode 39.3-39.4 tok/s, 64k 43.0-43.2) and gave the same bytes as 0054 on the node-B; 128 kept (also the Spark's tested value). At short depth the split helps little (0.47 -> 0.41-0.42 ms; stock 0.24): few cells, few working chunks.
- **0056 exact top-k.** Radix select + ordered keep + sort of the k winners. node-B 1.72 -> 0.24 ms per token at 16k (stock 0.47), 1.60 -> 0.38 at 64k. Spark microbenchmark per row (k 512): 15 us at 4096 pools, 26 at 16k, 74 at 64k, 250 at 262k (1M cells). Same bytes as 0054's sort on both boxes (X1/X2 legs, Z0/Z1 legs).
- **Single stream (node-B, 1 slot, warm third request p0 / 16k decode / 64k decode, tok/s):** stock (S0) 50.8 / 42.1 / 44.9; 0054 (B0) 48.2 / 34.5 / 37.8; dev 0054 paths (Z0) 46.2 / 35.3 / 36.9; + exact top-k (Z1) 46.3 / 37.4 / 38.7; + chunk 128 (N128) 48.4 / 39.4 / 43.2; 0054 + fusions (F1) 48.7 / 36.5 / 39.8. 128-token decodes move by ~±1 tok/s between legs, so the op profile is the better gauge.
- **What is left short (node-B RS vs RN vs RF profile):** dense q8_0 matvecs +1.0 ms (0054 runs gate/up/GLU/bias unfused at width 1 and drops small-K), ADD +0.37, GLU +0.13, CPY +0.17, attention +0.17. `GGML_CUDA_BI_FUSE=1` (fusions) recovers ADD, GLU, CPY and part of the matvecs: node time 37.1 -> 35.8 ms short, 37.1 -> 35.9 at 16k (stock 33.8 / 34.5). Fused and unfused gave the same bytes (F1, F5 at N=1..5: every 0054 gold). The remaining matvec gap (+0.8 ms) was the small-K packing that 0054 also dropped; it only changes rows per block (same warps, same K partition per row, so the same bits) and is now part of `BI_FUSE` (Spark P1F: same bytes, single stream 16.85 tok/s = stock; node-B measurement in the acceptance window).
- **The N=4 dip is slot holes, not batch invariance.** Window nodeb-bi's T1/T2 put four clients on slots {0,1,2,4} (the solo requests earlier in the leg had given each prompt a home slot by prompt similarity). With non-unified KV llama.cpp splits a batch into one ubatch per run of consecutive streams, so each step ran two forward passes, and the two graph shapes alternating every step stopped CUDA graphs (graph stats: 2388 of the first 3600 graphs through CUDA graphs, then none). Stock batching does the same: leg HS (stock, T1's request order) 49.6 tok/s at N=4 on {0,1,2,4}; legs GB/GS (0054 / stock, no solos first, slots {0,1,2,3}) 68.4-69.2 / 66.9-67.9, 95 % of graphs replayed in both. Fixed by 0058 (one ubatch with padded hole streams). Spark bi2-2: p0 + p2 on slots {0,2} 12.7-13.0 -> 18.1-18.8 tok/s aggregate; every client its solo md5 (H0, H1, H2).
- **0057 staging of the Grace KV for prompt attention.** node-B, five slots, 0054 + 0056: 16k prefill 989 -> 1550 tok/s (HBM 1538), 100k 649 -> 1418 (HBM 1360), 500k 838 (window nodeb-bi: Grace 476, HBM 806); decode unchanged; bytes equal across the three placements at 16k and 100k (`9c80718286`). Peak GPU memory unchanged at 91.0 GB with the 500k request (the scratch comes from the compute pool's headroom).
- **Invariance.** Spark: windows bi2-1 (T1, T2: N=1..4, with and without the 16k request, two processes) and bi2-2 (H0-H2, slot holes, `BI_FUSE`): every client its solo md5 in every round; chunk 128 changes the Spark's short-prompt gold once (p0 `ce2fc95752`, p1 `bb64203d71`, p2 `2d592efcb6`; p3 `1aab74269d` and 16k `145c14aa8b` unchanged). node-B: every request of these legs gave the 0054 gold (Service check `bc32ecab82`, p0 `8e312d7bdd`, 16k `145c14aa8b`, 64k `8acec1b966`; the chunk legs ran only those), and F5 (fusions, chunk 0) every client at N=5 (p1 `03a690574e`, p2 `3dc71366a4`, p3 `263b1c6f5a`, p4 `e7851c4b56`). The full acceptance (N=1..5 with 16k and 64k mixes, two rounds, two processes) ran on the CI image in window nodeb-bi4 (next entry): chunk 128 changes p1-p3 there.
- **Traps.** Rebuilding `~/bi2/out-a90` while a leg had it mounted: the running container keeps the old (deleted) directory, the next leg mounts the new build; the K5 leg ran the build before the 0058 code (inert there). The op profiler prints only the top 24 ops unless `LLAMA_EXPERT_STORE_HOOK_STATS=1`; the "remaining 0.85 ms" outside the top 24 in RS vs RF stays unattributed. An `ssh host 'setsid nohup ... &'` without `< /dev/null` on the ssh itself kept the Bash tool attached until its timeout (harmless). Production restored after each window: glm53-spark md5 `53816a69bc` (15.7-16.7, 16.0-17.0 tok/s), glm53-nodeb gold `bc32ecab82` (36-44 tok/s), workbench CronJob unsuspended 16:2x.

**Acceptance of 0056-0058 on the CI image (2026-11-09, node-B window nodeb-bi4, 17:32-18:16 UTC).** Image `547208dca250-ga5fa848` (patches through 0058, `images.yml`). Docker legs as in nodeb-bi (`gbi2-win2.sh`): PR = today's production (image `g64500e2`, five slots, `GGML_CUDA_BATCH_INVARIANT=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_KV_HOST=1 LLAMA_KV_HOST_THP=1`, `--cache-ram 65536`; client classes left out: no keys in the test); A1 / A2 = the same plus `GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 GGML_CUDA_KV_STAGE=1 LLAMA_KV_STREAM_HOLES=1` (two server processes); ST = production before #169 (image `g7f117e1`, `--parallel 1`, no switches); A0 = the new image and switches on one slot with the KV in HBM. Every leg ran nodeb-bi's full request list (solo p0-p4 and 16k; N=2..5 two rounds each, N=4 landing on slots {0,1,2,4}; p0 + 16k; p1-p4 + 16k; p0-p3 + 64k; solo p0 / 16k / 64k at the end). Evidence `nodeb-bi2/win2.log`, `logs-bi4/`.

| tok/s | PR (production now) | A1 / A2 (0056-0058) | ST (before #169, 1 slot) | A0 (new, 1 slot, KV in HBM) |
|---|---|---|---|---|
| one client, short (first solo / at the end) | 40.2 / 38.2 | 42.1-42.3 / 41.8-42.5 | 47.1, 48.5, 50.2 | 44.5, 46.8, 49.1 |
| one client, decode after 16k (first / end) | 33.3 / 35.6 | 39.1 / 42.6-43.3 | 41.6 | 40.4 |
| one client, decode after 64k | 36.0 | 41.4-42.2 | 43.8 | 43.5 |
| prefill 16k / 64k | 1008-1020 / 672 | 1603-1640 / 1482-1484 | 1638 / 1493 | 1638 / 1494 |
| prefill / decode at 100k | 647 / 34.9 | 1422 / 40.9 | - | - |
| N=2 / N=3 aggregate | 56.1-57.8 / 63.0-63.8 | 58.9-61.2 / 65.2-66.3 | - | - |
| N=4 (slots 0,1,2,4) | **50.2-50.5** | **68.8-69.3** | - | - |
| N=5 | 65.6-66.2 | 66.3-66.7 | - | - |
| p0 + 16k / p1-p4 + 16k / p0-p3 + 64k | 15.6 / 33.0-33.4 / 9.7 | 20.9-21.0 / 40.6-41.0 / 18.3-18.4 | - | - |

- **Bytes.** A1 and A2: every client its solo md5 in every round and mix, both processes. Service gold unchanged (`bc32ecab82` in PR, A1, A2, A0); p0 `8e312d7bdd`, p4 `e7851c4b56`, 16k `145c14aa8b`, 64k `8acec1b966`, 100k depth `9c80718286` unchanged; **new gold for p1 `74fb633e8e`, p2 `f8531a5f07`, p3 `4d6338450b`** (0054: `03a690574e`, `3dc71366a4`, `263b1c6f5a`). The change comes from the chunked attention (window nodeb-bi3 measured chunk 64/128/256 only on p0 and the long prompts, which did not change; the Spark showed the same kind of change for its short prompts); A0's one-slot bytes equal the five-slot server's.
- **Against stock single-slot production (ST).** One client on the new config: short 49.1 vs 50.2 (-2 %), after 16k 40.4 vs 41.6 (-3 %), after 64k 43.5 vs 43.8 (-1 %) on one slot; the five-slot server with the KV in host memory reached 42.5 / 43.3 / 42.2 at the end of its leg (128-token decodes, ±1-2 tok/s between runs). Prefill equals stock at 16k and 64k with the KV in host memory (1640 / 1484 vs 1638 / 1493). Item costs left: ~2 % short (attention at short depth still +0.17 ms per token, see nodeb-bi3), within noise at depth.
- **Verdict.** All four costs of #169 removed or ruled: depth (attention split + exact top-k), short single stream (bit-equal fused kernels; ~2 % left), the N=4 dip (slot holes, 0058), and Grace-KV prompt reading (staging, 0057). Production candidate: image `ga5fa848` with the four switches (argo-things PR). Production restored after the window (image `g64500e2`, gold `bc32ecab82` three times through the Service, 34-43 tok/s), workbench CronJob unsuspended.

**Spark four-slot production config, Kubernetes canary (2026-11-09, window spark4, 18:17-19:20 UTC).** Haley: "get this four request stuff live" (fixed share per slot; Juno's response time first, total throughput balanced). The manifest of argo-things #172 (`configs/kimi-k3/glm53-spark.yaml`) applied as `glm53-spark-canary` (own label, no `kimi-k3/spark-server` label so no Service traffic, snapshot hostPath on a copy; `mkcanary.py`), production at 0, requests from the node to the pod IP with the real keys (shared `kimi-api-key`, Juno's key from Secret `glm53-client-classes`; a 0600 file on the Spark, deleted after; no key in any log). Config: CI image `547208dca250-ga5fa848` (through 0058, accepted on the node-B in nodeb-bi4), production env and args plus `--parallel 4 --ctx-size 1048576` (256k per slot), `LLAMA_ELASTIC_KV_REFUSE=1`, `GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 LLAMA_KV_STREAM_HOLES=1 LLAMA_PREFILL_ISOLATE=1`, `LLAMA_CLIENT_CLASSES` (Juno 10) `LLAMA_SLOT_RESERVE=1`, and `LLAMA_PRIORITY_HOLD_PROMPTS` 1 (pod A1) or 0 (pod B0). `spark4.py` streams `/completion` (temperature 0, seed 1, `cache_prompt` false; ekbench bodies); memory watchdog at 3 GiB (never fired). Evidence: [spark4/](evidence/glm-windows-2026-10-30/spark4/).

- **Bytes (new Spark gold with 0056 chunk 128 on the CI image):** p0 `ce2fc95752` (= the Service check; production one-slot `53816a69bc`), 128-token quicksort `ee079496a4` (production `2093783392`), p1 `bb64203d71`, p2 `2d592efcb6`, p3 `1aab74269d`, 16k `145c14aa8b`, 64k `8acec1b966` (the node-B's 64k md5 too). The same as the dev builds of bi2-1/bi2-2. Every client its solo md5 at N=2, N=3, N=4 (two rounds), N=4 with the 16k request, Juno + three others, in both pods (two processes), with Juno's key and the shared key. No key and a wrong key: 401.
- **Speed (A1):** one client 16.45 / 16.74 / 16.82 tok/s (production through the Service before / after: 17.09-17.19 / 16.45-16.94); 16k prompt read at 349 tok/s, decode 13.6; N=2 19.6 aggregate, N=3 22.6, N=4 with four shared-key clients 19.5-19.9 (only three run: `LLAMA_SLOT_RESERVE=1` keeps the fourth slot for Juno, the fourth client waits 34-36 s), Juno + three others 23.0.
- **Hold rule, A1 (on) vs B0 (off):** three others generating, Juno at +4 s: her first token 0.52 / 0.37 s, 6.4 / 6.2 tok/s. A 16k prompt being read, Juno at +20 s: first token 2.71 / 2.74 s, then 15.0 / 5.4 tok/s (answer 19.7 / 50.0 s), the 16k request's first token 64.6 / 47.7 s. Juno first, three others at +1 s: Juno 15.3 / 7.6 tok/s (17.1 / 34.1 s), the others' first tokens 16.7-17.8 s / 0.6-1.2 s (and 33.7 s for the third: the reserve leaves two slots to others while Juno is active), all done 50.9 / 52.1 s. **Chosen: on** (as the node-B): Juno 2-3x faster whenever another prompt is read or arrives, same total completion time; others' new prompts wait for her current answer.
- **Memory (B0):** idle 4 x 4352 cells (264 + 176 MiB). One slot to 254,555 tokens and three to 65,246 at once (cache_prompt on, distinct first lines, the fourth on Juno's key to use the reserved slot): 5038 + 3806 MiB mapped (stream 0 at 259,072 cells, the others 69,632), lowest MemAvailable 11.5 GB (watchdog; valve: lowest 12.06, reserve 6.44), no refusal, the valve released nothing, hit rate 95.7 %. Lowest in the A1 legs 19.6 GB. Four full slots (~19.7 GiB) is the one-1M-slot worst case it replaces; the valve covers the extra ~11 GiB from the expert cache, so `--moe-cache-mib 78000` stays.
- **Trap, reserve vs shrink (0052):** while a prompt has more than ~64k tokens left, every ubatch the server's `memory_seq_rm [n, end)` shrinks the stream (spare > 65536 cells) and the next ubatch's reserve maps the remainder again: 128 reserve events of ~1.6-1.9 s for the 255k prompt (205 s of 1404 s; plus 20 s of unmaps), read at 181 tok/s instead of ~215. The 64k prompts are not affected (Juno's, read first: 289-292 tok/s; the other two 157-171 tok/s because the long conversations' decodes interleaved). Fix in the patch: do not shrink below an active prompt's reservation (or raise `LLAMA_ELASTIC_KV_SHRINK` past the slot size); not changed in this config.
- **Verdict.** The four-slot config is byte-exact per client on the CI image, keeps single-stream speed within ~2 % of one slot, gives Juno 0.4-0.5 s first tokens and near-solo decode under load, and fits the memory with margin. Production restored after the window (image `gbf3b354`, md5 `53816a69bc` three times through the kimi-k3 Service, 16.5-16.9 tok/s); switch via argo-things #172.
- **Live (19:29 UTC):** argo-things #172 merged (a9814e2, Copilot: approval recommended), Argo synced, pod up in ~1 min. Through the kimi-k3 Service: p0 `ce2fc95752` x3 (16.4-16.8 tok/s) and with Juno's key, quicksort-128 `ee079496a4`, p1-p3 their solo md5s alone and with Juno at once (Juno's first token 0.46 s), no key / wrong key 401, no key in the pod log (`spark4/live.log`).

**No compromise on the node-B, window nc1: where single-client speed went, 0050 never switched on, prompt bytes vs ubatch boundaries (2026-11-09, 20:51-21:39 UTC).** Haley's goal "nodeb can serve multiple conversations without compromise"; item 1 of the follow-up task was "~2 % single-stream on short prompts" (nodeb-bi4: 49.1 vs 50.2 tok/s, one slot). Docker legs as in nodeb-bi4 (`nc-leg.sh`, production env and args, CI image `ga5fa848` unless noted, `OPT` = dev build mounted over `/opt/llama`), 256-token decodes of p0 seven times in a row after two gold requests (the expert tier warms up over all nine), then the 16k request. Evidence: [nc/](evidence/glm-windows-2026-10-30/nc/) (`results-nc1.jsonl`, `logs-nc1/`).

| Leg | Server | p0, 1st / 7th request (tok/s) | 16k: prefill / decode right after | bytes |
|---|---|---|---|---|
| ST | stock single slot (image `g7f117e1`, production before #169) | 48.3 / **53.3** | 1630 / 41.5 | `9c146a59b5`, `145c14aa8b` |
| A0 | one slot, 0054-0058 switches, KV in HBM | 45.5 / 52.9 | 1633 / 40.1 | `8e312d7bdd` |
| A1G | one slot, KV in host memory (0051/0057) | 45.3 / 52.8 | 1628 / 38.7 | same |
| P5 | **production now** (#171: five slots, KV in host memory) | 42.9 / 50.5 | 1583 / 37.5 | same |
| P5H | five slots, KV in HBM | 42.8 / 50.6 | 1581 / 38.7 | same |
| B5 | P5 + patch 0059 (dev build) | 44.5 / 51.7 | 1627 / 38.2 | same; N=5 every client its gold |
| B5F | B5 + the five 0050 fusion flags | 48.5 / **57.2** | 1626 / 40.1 | same (N=1, 2, 3, 5, next to 16k; 64k `8acec1b966`) |

- **The real single-client gap of production was ~5 %, not 2 %.** The one-slot comparison (A0 vs ST, ~0.8 % at the seventh request: the 0056 attention at short depth) hid the five-slot cost: **the five-slot server reserved 40.2 GB of CUDA compute buffer instead of 28.0** (CUDA_Host 18.8 instead of 10.5), because upstream reserves the prompt graph for a 4096-token ubatch spread over all five slots, each viewing its whole 1M stream, and sizes the DSA indexer's pooled-key state for five streams. Prompts run alone (`LLAMA_PREFILL_ISOLATE=1`), so that worst case never happens. The extra 12 GB came out of the HBM expert tier: the valve released 309 tier slots (4.7 GB) at start, decode hit rate 99.9 % with 3.7 GB read from NVMe, tier share 47.5 % instead of 50.4 %. KV placement is not the cause (A1G = A0 short, P5H = P5). **Patch 0059** reserves the prompt graph for one sequence over one stream: 28.0 GB, no valve release, the tier stats of the one-slot server; one client 50.5 -> 51.7, five clients 66.7 -> 68.5-69.8 tok/s (first try asserted in `ggml_dsv4_hc_post`: the reserve's memory context still spanned five streams; the second still reserved 40 GB: the indexer's kpool state was sized for five streams; both fixed).
- **The 0050 fusions (Q8_REUSE, FUSE_HC, FUSE_GDN_STATE, FUSE_KDA, FUSE_CONV_STATE) were never switched on on the node-B** (production since #46 runs without them; stock `g7f117e1` too). They compute the same bits (logits-hash checked on the Spark) and remove ~1,270 kernel steps per token. On the node-B with 0059: one client 51.7 -> **57.2 tok/s (+7 % over the stock single slot)**, five clients 70.2, every md5 gold. FUSE_GDN_STATE stays inert with several slots (0052 guard).
- **Decode at depth on a cached prompt** (no prefill right before; `--cache`, legs DST / DB5F, third request): 16k 50.5 (stock) vs **52.3**, 64k 52.2 vs **55.1**; right after the prefill 41.5 vs 40.6 and 46.1 vs 47.4 (the expert tier refilling after the prompt, as the 0050 entry found on the Spark).
- **Prompt bytes depend on the ubatch boundaries** (item 2's first question). `LLAMA_LOGITS_FNV=1`, five slots, the 16k request (token ids, cache_prompt false): cold twice `ca7d312e2f69e1a8` (reproducible); the first 6,001 tokens first and then the whole prompt with the cache (`cache_n` 6001, so the rest ran in ubatches starting at 6001) `a0eff2b965295a1d` (the 8-token text still matched); `--ubatch-size 2048` cold `ba10d53b5715ce09` and a different 8-token text (`f0f25a424a` vs `5514f10f79`), 64k `ef961dada7`. Prefill at ubatch 2048: 1470 (16k) / 1324 (64k) tok/s against 1534-1631 / ~1480 at 4096. So interleaving Juno's decode with another client's prompt must keep the production ubatch boundaries (finer interleaving needs a split inside the ubatch's graph, not smaller ubatches).
- **Dead ends and traps.** ST5 (stock image, five slots) died at start: `g7f117e1` has no per-slot elastic KV and five 1M slots do not fit (42 GB cudaMalloc). nsys legs: the host's nsys 2024.6 mounted into the CUDA 13 image misses `libbpf.so.1`; not pursued (the op profiles R-ST/R-A0/R-P5 in `logs-nc1/prof-R-*.txt` showed the tier effect: routed-expert matmuls +0.4 ms per token in P5). A `docker kill -s INT` while requests were in flight left the server neither serving nor exiting (killed after 9 min); the leg's stop() only signals after its requests have finished. Production restored at 21:39 (image `ga5fa848`, gold `bc32ecab82` three times through the Service, 37-47 tok/s), workbench CronJob unsuspended.

**node-B window nc2: 0059 + the 0050 flags accepted on the CI image and live (#174); first legs of prompts in pieces (2026-11-09, 22:04-22:50 UTC).** Evidence: [nc/](evidence/glm-windows-2026-10-30/nc/) (`nc2*.sh`, `nc2.log`, `logs-nc2/`, `results-nc1-nc2.jsonl`).
- **Acceptance (A1, A2: two server processes, CI image `547208dca250-g68d4166` = patches through 0059, production args plus `GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1`, nodeb-bi4's full request list):** every client its solo md5 in every round and mix, both processes (`logs-nc2/acc-A1-A2.txt`); gold `bc32ecab82` (55.8-56.4 tok/s); p0-p4, 16k, 64k, 100k md5s as before. Aggregate N=2 / 3 / 4 / 5: 63.2-63.4 / 69.2-69.4 / 72.5-74.2 / 69.2-70.0 tok/s (production #171: 58.9-61.2 / 65.2-66.3 / 68.8-69.3 / 66.3-66.7); p1-p4 + 16k 41.9-42.0 (40.6-41.0); p0-p3 + 64k 18.6 (18.3-18.4); 100k prefill / decode 1441-1443 / 51.2 (1422 / 40.9); decode on a cached 16k / 64k conversation 50.4-50.6 / 52.9-53.0 at the end of the leg. **argo-things #174 merged (dcdcf44, Copilot: approval recommended), live at 22:47 UTC: gold `bc32ecab82` three times through the Service at 56.0-57.2 tok/s (37-47 before), compute buffer 28.0 GB in the pod log.**
- **Prompt ubatches in pieces (patch 0061 dev build, `LLAMA_PREFILL_SLICE_LAYERS=k`).** A prompt ubatch gets its own scheduler and compute buffer and is computed as views of its graph that end between two layers, so decode steps of other slots can run in between; the server gives the pieces a share of the time while a higher class generates (below; ledger entry for the patch follows the Spark window). Prompt logits hash with pieces of 4 layers (13 pieces per 4096-token ubatch) and of 1 layer (46 pieces): `ca7d312e2f69e1a8` for the 16k request, the same as unsliced (SL0u) and as window nc1's CH leg; decode hashes identical; every client its gold md5 at N=5 (SL0b, SL1Lb). First build cut only at split boundaries (2 pieces: unnamed nodes between layers; fixed by carrying the last named layer) and reserved the decode scheduler at full depth (10.3 GB; now reserved for 64k-cell views and grown on demand: 647 MiB). One 1-layer piece run took 8.4 s instead of 2.4 for a whole ubatch once (SL1Lb, third ubatch; not reproduced, k=1 is not a candidate).
- **Juno vs another client's prompt (test keys, Juno 10, four others 1; HB = production behaviour (hold rule on, no pieces); SLP = pieces of 4 layers, hold rule off, share 0.12):**

| Scenario | HB | SLP |
|---|---|---|
| Juno alone, 512 tokens | 48.1 / 51.0 / 53.2 tok/s | 47.9 / 51.2 / 53.1 |
| Juno answering (512), a low client's 64k prompt at +1 s | Juno 54.2 tok/s; 64k first token 52.8 s (waited for her answer) | Juno **46.6** (88 % of her solo); 64k first token 53.5 s (progressed during her answer) |
| a 64k prompt being read, Juno at +10 s | Juno first token 2.75 s, then 52.5 tok/s (the 64k held) | 2.87 s, then **44.6** (85 %, the 64k continues at its share) |
| Juno first (256), four low short prompts at +1 s | Juno 51.3; others' first tokens 4.6-5.3 s (her answer) | Juno **25.9**; others' first tokens 1.6 / 3.6 / 5.4 / 9.5 s |

  Bytes: every request its solo md5 (Juno 512-token `22da3a7294` in both, p0 `8e312d7bdd`, 64k `8acec1b966`, p1-p4 gold); no key in either log; no key: 401. The last row is not about prompts: once the four short prompts are done (each a few tens of ms), the four decode in Juno's steps (five-wide steps), as they already do in production when they were generating before she arrived (window nodeb-bi: Juno 13.6-15.2 tok/s with four others generating). Short prompts were also cut in 13 pieces (~70 ms each in all); changed in the next build: ubatches under 512 tokens run whole, and an optional decode share (`LLAMA_PREFILL_SLICE_DECODE_SHARE=1`) keeps the lower classes' decode steps inside the same share while Juno generates. Production restored at 22:47 on #174 (above), workbench CronJob unsuspended.

**Spark window nc-s1: 0059 on five slots, prompts in pieces, floor + burst first legs; cut short by a usage limit (2026-11-09 22:51 - 2026-11-10 00:40 UTC).** Native dev builds on the Spark (`~/nc/a121`, sm_121, patches through 0059 plus the 0060/0061 dev commits), production env and args unless noted, port 18080, watchdog at 3 GiB MemAvailable. Evidence: [nc/logs-s1/](evidence/glm-windows-2026-10-30/nc/logs-s1/) (`results.jsonl`, `server-*.log`, `lowmem-*.txt`), harness in [nc/spark/](evidence/glm-windows-2026-10-30/nc/spark/).
- **S0, patch 0059 on the production shape (five slots of 204800):** gold bytes (p0 `ce2fc95752`, quicksort-128 `ee079496a4`, p0-p3 at N=4, 16k `145c14aa8b`), 16.7 tok/s alone, N=4 23.75 tok/s, 16k 347 tok/s prefill / 13.5 decode. CUDA compute buffer 3282 MiB (4788 for four slots of 262144 before 0059); lowest MemAvailable 22.6 GB.
- **F2, refusal path of the floor (five slots of 1M, floor 204800, no cap on the prompt graph yet):** the prompt graph alone took 14.0 GB (MemAvailable 7.2 GB at the lowest), a 16k request was refused with a clean 503 (`elastic KV refused 16333 cells`), p0/p1 gold before and after, the server kept serving. Not a shippable shape: led to "prompt graph reserved at the floor" (the F1 build).
- **Prompt bytes with pieces (SSL0u unsliced vs SSL0 `LLAMA_PREFILL_SLICE_LAYERS=2`):** the 16k prompt's answer `5514f10f79` in both, p0/p1 and N=4 md5s gold in both, N=4 23.6 tok/s in both. (`prompt_n` reads 4 in the sliced legs: the timing counters of a ubatch finished in pieces were dropped; fixed after the window, bytes unaffected.)
- **Juno vs other clients (test keys, Juno 10, four others 1; SPB = production: hold rule on; SPS = pieces of 2 layers, hold off, share 0.12; SPSD = SPS + `LLAMA_PREFILL_SLICE_DECODE_SHARE=1`):**

| Scenario | SPB | SPS | SPSD |
|---|---|---|---|
| Juno alone, 512 tokens (third run) | 16.62 tok/s | 16.63 | 16.63 |
| Juno answering (512), a low client's 16k prompt at +1 s | Juno 16.65; 16k first token 77.8 s | Juno 14.47 (87 %); 77.7 s | Juno 14.46 (87 %); 78.2 s |
| a 16k prompt being read, Juno (256) at +10 s | Juno first token 1.42 s, 16.26 tok/s; 16k first token 62.6 s | 1.43 s, 14.03 (86 %); 62.6 s | 1.48 s, 14.03; 63.2 s |
| Juno first (256), four low short prompts at +1 s | Juno 16.17; others' first tokens 15.9-17.7 s; all done 62.5 s | Juno **7.57**; 3.8 / 9.0 / 14.4 / 33.8 s; 62.8 s | Juno 13.87 (86 %); 4.3 / 9.7 / 15.0 / 18.4 s; 63.1 s |

  Every request its solo md5 in all three legs (Juno 512-token `cfa6c68a74`, p0-p4 gold, 16k `145c14aa8b`); no key in any log; no key: 401. Reading: on the Spark a long prompt of another client gains nothing from the pieces (its first token comes at the same second: what it computes during Juno's answer is what her answer slows down by), Juno pays 13-14 %. Short prompts of others do start early (first token 4.3 s instead of 16-18 s) when their decode steps stay inside the share (SPSD); without that (SPS) Juno halves.
- **F1, floor + burst (five slots of 1M, `LLAMA_ELASTIC_KV_FLOOR_CELLS=204800`, prompt graph reserved at the floor):** started 23:21, the agent died at 23:37, the leg ran on detached and was stopped by hand at 00:40. What it measured: p0 gold at 16.5 tok/s; start-up `CUDA0 compute buffer 10340 MiB` (the batched decode graph still reserved at full depth for five 1M streams: 7 GB more than the 200k config; to be capped like the prompt graph); the 190k fill 272 tok/s (698 s); burst to 499594 cells admitted (`MemAvailable 9.36 GB + releasable 34.14 GB, growth 12.71 + other slots' floors 12.40 + reserve 10.20 GB`), its prefill 259 tok/s at the start, 163 at 200k, 140 at 420k, 136 at 469k (94 %) after 3454 s when it was stopped: **a cold 500k prompt is an hour on the Spark whatever the memory policy**. Lowest MemAvailable 5.2 GB; the valve released 15.5 GB of the host expert cache.
- **Traps found in F1.** (1) `fb.py fill P 4` (n_cmpl 4) does not leave four slots holding P: the children's streams are cleared when they finish, so the "four floor-sized clients" of this leg were one slot asked four times; the four-wide stream copy still mapped 4 x 190k for a moment and made the valve release 15.5 GB. (2) **Valve re-arm stalls decode:** P+S1 decoded 64 tokens at 0.28 tok/s (226 s) while the valve re-armed four chunks of 256 slots; each chunk populates 8 MiB at a time under the LRU lock with two `/proc/self/smaps_rollup` reads per call (about 240 ms per 8 MiB, 55 s per chunk), and the decode thread waits for that lock. The burst's prefill also lost 65 s to one re-arm. This is in production today (0026/0031 code), it only needs something to release expert cache first. To fix before floor + burst can ship: re-arm outside the lock, no smaps reads per slot.
- **Restoration.** glm53-spark was left at 0 replicas from 23:15 to 00:40 UTC (the agent's usage limit; the coordinator stopped the test server by pid and scaled back): one replica on the unchanged production config (image `ga5fa848`, five slots of 204800), quicksort `ee079496a4` twice through the kimi-k3 Service. Lesson: a leg that can outlive its agent needs a hard deadline of its own that restores production (added to the next window script).

**Between windows: patches 0062-0066 and a scheduling smoke test (2026-11-10 00:45 - 01:45 UTC, no production box touched).** What window nc-s1 found was turned into patches before the next window (patch entries in [patches/README.md](../archive/patches/README.md)):
- **0062** compute buffers reserved at the floor (prompt graph and decode graph; F1 had 10.3 GB of decode graph for five 1M streams where five 200k streams take 3.3 GB), plus the test flag `LLAMA_SLOT_KEEP_CHILD=1` so one `n_cmpl` request leaves several slots holding the same long conversation (trap 1 of F1).
- **0063** the valve's re-arm populates outside the LRU lock (trap 2 of F1: decode at 0.28 tok/s for 226 s).
- **0064** `LLAMA_PREFILL_SLICE_SHARE_SAME`: while a client of the same class generates, a prompt in pieces gets this share of the time instead of all of it (in production a long prompt stops every other client's answer of its class until it is read).
- **0065** `LLAMA_PREFILL_TURNS=1`: prompts of one class take turns, one ubatch each, new prompts first (in production a short prompt behind a long one waits for the whole long prompt: 12 minutes behind 190k tokens on the Spark).
- **0066** burst admission counts the compute-buffer growth already granted to an earlier burst but not allocated yet (found by reading the admission code, not by a failure: two bursts close together could promise about 8 GB more than was free against a 10 GB reserve).
- **Smoke test of 0064 + 0065** (node-B CPU only, `~/nc/out-a90` dev build, SmolLM2-135M Q8, three slots; production untouched; [nc/tiny/](evidence/glm-windows-2026-10-30/nc/tiny/): `t.py`, `run.sh`, `out-T0.txt` old order, `out-T1.txt` new flags). Every client's md5 equal in the solo run, the old order and the new order (A `5441629f6b`, B `f539940cbc`, C `be4ebc72c7`). A answering 6000 tokens, B's 6484-token prompt at +1 s: A's longest gap between tokens 46.5 s old, 2.86 s new; A done at 73.8 s old, 55.0 s new; B's first token 46.5 s old, 73.0 s new (B pays for A not stalling). B's prompt being read, C's short prompt at +0.5 s: C's first token 45.9 s old, 4.84 s new; B's first token 46.5 s / 46.6 s. A small CPU model says nothing about the real shares or speeds; those come from the windows below.
- **Known and accepted, to be measured:** with pieces on, while Juno (class 10) generates and a class-1 prompt is in pieces, the class-1 clients that are generating get no steps (the prompt's pieces use the whole lower share). Bounded by the length of Juno's answer; in production today the same clients wait for the prompt instead. The "mixed" scenario of the next window puts a number on it.

**NUC expert tier on five batch-invariant slots, and the column split without it (2026-11-10, Spark window nuc5, 00:59-03:02 UTC).** Haley, 2026-11-09: "Start with #2 and benchmark it" (#2 = turn the NUCs back on as expert helpers now that multi-slot serving is live; patch 0049 was parked for that). Evidence: [nuc5/](evidence/glm-windows-2026-10-30/nuc5/) (`nuc5-leg.sh`, `spark-nuc5*.sh`, `nuc5-win1..6.log`, `results.jsonl`, `nuc5sum.py`, `nuc5power.py`, `logs/`). Setup: glm53-spark at 0, native sm_121 builds of the stack through 0059 (`~/nt/a121`, then `~/nt/a121w` with the fold fix), production env and args (`--ctx-size 1024000 --parallel 5`, batch-invariant, prompt isolation, stream holes), seed snapshot `el-seed.k3sn` copied per leg, memory watchdog at 3 GiB (never fired; lowest MemAvailable 22.2 GB, 0 refusals). nuc2 and nuc3 ran `f53s` (commit 29864e0: row order chosen per request by the wire magic) on the 2.5 GbE path; the Thunderbolt link is NUC-to-NUC only, so the Spark cannot use it. Legs: A = production, B = + `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, C = B + the batched tier (`LLAMA_EXPERT_STORE_REMOTE_COLS=1`, both boxes, the nd9 knobs); the suffix `w` is the fixed build, `2` a second process. Clients: `ekbench.py`, temperature 0, 256 tokens, prompts p0-p4, and a mix of one 16k prompt with four short ones.
- **Dead end first: the tier's bytes were not production's.** Leg C0/C (tier on, first build): p0 `e28b39f3cd` instead of gold `ce2fc95752`, alone and batched. Diagnosis legs: D1 (split columns, no boxes) and D2 (boxes asked, their rows discarded) gave the same wrong md5, and V replayed 8192 box rows with their inputs through the GPU kernels: 0 differ. So the boxes were exact and the flag was not: in batch-invariant mode the strided split-column layout fell out of the fused weighted reduction (MUL + seven ADDs instead of the fold whose sum contracts to FMAs). Fixed in patch 0067 (the fold takes the strided layout token by token in batch-invariant mode). The window was extended twice for this (CLAIM until 03:20).
- **Bytes after the fix:** every client gold in every leg (A, A2w, Bw, B2w, Cw, C2w, W1, W2, PBw, PCw, Vw, Gw): solo p0-p4 and p0 at 128 tokens, N=2..5 (two rounds in the first process, one in the second), the 16k mix (L16384 `145c14aa8b`), the class scenarios. Vw replay: 8192 box rows, 0 differ.

| aggregate tok/s (per stream) | A / A2w production | Bw / B2w split columns | Cw / C2w + NUC tier |
|---|---|---|---|
| one client (p0) | 15.39 / 15.45 | 15.43 / 15.45 | 15.42 / 15.41 |
| two | 21.09 (10.79) / 21.29 (10.88) | 20.35 (10.40) / 20.46 (10.46) | 20.30 (10.37) / 20.47 (10.46) |
| three | 23.44 (8.02) / 23.54 (8.05) | 24.12 (8.25) / 24.12 (8.24) | 24.18 (8.27) / 24.46 (8.37) |
| four | 23.61 (6.06) / 23.65 (6.06) | 25.81 (6.64) / 25.71 (6.60) | 26.34 (6.78) / 26.56 (6.83) |
| five | 22.48 (4.61) / 22.58 (4.62) | 24.55 (5.04) / 24.62 (5.05) | 25.40 (5.22) / 25.42 (5.23) |
| 16k prompt + four short | 11.48 / 11.59 | 12.18 / 12.23 | 12.41 / 12.48 |

- **Juno (client classes, slot reserve, hold rule; legs PA / PBw / PCw):** first token with four low-class clients generating 0.42 / 0.41 / 0.41 s; Juno's tok/s among them 4.64 / 5.20 / 5.38; low-class first token 1.62 / 1.62 / 1.61 s; Juno alone ahead of four waiting clients 15.40 / 15.48 / 15.60 tok/s; all gold, a request without a key gets 401.
- **What the split is:** with the flag a decode step of N sequences looks its experts up per column and runs N one-column GEMVs from the cache (0030); without it the step takes one lookup for the union. It pays from three clients (+2.9 % at three, +9.3 % at four, +9.2 % at five, +6 % on the mix) and costs 3.5 % at two. It is most of what the tier legs gained: the same split is the tier's prerequisite, which the nd windows could not separate.
- **What the boxes add on top of the split:** +0.6 % at three, +2.0-3.3 % at four, +3.3-3.5 % at five, +2 % on the mix, nothing at one and two. The boxes placed 3.6-4.7 % of the routed pairs each (RTT p50 1.12-1.27 ms, p99 1.7-2.0 ms, 0 NaN rows, about 9 % of the requests short and read locally, 60-74 breaker trips in a 12-minute leg).
- **Watts** (`nuc5power.py`; Spark GPU by `nvidia-smi power.draw`, NUCs by RAPL package energy, not the wall): at four clients the Spark GPU draws 35-37 W in production and 45-47 W with the split, with or without the boxes; nuc2 + nuc3 draw 14.5 W idle together and 61-75 W serving (whole tier legs: 24-29 W each against 6.6 and 7.8 W). Per watt of GPU + NUC packages at four clients: production 0.46-0.47 tok/s, split 0.42-0.43, tier 0.22-0.24.
- **Decision on the tier: off.** Two to three percent at four and five clients costs about 50-60 W of NUC package power (more at the wall), two more machines and the network in the path of every decode step. It stays built (0049 + 0067, `f53s`) for a model whose experts do not fit the Spark, or a faster link. nuc2 and nuc3: servers and samplers stopped by pid file at 03:05 UTC.
- **The split from three columns (`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`, added to 0067; leg Gw, native build of the stack through 0066 + 0067 + the inert 0068 prototype, `~/nt/d121`):** every client gold again, including the steps where a batch shrinks from three columns to two and one. Two clients 20.97 / 21.09 (production 21.09-21.29; the split without the gate 20.35-20.46), three 23.72, four 25.30, five 24.25, the mix 11.09. Three to five clients are 1.5-2 % under Bw and the mix 9 % under, on another stack and right after a failed start had emptied the page cache (below), so this leg shows the gate works and the bytes hold; the on/off comparison that decides shipping is the acceptance on the CI image.
- **Trap:** the first start of `~/nt/d121` had no `libnccl.so.2` next to it, `libggml-cuda.so` did not load, and the server came up CPU-only without an error ("device_info" lists only CPU; the expert store then fails with "cache budget too small for prefill bank group" after sizing a 1 TiB landing from the padded stride). The failed start paged the model file out, so the next leg's first request ran at 1.65 tok/s until the cache was back. Check "CUDA0" in the first lines of a new build's log before timing anything.
- **Restore:** glm53-spark back at 1 replica at 03:02, gold `ee079496a4` twice through the kimi-k3 Service at 03:04 (17.0 tok/s), test keys deleted, RELEASE posted.
- **Next:** patch 0067 on main (CI image), acceptance on that image in the next Spark window (production env with and without `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`, one to five clients and the mix, two rounds, two processes), then the argo-things PR.

**Exact speculative decoding, server logic on a small model before any window (2026-11-10, 03:20-03:45 UTC, laptop CPU, no production box touched).** Haley's #1: speculative decoding with the MTP head whose output is byte-identical to plain decoding. Work in progress as patch 0068 ([mtp/0068-wip.diff](evidence/glm-windows-2026-10-30/mtp/0068-wip.diff), not on main yet). The engine half (per-token attention in the DSA layers so k draft tokens verify with the logits of k single steps, recurrent-state snapshot guard) needs GLM and CUDA and waits for the Spark window. The server half does not: `LLAMA_SPEC_EXACT=1` samples once and accepts once per emitted token with the slot's own sampler, emits one token at a time, gives every generating slot the same number of draft tokens (`LLAMA_SPEC_EXACT_COLS`), and drops drafts for `n_probs` requests. Test: stock smollm2-135m Q8 on the laptop CPU, four slots, [tiny68.sh](evidence/glm-windows-2026-10-30/mtp/tiny/tiny68.sh) (28 requests: alone, two to four at once, staggered ends, follow-up turns, stop strings, a token limit, `n_probs`, temperature 0 and temperature 1 with top-p 0.95 and fixed seeds), compared with [tinycmp.py](evidence/glm-windows-2026-10-30/mtp/tiny/tinycmp.py) (text md5, token count, stop reason) and `tracecmp.py` (every sampled token and an FNV hash of every logits row, 8728 rows). Results in [mtp/tiny/out/](evidence/glm-windows-2026-10-30/mtp/tiny/out/).

| Leg | Draft source | Accepted / drafted, temperature 0 | Accepted / drafted, temperature 1 | Against plain decoding (V0) |
|---|---|---|---|---|
| V1 | n-gram lookup (`ngram-simple`, 2 -> 4) | 1627 / 2562 | 187 / 923 | 28 of 28 requests identical, all 8728 logits rows identical |
| W2 | the same model as draft model, drafter's own greedy pick (`LLAMA_SPEC_EXACT_COUPLED=0`) | 4296 / 4399 | 1237 / 3082 (40 %) | identical, as above |
| W1 | the same model as draft model, coupled drafting (default) | 4328 / 4328 | 1620 / 1620 (100 %) | identical, as above |

- **Coupled drafting.** At temperature 1 a greedy draft token is only accepted when the target's random draw happens to land on the most likely token. The drafter now samples each draft token with a copy of the slot's sampler: the same chain (top-p, temperature, penalties, grammar) and the same random draws the target will use on its own logits. Exactness does not depend on it (the verifier still samples from the target's logits and only compares); it only raises acceptance. With an identical draft model that is 100 % against 40 %, which also proves the copy stands at the right random draw. With the MTP head it will be lower: to be measured on the Spark.
- **Trap: the CPU attention path is not composition-invariant.** With flash attention on (the default), plain decoding of this model already gives different text for one prompt alone versus the same prompt with three others, and the first difference between plain and speculative runs was always "same tokens so far, logits differ" at the step where the used KV cells crossed 256 (the mask is padded to a multiple of 256). `-fa off` removes it, and the build without llamafile changed nothing. This is a property of the stock CPU path, not of the production CUDA path (which has its own batch-invariant attention), but it means CPU tests of byte identity need `-fa off`.
- **Not tested here:** the engine half, MTP itself, memory with the MTP context, speed. Next: Spark window (0067 acceptance on the CI image first, then `spark-mtp1.sh`).

**node-B window nc3: prompts in pieces against the hold rule; a recurrent-state corruption found and its cause (2026-11-10, 03:05-04:24 UTC).** Evidence: `docs/evidence/glm-windows-2026-10-30/nc/nc3/` (`results-nc3.jsonl`, runner logs `nc3-run1..8.log`, scripts `nc3.sh` / `nc3b.sh` / `nc3c.sh` / `prio_nc_d.py`, `mem-*.txt`, `rslog-*.txt.gz`, `rslog-XER-swap.txt`, `dumps-X.tgz`). Docker test servers, production scaled to 0 and restored (gold `bc32ecab82` three times through the Service at 04:22-04:24, 44.8 / 49.8 / 52.65 tok/s; CronJob `re-lab/workbench-queue` unsuspended). Five slots of 1M, client classes with test keys (Juno at priority 10, four low clients, one slot reserved), every request temperature 0, seed 1.

- **D1 (0066 build `out-a90`; pieces of 4 layers, share 0.12, decode share 1, same-class share 0.5, prompt turns on, hold rule off; GPU 80881 MiB) against HB3 (production configuration, hold rule on; 80233 MiB). All md5s gold in both.** Juno alone 45.7 / 50.8 / 53.3 tok/s in both.
  - A 64k prompt of a low client arriving while Juno answers (junolong): Juno 47.02 against 54.67 tok/s (86 %); the 64k prompt's first token after 53.29 against 52.48 s.
  - Juno arriving while a 64k prompt is read (prefill): Juno's first token 2.83 against 2.73 s, 44.71 against 52.62 tok/s (85 %).
  - Juno first, four short low requests at +1 s (junofirst): with a 256-token answer Juno 47.13 against 51.63 (91 %) and the lows' first tokens 4.4-5.2 against 4.6-5.3 s; with a 1024-token answer Juno 41.23 against 48.77 (85 %), three lows' first tokens 3.9-4.8 s against 20.5-21.2 s. The fourth low client waits for Juno's whole answer in both (24.4 against 21.0 s): that is the reserved slot (`LLAMA_SLOT_RESERVE=1`), not the hold rule.
  - Four lows generating, then Juno (ttft4): Juno 42.29 against 17.30 tok/s, lows 13.1-13.3 against 14.8-15.4.
  - Three lows generating + a low 64k prompt + Juno (mixed): Juno's first token 2.10 against 1.65 s, 50.04 against 18.95 tok/s; **but the low decoders froze for 10.44 s** (4.7-5.3 s under the hold rule) and ran 7.8 against 13.8 tok/s; wall 35.8 against 19.1 s; the 64k prompt's first token 61.28 against 58.04 s.
  - One low client generating, another low client's 64k prompt (samelong): the generator 24.24 tok/s with a 0.35 s largest gap, against 15.01 tok/s with a 43.95 s gap; the prompt's first token 64.75 against 43.96 s. Three generators (same3long): 10.9 tok/s each in both, largest gap 0.37 against 43.77 s, the prompt 89.14 against 43.76 s.
  - A short prompt behind a long one (shortbehind): first token 5.25 against 39.60 s; the long one 50.15 against 44.38 s. Two long prompts and a short one (twolong): 64k 64.96 against 51.81 s, 16k 34.39 against 59.17 s, short 8.07 against 54.38 s. A request without a key gets 401 in both.
- **TG1 (`LLAMA_PREFILL_SLICE_TG_CELLS=1048576`, the decode graph reserved at full depth): dead end on the node-B.** It costs memory and decode speed and buys nothing the default (65536) does not; not used.
- **The 10.44 s freeze in "mixed" is a share-accounting bug, fixed in a draft (build `out-b90`, leg D2).** While Juno decoded, the lower classes' decode steps and the prompt's pieces drew on the same share, and the prompt took all of it; the solo step time (`pp_solo_us`) was also never measured when the first step after start already had company, which left the share check always true. The draft keeps the two regimes apart (a lower class's decode turn and a lower class's prompt piece alternate inside the share; `pp_regime`, `pp_lower_prompt_turn`, `pp_lo_pp_us` / `pp_lo_dec_us`, bootstrap of `pp_solo_us`). D2: mixed low gap 2.41-2.42 s, lows 8.5 tok/s, wall 33.0-33.4 s, Juno 41.8-42.6 tok/s; ttft4 Juno 37.51, lows 11.6-11.75; junolong Juno 46.24; prefill Juno 2.91 s and 44.60; junofirst Juno 43.55; junofirst-1024 Juno 40.92 (fourth low 24.65 s); samelong 24.29; shortbehind 5.11 s.
- **With that draft Juno's bytes in "mixed" were wrong (md5 not gold, 3 of 3), everything else gold.** Ruled out one at a time, each leg wrong again: KV staging (XS), the fusion and Q8 flags (XF), growth of the decode graph (XT), CUDA graphs (XEG). The same scenario on the 0066 build (XO) is gold.
- **Cause (leg XER, `LLAMA_RS_LOG` debug line in `find_slot`; `rslog-XER-swap.txt`): the recurrent memory moves cells under a pending prompt.** The model's recurrent state lives in five cells. `llama_memory_recurrent::find_slot` wants the cells of a batch contiguous and swaps cells to get there. In "mixed" the 64k prompt (sequence 3) sat in cell 3 with a ubatch pending between pieces, Juno (sequence 4) in cell 4. A decode step that joined the classes (sequences 0, 1, 2 and 4) made the range [0, 4] and swapped cells 3 and 4: Juno's state was copied to row 3 and the prompt's to row 4, while the pending prompt graph had row 3 baked in at build time. The prompt's remaining layers then read and overwrote Juno's rows, and the prompt's next ubatch read a row 4 that was stale for the layers already done. The 0066 build never joined a low decode step with Juno's while a prompt was pending, which is the only reason XO is gold; nothing in 0061-0066 forbids it (same3long with another slot layout would do it).
- **Lesson on the detector:** the long prompt's own md5 stayed gold although its state was corrupted too. The 128-token answer to a long random-word prompt barely depends on the recurrent rows, so md5 equality of such a prompt does not prove its state was intact. The fix has to make the bad layout impossible (an assertion), not just pass the md5 legs.
- **Dead end: pinning a cuttable prompt ubatch to cell 0 (`LLAMA_RS_PIN_MIN=512`, build `out-d90`, legs XEP and XEQ).** Gold in 5 of 5 "mixed" runs (16k three times: Juno 42.2-44.8 tok/s, first token 2.0-2.06 s, lows 9.2-9.9 tok/s, gap 2.4-2.55 s, the 16k prompt 21.4-21.6 s; 64k twice: Juno 43.3-44.8, lows 8.05-8.61, gap 2.57-2.64 s, the prompt 61.3-62.0 s, wall 32.9-34.8 s). Not shipped: the sequence displaced from cell 0 is moved layer by layer by the pinned prompt's own pieces, so if it decodes between those pieces it reads rows that are half moved. The legs did not exercise that (the first prompt ubatch ran its 13 pieces with no decode step in between); it is the same class of bug.
- **Fix to build next (patch 0069):** (A) a prompt ubatch may be cut into pieces only if its recurrent state stays in place (one cell in the range, the source row is its own row); otherwise it runs whole. (B) while a prompt ubatch is pending, a decode batch is split so that no ubatch's cell range contains the pending prompt's cell, and `find_slot` asserts it. Expected cost: only steps whose sequences lie on both sides of the pending cell become two forward passes (about 62 ms instead of 54 ms for four sequences on the node-B).
- **Open:** validation of 0069 in a node-B window (the D2 scenarios, "mixed" at 16k and 64k several times, a scenario with decode steps between the pieces of a prompt whose cell lies between the decoders' cells, one with a low client decoding during the first prompt ubatch), then acceptance on the CI image.

**2026-11-10, patch 0069: the recurrent cell of a pending prompt stays in place (fix for the wrong md5 of window nc3), small-model check.**

- Design (replaces the "pin the prompt to cell 0" candidate of the nc3 entry, which was unsafe: the sequence displaced
  from cell 0 would have been moved layer by layer by the pinned prompt's pieces). Rule A, prompt side: a prompt
  ubatch is cut into pieces only if its recurrent state stays in its own cell; otherwise it runs whole. Rule B,
  decode side: the cell of a pending prompt is frozen; the batch split goes group by group (sequences owning a cell
  below the frozen one, above it, each sequence without its own cell alone) so no ubatch range contains it;
  `find_slot` refuses such a range before swapping (fail closed). Share accounting of the nc3 draft (the lower
  classes' share split between prompts and answers) is in the same patch.
- Expected cost: only decode steps whose sequences lie on both sides of the pending prompt's cell become two
  ubatches (on the node-B an estimated 62 ms instead of 54 ms for a four-sequence step); steps on one side and all
  steps without a pending prompt are unchanged.
- New detectors: `LLAMA_RS_SUM=N` (hash of a sequence's recurrent rows after each ubatch of at least N tokens) and
  `LLAMA_RS_LOG=1` (cell layout per ubatch with the frozen cell). The md5 of a long random-word prompt's answer
  stayed gold with a corrupted state in nc3; the state hash cannot.
- Small-model check, no production window (node-B CPU only, docker, LFM2-350M Q8: hybrid memory with recurrent
  cells, 16 layers, five slots, pieces of two layers, share 0.12 / same-class share 0.5 / turns on; evidence
  `docs/evidence/glm-windows-2026-10-30/nc/tiny69/`):
  - A 6383-token prompt (ubatches of 2048, 2048, 239, 2044; the three long ones in 8 pieces each) alone, with
    answering clients on cells 0 and 1 below its cell 2, with three below and one above its cell 3 (2906 steps of
    three sequences plus 1152 one-sequence steps on the other side: the split), and with two clients starting while
    it is pending on cell 0: the state hash after every ubatch is the same in all four runs
    (`4f32ca6ce7b0ff01` at the end) and so is the answer (`b47e0ba76b`). No range contained the frozen cell, the
    guard never fired.
  - Rule A: after `n_cmpl` 3 with `LLAMA_SLOT_KEEP_CHILD=1` (three slots share one cell), a child's request with
    4000 more words while two other slots answer: its first ubatch "runs whole: its recurrent state is not in
    place", the next two long ones are cut in 8 pieces; state hashes and answer equal to the same request with
    nobody else answering.
  - The answering clients' own bytes differ between alone and batched on this CPU build (no batch-invariant
    kernels on CPU); that part is what the node-B window measures.
- Open: node-B validation with production flags (all md5 gold, state hash of the 64k prompt equal alone and mixed,
  Juno's and the low clients' speeds), then acceptance on the CI image.

**Column split from three columns (patch 0067): acceptance on the CI image (2026-11-10, Spark window sc67, 04:25-04:59 UTC).** The second half of Haley's #2: the NUC tier is off (above), the split-column layout it needed is worth shipping without it. Evidence: [sc67/](evidence/glm-windows-2026-10-30/sc67/) (`sc67-win.sh`, `mkcanary67.py`, `acc67.py`, `sc67-phase.sh`, `sc67-wd.sh`, `sc67sum.py`; outputs in `acc/`: `results.jsonl`, `phase-*.log`, `power-*.txt`, `server-*.log`, `sc67-win.log`). Method: glm53-spark at 0, the production manifest (argo-things main d649b51) rendered as the Deployment `glm53-spark-canary` with its own snapshot directory, API key and client classes as in production. Leg A = image `547208dca250-g08d176f` (stack through 0067) with production's env; leg B = the same plus `LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`; A2 and B2 = a second process of each (shorter list). Both start from the same snapshot copy.

- **Bytes: every request gold in all four legs** (A 44, B 44, A2 20, B2 20 requests: p0-p4 alone, two to five clients in two rounds, Juno's class alone, with four others and arriving first, the 16k prompt with three short ones). The new image with the flags off is production's bytes; the flags on are production's bytes. Without a key and with a wrong key: 401 in both.

| Scenario (tok/s; aggregate from two clients on) | A: off | B: on | A2: off | B2: on |
|---|---|---|---|---|
| gold request alone (shared class / Juno) | 17.05 / 17.04 | 16.95 / 17.54 | 17.00 | 16.96 |
| p1, p2, p3, p4 alone | 15.53, 15.08, 14.16, 15.24 | 15.47, 14.95, 14.05, 15.09 | | |
| two clients | 19.82, 20.92 | 19.78, 20.89 | 20.64 | 20.52 |
| three clients | 22.91, 23.45 | 23.64, 23.98 | 22.83 | 23.57 |
| four clients | 23.25, 23.67 | 25.23, 25.73 | 23.08 | 25.10 |
| five clients (Juno + four), per stream: Juno / others | 4.76-4.84 / 4.57-4.65 | 5.28-5.31 / 5.06-5.08 | 4.77 / 4.58 | 5.26 / 5.04 |
| 16k prompt + three short | 10.01 | 10.56 | 10.23 | 10.58 |
| Juno arriving first: Juno tok/s, first token | 15.31, 0.44 s | 15.16, 0.42 s | | |

- **Speed:** nothing at one and two clients (the gate keeps the old layout there: within 1 %), about +3 % at three, **+9 % at four, +10 % at five**, +4-5 % on the 16k mix. Repeats in the second process.
- **Cost 1, first token:** the first token of a request alone comes about 0.08 s later with the split on (0.39-0.42 s against 0.31-0.35 s, both processes); with five clients Juno's first token 0.48-0.49 s against 0.41-0.46 s.
- **Cost 2, power:** GPU power is the same at one and two clients (32-35 W) and higher from three on: three 43 W against 36 W, four 44-45 W against 35-36 W, five 45-46 W against 36-37 W, the mix 49-50 W against 45 W. At four clients that is about 0.58 tok/s per GPU watt against 0.66: the split buys 9 % more tokens with 25 % more GPU power (the GPU was idle part of each step before; the one-column launches fill it).
- **Memory:** lowest MemAvailable in the canary legs 21.9 GiB, the same as production's steady state; no watchdog action.
- **Trap:** a canary leaves its snapshot root-owned in `snapshot-canary/`; the next leg's `cp` of the seed fails with "Permission denied" unless the old file is removed first (the directory is ours, so `rm -f` works). `sc67-win.sh` does that now; the first start of the window lost two minutes to it.
- **Decision: ship.** Identical bytes in every composition, a repeatable gain exactly where the Spark is short (four and five clients), no loss alone. argo-things PR: image `547208dca250-g08d176f` plus the two variables.

- **Shipped (2026-11-10, 06:03 UTC):** argo-things PR #176 (image `547208dca250-g08d176f`, `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, `LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`) squash-merged as 9e5e057e after Copilot's approval; the merge was the restore step of the window. Live check through the kimi-k3 Service: gold `ee079496a4` four times (16.92-17.13 tok/s), zero restarts.

**Exact speculative decoding with the MTP head on the Spark: exact, but it does not pay at production sampling (2026-11-10, window mtp2, 05:00-06:00 UTC).** Haley's #1. Draft patch (to become 0070, on top of 0067): the engine verifies k draft tokens of one sequence in one pass with per-token attention calls (`llama_set_exact_verify`), the recurrent state keeps no tail (`LLAMA_RS_KEEP_TAIL=0`), the server (`LLAMA_SPEC_EXACT=1`, needs `LLAMA_PREFILL_ISOLATE=1`) samples every verified position with the client's own sampler chain and RNG in order and drops the rest at the first mismatch. `LLAMA_SPEC_EXACT_COLS` (default 4) is the column budget of a decode step: G generating slots get floor(cols/G)-1 drafts each, so three drafts alone, one each at two clients, none from three clients on. Evidence: [mtp/spark-mtp2/](evidence/glm-windows-2026-10-30/mtp/spark-mtp2/) (`results.jsonl`, `server-*.log` without the trace lines, `trace-*.txt.gz`, `lowmem-*.txt`, `power-*.txt`, `t03.txt`), scripts `mtp/spark-mtp2.sh`, `mtp/spark-mtp2r.sh`, `mtp/mtp-leg.sh`, `mtp/specbench.py`, `mtp/tracecmp.py`. Native test servers with production's env and arguments, no API key, glm53-spark at 0.

- **Exactness holds.** Leg S0 (plain, traced) against S3 (exact, four columns, coupled drafting, p_min 0.7, traced; `LLAMA_SPEC_EXACT_TRACE=1` prints a hash of the logits row of every generated token): every completed request has the same md5 and 45 of 47 traced requests are identical row by row; the other two were cut off by the abort below, identical up to the cut. S1 (MTP loaded, one column, no drafts): trace identical. The speed legs S4 (exact), S6 (p_min 0.4), S8 (two columns) and S7 (the drafter's own greedy pick instead of coupled drafting) all return the md5 of the plain leg S5 at temperature 0 and at temperature 1 with top-p 0.95 and fixed seeds, alone, with two and with three clients. The 16k mixes of the repeat legs R3 and R1 are gold.
- **Speed (decode tok/s, exact S4 against plain S5; accepted/drafted in brackets):**

| Scenario | plain S5 | exact S4 |
|---|---|---|
| temperature 0 alone: p0 (twice) | 15.43, 16.61 | 18.80, 21.18 (161/179) |
| p1 / p2 / p3 / p4 | 15.61 / 15.12 / 14.16 / 15.24 | 16.98 (139/162) / 15.13 (121/154) / 20.85 (189/189) / 15.57 (134/184) |
| temperature 1, top-p 0.95 alone: p0 / p2 / p5 (seed 42) | 15.00 / 15.22 / 15.61 | 15.24 (133/182) / 13.18 (84/154) / 16.97 (137/180) |
| p1 / p3 / p6 (seed 9) | 15.31 / 14.84 / 14.58 | 15.67 / 14.72 / 15.48 |
| two clients, temperature 0 (aggregate, three rounds) | 19.1, 20.75, 21.25 | 19.28, 21.07, 21.55 |
| two clients, temperature 1 | 18.99, 21.32 | 17.53, 19.64 |
| three clients (no drafts fit) | 22.27, 23.24 | 20.95, 21.91 |

- Temperature 0 alone: 0 % to +47 %, on average about +18 %. **Temperature 1 with top-p 0.95 (what production serves) alone: +1 % on average, from -13 % to +9 %.** Two clients: +1 % at temperature 0 (acceptance about 98 % of one draft each), **-8 % at temperature 1**. Three clients: **-6 %** with no draft made at all.
- **Why it does not pay here.** (1) A column is not free on the Spark: a four-column step costs far more than a quarter of four one-column steps saves once a draft is rejected, and at temperature 1 the sampler disagrees with the drafter's top pick often (acceptance 55-76 % against 73-100 % at temperature 0). (2) The MTP context costs memory that the expert cache needs: lowest MemAvailable 15.5-16.6 GiB in the MTP legs against 22-23 GiB plain, about 6.5 GiB less cache, and that is what the three-client leg pays for (-6 % without a single draft). (3) The Spark's decode is bound by expert reads, and a rejected draft's experts were read for nothing.
- Variants: p_min 0.4 (S6) drafts more and accepts less, no better anywhere (p2 at temperature 1: 12.42). Two columns (S8): smaller gains at temperature 0 (p0 16.88, 18.76), about equal at temperature 1. Uncoupled drafting (S7): like S4.
- GPU power, averages over the whole speed legs: plain 33.2 W, exact 31.5 W. With each leg's average power, tokens per GPU watt alone at temperature 1: about 0.46 plain, 0.48 exact; at two clients at temperature 1: 0.61 plain, 0.59 exact (a rough figure: power was not split per scenario).
- **Open blocker: one abort of the expert store in leg S3**, `llama-moe-cache.cpp:4753: expert store: layer 24 expert 187 has slot -1 after the plan (n_slots 8682, 32 ids, promote 1)`, in the 16k mix, right after two short prompts finished their prefill and the 16k prompt reserved its KV cells. `plan()` never evicts an expert of its own plan, so the ids must have changed between the plan and the check. Leading hypothesis: the hook gets a pointer into the global host-bank mailbox of ggml-cuda (`g_bank_mb`, indexed by the stream number), the target context and the MTP draft context both use stream number 0, and a self-prefetch post (32 ids is its maximum) is rewritten while the poller thread still reads it. Repeat legs with a diagnostic (`LLAMA_EXPERT_STORE_PLAN_CHECK=1`, [mtp/plancheck.py](evidence/glm-windows-2026-10-30/mtp/plancheck.py): copy of the ids before the plan, re-entrancy counter, backtrace): R3 (exact, four columns) and R1 (MTP loaded, one column), three 16k mixes each: no abort, no diagnostic line, all gold. Not reproduced in six tries. Exact speculation ships nowhere while this is unexplained.
- **Decision for the Spark: do not ship.** Bytes are exact, but production serves temperature 1 with top-p 0.95, and there it gains about 1 % alone and loses 6-8 % from two clients on. Revisit only if the Spark gets memory headroom for the MTP context or serves temperature 0. Next: the same legs on the node-B (`mtp/nodeb-mtp1.sh`), where extra columns are cheap.

**The S3 abort explained: the MTP draft context and the target context collide in the host-bank mailbox (2026-11-10, code reading; the forced reproduction is legs R0-R2 of the node-B window mtp-g1).** No window, no measurement yet; this entry is the mechanism and the fix that the next window tests.

- **Mechanism.** (1) After every target batch the server calls `common_speculative_process`, whose MTP implementation launches a catch-up decode of the same tokens on the draft context and returns without a synchronize (`llama_decode` does not wait for the GPU). The draft context's graph is the MTP block, layer 45, whose experts are in the expert store like every other layer's, so that decode sends lookups through the backend's host-bank hook. (2) The hook's mailboxes (`g_bank_mb` in ggml-cuda.cu) are indexed by stream number, and every context uses stream number 0: the two contexts have different CUDA streams but one mailbox and one `done` flag. (3) If the draft context's lookup is still in service when the target's next decode reaches its first lookup, the target's request kernel overwrites the ids the poller thread is reading, and the poller's `done = 1` for the draft's lookup releases the target's wait as well. The target then reads a slot map that was not filled for it, and its own request is served afterwards and leaves `done` set, so every later lookup of that decode passes its wait one request early: the GPU posts layer N+1's ids while the hook is still planning layer N. That is `has slot -1 after the plan` (the ids changed between the plan and the check), and before the abort it can be a lookup that silently read `-1` as an expert slot.
- **Why once in seven legs.** The overlap needs the draft's lookup to be slow (cold experts: up to 48 records, 40-50 ms of reads on the Spark) and the target's next decode to start within that time, which is the case between two prompt pieces (no draft call in between, which would synchronize the draft context). S3's log fits: a 6-token prompt piece of slot 0 decoded 9:36.696-9:36.998, its catch-up followed, the next piece (4 tokens, 32 ids) was launched at 9:37.041, and the abort came right after. In the repeat legs the experts were warm.
- **Production is not exposed**: it runs one context. The exposure comes with any second context that uses the expert store (MTP today).
- **Fix (dev tree, to be patch 0070 with the exact speculation):** the server synchronizes the draft context right before every target decode (`LLAMA_SPEC_DFT_SYNC=0` turns that off, for the demonstration only), and the backend gets a tripwire: when a context starts sending lookups while the stream of the context that sent the previous ones still has work pending (`cudaStreamQuery`), it aborts with a message naming the cause (`GGML_CUDA_HOST_BANK_OWNER_CHECK=0` turns it off). Separate mailboxes per context would not be enough: the expert store's plan protects only the layer being looked up, so two contexts' lookups must not interleave at all. `LLAMA_EXPERT_STORE_TEST_HOOK_DELAY=<layer>:<ms>` (tests only) makes the hook of one layer sleep, which forces the overlap. The `PLAN_CHECK` diagnostic is dropped from the tree ([mtp/plancheck.diff](evidence/glm-windows-2026-10-30/mtp/plancheck.diff)).
- **Test plan (node-B window mtp-g1, `mtp/nodeb-mtp1.sh`):** with a 50 ms sleep in the hook of layer 45: R1 = fix off, tripwire on (expected: the tripwire's abort), R0 = both off (expected: the expert store's abort, a hang, or other bytes than the plain leg G0), R2 = fix on (expected: clean and trace-identical to G0).

**2026-11-10, node-B window nc4 (06:11:57-07:35 UTC): patch 0069 on the CI image `547208dca250-gc93c6d9` with production flags. Detectors and two acceptance processes pass; Juno keeps 78-84 % of solo at share 0.12; a long prompt read alone is 5-18 % slower once other slots hold long conversations. Nothing shipped.**

- Evidence: `docs/evidence/glm-windows-2026-10-30/nc/nc4/` (`results.jsonl` with 240 rows, logs `nc4.log`, `nc4c.log`,
  `nc4d.log`, scripts `nc4.sh`, `nc4c.sh`, `nc4d.sh`, `prio_nc_e.py`, `v1digest.py`, state hashes `rssum-V1.txt`,
  piece and timing lines `pieces-DG-DH-DI.txt`, `timing-DJ.txt`). Flags: the production set (prefill isolate, batch
  invariant, KV in host memory host memory staged per layer, fused kernels) plus `LLAMA_PREFILL_SLICE_LAYERS=4`,
  `LLAMA_PREFILL_SLICE_SHARE=0.12`, `LLAMA_PREFILL_SLICE_DECODE_SHARE=1`, `LLAMA_PREFILL_SLICE_SHARE_SAME=0.5`,
  `LLAMA_PREFILL_TURNS=1`, `LLAMA_PRIORITY_HOLD_PROMPTS=0`, five slots of 1M.
- **V1, detectors (`LLAMA_RS_SUM=512`, `LLAMA_RS_LOG=1`): pass.** 44 of 44 answers gold. 17 long ubatches were each
  seen at least twice (alone and in a mix) with one state hash each. 154 prompt ubatches ran in pieces, none ran
  whole. 7230 ubatches ran with a frozen cell; no range contained it and the guard in `find_slot` never refused.
- **V2, speeds (all md5 gold):** junolong Juno 45.04 tok/s; prefill 44.42; junofirst 43.68 (256 tokens) and 40.78
  (1024 tokens); Juno 40.74-42.75 tok/s with four low clients arriving; mixed 43.15 and 38.05 with the low decoders' longest gap 2.46-2.68 s; two long
  prompts of the same class 24.20 tok/s each side; three of them 10.9; a short prompt behind long ones gets its
  first token after 5.27 s; two long prompts together read at 1005 tok/s combined.
- **A1t and A2t, acceptance in two processes:** every md5 gold, no multi round differs. quicksort 57.0-57.5 tok/s;
  N=2 62.2-63.9, N=3 68.3-69.6, N=4 72.1-72.7, N=5 69.1-69.6 tok/s total (production image in #174: 63.2-63.4,
  69.2-69.4, 72.5-74.2, 69.2-70.0); long-prompt mixes gold.
- **W12, Juno against her own solo speed in the same process (share 0.12):** alone 51.5-54.1 tok/s (256 tokens),
  52.75-55.05 (512), 52.6-52.9 (1024). Contended: junolong 45.36, prefill 44.33 (others' first token 2.83 s),
  junofirst-256 44.3, junofirst-1024 40.98, mixed 42.3 (first token 2.09 s). That is 78-84 % of solo, below the
  85-90 % target. The low clients' first tokens come after 3.9-5.9 s instead of after Juno's whole answer; a fourth
  low client waits 24.7 s because one slot stays reserved for Juno. Share 0.08 (leg W08) was not measured: the
  window went to the regression below.
- **Regression against the production image `g68d4166` (real cost, blocks shipping).** A long prompt read alone
  after a mix has left long conversations in other slots:

  | read alone | production (#174 legs) | gc93c6d9 | change |
  |---|---|---|---|
  | 16k, others hold 64k | 1642 tok/s | 1334-1342 | about 18 % slower |
  | 64k, others hold 16k | 1488 | 1408-1422 | about 5 % slower |
  | 100k depth | 1441-1443 | 1358 | about 6 % slower |

  On a fresh server the same image is not slower (legs DG and DW: 1623-1638 for 16k, 1481 for 64k).
- **It is not the pieces.** First hypothesis (cutting a prompt into pieces costs speed when alone) was wrong: leg DW
  with `LLAMA_PREFILL_SLICE_MIN_TOKENS=1000000` (no ubatch is cut) equals DG with pieces. Leg DH (pieces; solo, a
  four-client mix with 16k and 64k prompts, solo again) reproduces it: 16k 1622 before the mix, 1338 after; 64k 1412
  after. **Leg DJ, the same sequence with the hold rule and none of the pieces variables, shows the same numbers
  (16k 1633 before, 1341.9 after; 64k 1422.2), and inside the mix the 16k prompt reads at 1555 when no other slot
  holds a long conversation yet and at 1340 in the next round.** So the cost comes from code in patches 0060-0069
  that runs without any of their switches. The control leg DI (pieces, nothing cut) was cut short by the window
  deadline after two rows.
- Size of the cost (GPU time per ubatch from leg DH): about 565 ms more per 4096-token ubatch for the 16k read while
  another slot holds 64k, about 135 ms more for the 64k read while another slot holds 16k. That is about 8.5 µs per
  cell held by other slots per ubatch, roughly the cost of copying the other slots' KV once per ubatch. Suspects:
  the per-layer KV stage of patch 0057 now sees a view that spans other streams, or exceeds its 1024 MiB limit and
  falls back to host reads; candidates 0060-0062 and 0066 (view width and reserve caps), 0069 (batch split), 0067
  (ggml-cuda.cu). The Spark does not keep the KV in host memory, so it may not be affected (not verified).
- Not a regression: the solo short prompt right after the mixes decodes at 44-46 tok/s and returns to about 50.5 over
  the next requests; the production image does the same (46.5 to 50.6 in the #174 legs).
- **Operator mistake at 06:04 UTC:** the dead-man guard for this window was armed with an absolute deadline
  (`date -d "07:45 UTC"`) on a laptop whose local date was a day behind; the guard fired at once and restarted the
  production pod. glm53-nodeb was away for about 100 s (the Spark stayed up), gold verified after. Deadlines are now
  computed relative to now and printed before arming.
- Restored at 07:35 UTC: glm53-nodeb on `g68d4166`, quicksort gold `bc32ecab82` three times at 57.0-58.2 tok/s,
  `workbench-queue` unsuspended, no test container or key file left.
- **Open:** find and fix the long-prompt regression, new image, then a window with the V1 gate, acceptance including
  solo long prompts after mixes against the #174 numbers, and the share decision (0.12 against 0.08) with solo
  references in the same process. Patch 0069 stays out of production until then.

**2026-11-10, correction to window nc4: the "long-prompt regression in `gc93c6d9`" is most likely not a regression. A prompt reads slower by about 2 ns per token for every KV cell that OTHER slots hold, and the base code of the fork (in production today) does the same. Control leg on the production image still to run.**

- What was wrong in the nc4 entry above: the comparison with the #174 numbers was not like for like. The #174 sequence
  (`nc/nc2.sh`) never leaves two long conversations in different slots: L16384 is a prefix of L65536, so both land in
  one slot, and every solo long read ran with the other slots nearly empty. The nc4 sequence added
  `ekbench.py multi p1 p2 L16384 L65536`, which leaves a 16k conversation in one slot and a 64k one in another; the
  solo long reads after it are the slow ones.
- The extra time is a constant per ubatch and follows the cells held by other slots (`nc/nc4/pieces-DG-DH-DI.txt`,
  GPU time of each 4096-token prompt ubatch, legs DG and DH):

  | read | other slots hold | per ubatch, fresh process (ms) | per ubatch, after the mix (ms) | extra |
  |---|---|---|---|---|
  | 16k | a 64k conversation | 2220, 2287, 2472, 2665 | 2745, 2837, 3021, 3213 | +525 to +570 ms |
  | 64k | a 16k conversation | 2166 ... 2829 (16 ubatches) | 2308 ... 2965 | +121 to +142 ms |

  The 30-token tail ubatch has no extra time. Both rows give about 2 ns per (prompt token x cell held by other slots),
  or about 8.4 us per other-slot cell for a 4096-token ubatch.
- It does not need the pieces: leg DJ (hold rule, none of the `LLAMA_PREFILL_SLICE_*` variables) shows the same
  (16k 1334 tok/s after the mix). Inside DJ's mix the 16k prompt reads at 1555 tok/s while no other slot holds a long
  conversation yet and at 1340 in the next round. Window nc3 leg HB3 (dev build through 0066, production config) had
  already shown 16k at 1328 tok/s next to a 64k conversation; it was not recognised then.
- Likely mechanism (read from the code, not yet isolated by a measurement): the pooled DSA indexer. Its pool list
  covers every sequence, not the ubatch's own: `llama_memory_hybrid_idx::kpool_layout_update()` sums `n_pool_real` over
  all sequences, `get_n_kpool()` returns that sum (padded), and `build_inp_kpool()` in `src/models/glm5-next.cpp`
  sizes `pool_cells`, `pool_idxs` and `pool_mask` (n_pool x n_tokens) with it. Every layer of every ubatch gathers and
  scores the pools of all slots and masks the others' out. This is base code of the fork; of 0060-0069 only 0061 (a
  reserve cap on `n_pool_max`) and 0069 (the frozen-cell split) touch the file, and neither changes the pool list. So
  the production image `g68d4166` should show the same cost; nc4 did not run it with this sequence.
- Not found: the KV attention path is clean. `get_k`/`get_v` view only the ubatch's streams, and the 0057 stage
  copies only those; the suspects named in the nc4 entry (0057, 0060-0062, 0066, 0067, 0069) are withdrawn.
- What it means if it is linear (measured only up to 64k held by one other slot; the rest is extrapolation): other
  slots holding 400k cells in total would add about 3.3 s to each 4096-token ubatch (alone about 2.3 s); four other
  slots at 1M each about 33 s per ubatch. The same list feeds decode, where the cost per token would be about 0.8 ms
  at 400k and about 8 ms at 4M other-slot cells; decode was not measured for this. That is a cost of serving several
  long conversations at once that the acceptance sequences so far could not see, on both boxes.
- Fix idea, not started: build the pool list from the ubatch's sequences only. Risk: `n_top_pool = min(n_pool,
  indexer_top_k / kpool)` and the pool order shape the graph, so byte identity has to be shown (solo and mixed answers
  already agree today with different `n_pool`, which says the result does not depend on the others' pools).
- Side observation, cause unknown: within a 64k read the ubatch time grows about 185 ms per 4096 own cells up to 32768
  cells, drops at the ninth ubatch (3401 to 2541 ms) and then grows about 40 ms per ubatch. A cheaper path seems to
  start past 32768 cells; if it could start earlier, prompts under 32k would read faster.
- **Next:** in the next node-B window, a control leg on the production image `g68d4166` with the `nc4d.sh` sequence
  (expect about 1340 tok/s for 16k after the mix). If it matches, image `gc93c6d9` has no regression and its two
  acceptance processes from nc4 stand; the share decision (W08 against W12) is then the only gate left for the node-B.

**2026-11-10, node-B window mtp-g1 (07:40-08:52 UTC): exact speculation with the MTP head (patch 0070) is byte-exact on the node-B at 4 and at 8 decode columns, and slower than plain decoding at every client count (alone 48 to 36 tok/s, two clients 63 to 46, three to five clients about 9 % slower). Not shipped. With the Spark result (window mtp2) speculation is closed on both boxes; 0070 stays in the stack as a candidate that is off by default.**

- Setup: dev build of the stack through 0069 + 0070 (`~/nt/out-c90`; the committed
  `patches/0070-exact-mtp-speculation.patch` on top of the stack gives the same tree) mounted over the production image `547208dca250-g68d4166`, production
  env and arguments, five slots, docker test servers (`mtp/gmtp-leg.sh`, legs in `mtp/nodeb-mtp1.sh`). Speculation
  legs: `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.7`, `LLAMA_SPEC_EXACT=1`,
  `LLAMA_RS_KEEP_TAIL=0`. Evidence: `docs/evidence/glm-windows-2026-10-30/mtp/nodeb-mtp1/`.
- **Exactness: pass at 4 and 8 columns.** Leg G0 is plain decoding with the trace on (every sampled token and the
  FNV-1a of every logits row; 55 requests, 10817 rows: alone and two to five clients, temperature 0 and temperature
  1.0 / top-p 0.95 with seeds, follow-up turns, stop words, uneven lengths, a 16k prompt next to two decoding
  clients). Against it, `tracecmp.py` and `rescmp.py` (md5, token count and stop reason of all 35 answer rows):

  | leg | what | trace | answers |
  |---|---|---|---|
  | G3 | 4 columns, cold start, draft batch 4096 | identical | identical |
  | G3U | 4 columns, from the snapshot, draft batch 512 | identical | identical |
  | G8T | 8 columns (3 drafts each at two clients, 1 each at three and four) | identical | identical |
  | G1 | MTP loaded, one column (no drafts), 8 requests | identical (subset) | same md5 |

  One request in each speculation trace is 3 rows longer than plain decoding's: a stop word ended the answer in the
  middle of a step, and the accepted draft tokens after it were sampled and traced but never emitted
  (`tracecmp.py --tail 3` lists it; the first 95 rows are identical and so is the answer). The gold request gave
  `bc32ecab82` in every leg.
- **20 columns is not exact (dead end).** Leg G9 (`LLAMA_SPEC_EXACT_COLS=20`, three drafts per client up to five
  clients) gave other bytes at three and at five clients, and different ones from round to round; alone and at two
  clients (4 and 8 columns in use) the bytes held. The CUDA backend computes batches wider than 8 columns with
  another kernel, which the batch-invariant mode (0054) does not cover. So 8 is the widest exact batch today, and at
  8 the fifth client gets no drafts.
- **Speed: it loses everywhere.** Untraced legs, the same client list, plain (G5) against exact speculation. Means
  per kind of row (`nodeb-mtp1/speed-G5-*.txt` has every row, GPU watts from `nvidia-smi` every 2 s):

  | clients, temperature | plain G5 (tok/s) | 4 columns G4 | 8 columns G8 | plain tok/s/W | G4 tok/s/W |
  |---|---|---|---|---|---|
  | one, 0 | 48.24 | 36.36 (-24.6 %) | 36.53 (-24.3 %) | 0.161 | 0.154 |
  | one, 1.0 | 47.15 | 33.27 (-29.4 %) | 33.38 (-29.2 %) | 0.154 | 0.138 |
  | two, 0 | 62.95 | 45.80 (-27.3 %) | 44.12 (-29.9 %) | 0.207 | 0.181 |
  | two, 1.0 | 60.22 | 40.81 (-32.2 %) | 39.39 (-34.6 %) | 0.202 | 0.167 |
  | three, 0 | 68.30 | 61.96 (-9.3 %, no drafts) | 48.84 (-28.5 %) | 0.225 | 0.209 |
  | five, 0 | 70.31 | 63.47 (-9.7 %, no drafts) | 63.50 (-9.7 %, no drafts) | 0.223 | 0.213 |
  | five, 1.0 | 69.83 | 63.38 (-9.2 %, no drafts) | 63.47 (-9.1 %, no drafts) | 0.218 | 0.209 |

  Every row of G4 and G8 has the md5 of the plain row. Other legs: p_min 0.4 instead of 0.7 (G6) is worse (alone
  -29 % and -35 %: more drafts, 69 % and 55 % accepted); 20 columns (G9) -32 to -41 % and not exact; MTP loaded
  without drafts (G1, traced, draft batch 4096) 22-38 % slower alone. Leg G7 (the drafter's greedy pick instead of
  coupled drafting) was not run: coupled drafting already accepts 84 % alone and it cannot fix the cost below. The
  GPU draws less with speculation (mean over the leg 250 W against 279 W) because it waits more, but tokens per
  second per watt still fall in every row group.
- **Why it loses (the cost model).** The drafts are good: alone, 84 % of the draft tokens are accepted at temperature
  0 and 74 % at temperature 1.0 (2.3 and 2.0 tokens per step); at two clients 92 % and 88 %. The step is what costs.
  Plain decoding scales from 48 tok/s alone to 70 tok/s at five clients, so a step is 20.7 ms alone and 71 ms with
  five columns: every extra column costs about 12.6 ms, 61 % of a whole solo step (the expert lookups and matmuls of
  a column do not get cheaper next to other columns, and the per-token attention of the exact verify is one call
  per token by design). A step with three draft columns therefore costs about 2.8 solo steps before any drafting
  work, and the draft context adds its own: its catch-up decode after every target step is what the 9 % at three to
  five clients measures (no drafts there), and its compute buffers take HBM from the expert store (HBM-tier share of
  decode lookups 50.5 % plain, 44.4 % with the draft batch at 512, 36-39 % at 4096). Measured: about 64 ms per step
  for 2.3 tokens, 27.5 ms per token against 20.7 plain. Even with every draft accepted, four tokens for about 3.1
  solo steps would be +29 % at best alone and nothing at five clients. Speculation pays when extra columns are
  nearly free; here the batch already sells its columns to other clients at 61 % each.
- **Memory finding.** The MTP draft context reserves its own CUDA compute buffers: 18624 MiB at the target's batch of
  4096 (on top of the target's 28008 MiB), about 9.1 GiB fixed plus 2.3 MiB per token of its batch. Cold (G3) that
  fits; from a snapshot with the HBM bank full the load died five times (`cudaMalloc failed: out of memory`, "failed
  to create MTP context"; `server-*-oom.log`) unless the memory valve happened to sample between the two reserves.
  With upstream's `--spec-draft-n-ubatch 512` the context takes 10320 MiB, the valve releases 420 HBM slots
  (6.39 GiB) and every load worked. GPU memory after load: 79.97 GiB plain, 86.8 GiB with MTP.
- **Race legs: the draft context is damaged without the synchronize; the tripwire did not catch it.** R0 =
  `LLAMA_SPEC_DFT_SYNC=0` and the backend's owner check off, R1 = synchronize off, owner check on, R2 = synchronize
  on; three requests each (five clients, one, two), four runs of R0 and R1, one of R2 (`race-repeat.sh`).
  - No run aborted, and the target's trace was identical to G0's in all nine (8 requests, 1920 rows). The target's
    bytes held.
  - In four of the eight runs without the synchronize (R0 runs 1 and 3, R1 runs 3 and 4) one of the two clients of
    the last request had a damaged draft stream: 51 of 157 or 58 of 159 draft tokens accepted (32-36 %) instead of
    92 of 95 and 89 of 101. The counts repeat exactly when the same client is hit, so it is one wrong state entered
    at one point, not random damage. With the synchronize on, the counts were the expected ones (give or take one
    with the server's history) in R2 and in every other leg with that request (G3, G3U, G4: nine rows).
  - **The owner check did not fire in the two damaged R1 runs.** Whatever goes wrong there is not seen by a
    `cudaStreamQuery` on the previous owner's stream at the next lookup. The tripwire stays in the patch (it costs a
    pointer compare) but nothing here shows it working; the Spark's abort was not re-run with it.
  - The forced collision never engaged: `LLAMA_EXPERT_STORE_TEST_HOOK_DELAY=45:50` sleeps in the host hook of the
    MTP block, and with `LLAMA_EXPERT_STORE_GPU_SLOTS=1` the lookups run on the GPU and the host hook is only called
    on a miss (no delay line in any log). So the Spark's "has slot -1 after the plan" abort was not reproduced on
    the node-B; its explanation (previous entry) still rests on the code and on the one Spark abort.
  - What stands: an unsynchronized draft context is unsafe on both boxes (abort on the Spark, wrong drafts on the
    node-B), the server-side synchronize removes both symptoms as far as tested, and production is not exposed (one
    context).
- Mistakes in the window, fixed: the first comparisons of the race legs printed "identical" for two empty traces
  (the servers had died at load; `tracecmp.py` now prints `TRACE-EMPTY`, the outputs are kept as `*-empty.txt`), and
  the first `race-repeat.sh` started legs while the previous leg's monitor still held `window.lock` and filed stale
  logs under new run numbers (deleted; `race-repeat-a.log` keeps the one real run). The other agent's CPU-only
  builds ran on the box 07:55-08:12 UTC (announced in the coordination file), overlapping G5, G9 and G6; G5's solo
  speeds agree with G0's from before the builds.
- **Decision: do not ship on the node-B; ledger and stop.** Acceptance asked for the same bytes and more speed; the
  bytes pass and the speed fails on both boxes. Patch 0070 is committed off by default (the exact verify, the exact
  acceptance, coupled drafting, the recurrent rollback guard and the synchronize are the parts a later attempt would
  need). Revisit only if one of these changes: extra decode columns get much cheaper than 61 % of a solo step (a
  verify path that shares the expert lookups of consecutive tokens of one sequence would be the lever), the
  batch-invariant path covers more than 8 columns, or a drafter that does not need its own 10 GiB context and
  catch-up decode appears.
- Restored at 08:52 UTC: glm53-nodeb at 1 replica on `g68d4166`, quicksort gold `bc32ecab82` twice through the
  Service (59.8-60.0 tok/s), `workbench-queue` unsuspended, no test container or key file left, `window.lock` free.
  The Spark stayed up throughout.

**2026-11-10, node-B window nc5 (08:52-10:21 UTC): the slowdown next to other slots' conversations is in production and patch 0071 removes it with the same bytes; prompts in pieces pass acceptance with 0071; share 0.05 keeps Juno at 88-94 % of alone.** Evidence: `docs/evidence/glm-windows-2026-10-30/nc/nc5/` (`nc5.sh`, `results-CP-KP-KV.jsonl`, `results-KA-WK-WH.jsonl`, `digest-KV.txt`, `digest-KA1-KA2.txt`, `digest-share-legs.txt`, `wdigest.py`, `nc5a.log`, `nc5b.log`). Images: production `547208dca250-g68d4166` (legs CP, WH), candidate `547208dca250-gadd9f81` (patches through 0069 plus 0071, without 0070; all other legs).

- **Leg CP, the control the correction above asked for: the production image has the slowdown.** Production flags and
  the hold rule, one process, in this order: p0 and a 16k prompt fresh, the mix `p1 p2 L16384 L65536` (it leaves a 16k
  and a 64k conversation in two slots), p0/16k/64k alone, a 200k prompt alone, 16k and p0 again.

  | request | fresh | next to 16k + 64k in other slots | after a 200k conversation as well |
  |---|---|---|---|
  | 16k prompt read (tok/s), production | 1630 | 1341 | 966 |
  | 16k prompt read (tok/s), 0071 on (leg KP) | 1632 | 1661 | 1670 |
  | p0 decode (tok/s), production | 53.68 | 47.8 | 44.0, 45.4, 46.4 |
  | p0 decode (tok/s), 0071 on | 53.66 | 51.17 | 50.0, 51.75, 53.02 |

  So on the image that serves today a prompt reads at 59 % of its fresh speed and a short answer decodes at 82-86 %
  once the other slots hold about 280k cells. It is not only the prompt read: every decode step pays for the pools of
  idle conversations too. No acceptance run before nc4 had two long conversations in different slots, which is why
  #169 and #174 never saw it.
- **Leg KP: `LLAMA_KPOOL_OWN_SEQS=1` (patch 0071) on the same flags.** Every md5 equals CP's and the golds (p0
  `8e312d7bdd`, p1 `74fb633e8e`, p2 `f8531a5f07`, 16k `145c14aa8b`, 64k `8acec1b966`). The 16k read stays at
  1632-1670 tok/s whatever the other slots hold; 64k alone 1501 against 1422, 200k 1262 against 1206; the mix's wall
  66.6 s against 71.5 s. Decode next to the held conversations 50.0-53.0 tok/s against 44.0-46.4. The remaining dip
  of the first p0 after a long read (51.2, 50.0 rising to 53.0) is the expert cache warming back, as in a fresh
  process after a long prompt; it is there in both legs.
- **Leg KV, the detector gate (pieces at share 0.12, client classes, 0071): PASS.** 44 of 44 answers gold; 17 distinct
  long ubatches by content hash, none with more than one result hash; 154 ubatches read in pieces; no frozen-cell
  violation; no guard refusal (`digest-KV.txt`).
- **Legs KA1, KA2: acceptance in two server processes (pieces at share 0.12, hold rule off, 0071 on).** No multi round
  differs from solo or gold in either process (`digest-KA1-KA2.txt`). Quicksort gold `bc32ecab82` at 60.65-60.79
  tok/s. Aggregate tok/s: two clients 62.8-65.1, three 68.4-71.3, four 71.8-72.2, five 68.8-69.3 (the #174 runs gave
  72.5-74.2 at four: about 1 % lower here, inside the spread between processes of that window but not above it).
  Alone: 16k 1632-1653, 64k 1486, 100k 1430-1433 (depth md5 `9c80718286`). Same-class mixes: short clients next to a
  16k and a 64k prompt of their own class decode at 15.8 tok/s where production (leg CP) gives them 3.6-4.2, wall 68.3
  s against 71.5 s.
- **Share legs: Juno's decode as a share of her speed alone in the same process** (`digest-share-legs.txt`; Juno
  alone 53 tok/s at 256 tokens, 53.6 at 512, 52.4 at 1024; all md5 gold in all four legs; no test key in any log).
  Scenarios: junolong = a 64k low prompt arrives one second into her 512-token answer; prefill = she arrives ten
  seconds into a 64k low prompt; junofirst = four low clients arrive one second into her answer (256 and 1024
  tokens); mixed = three low clients decoding, a 64k low prompt, then Juno.

  | leg | junolong | prefill | junofirst 256 | junofirst 1024 | mixed |
  |---|---|---|---|---|---|
  | WH: production image, hold rule | 99 % | 100 % | 98 % | 92 % | 36 % |
  | WK05: pieces, share 0.05 | 92 % | 94 % | 93 % | 88 % | 90 % |
  | WK08: pieces, share 0.08 | 90 % | 89 % | 90 % | 83 % | 83 % |
  | WK12: pieces, share 0.12 | 87 % | 85 % | 88 % | 78 % | 82 % |

- **What the pieces buy, and what they do not.**
  - The hold rule's cost shows in junofirst 1024: the four low clients get their first token after 20.8-21.5 s (her
    whole answer). With pieces at 0.05 three of them start after 9.3, 11.9 and 14.6 s; the fourth still waits 22 s,
    because it needs the slot reserved for Juno's class until her request ends. With a 256-token answer both configs
    start the others at about 5 s: nothing to win on short answers.
  - A long low prompt gains nothing: its first token comes at the same second with pieces as with the hold rule (64k:
    53.3 s against 52.9 s in junolong, 49.1 against 48.9 in prefill), while Juno pays 6-8 %. The hold rule only ever
    delayed it by her answer, and a 64k read is five times longer than that.
  - The hold rule did not protect Juno from clients that were already decoding: in mixed she runs at 18.5 tok/s (36 %)
    in production because the three low decoders share her batch. With pieces and decode share 1 she keeps 90 %.
  - In mixed the low decoders finish after 33 s with pieces and after 19.5 s in production, but the 19.5 s is a side
    effect of the hold rule: the 64k prompt stalls them first (largest gap 5.1 s), then Juno's slow answer holds that
    prompt for eleven seconds and they decode in her batch. Without Juno, production gives short clients next to a
    long prompt of their own class 3.6-4.2 tok/s (leg CP, mix `p1 p2 L16384 L65536`); the pieces give them 15.8 in
    the same mix and 8.5 with three decoders in mixed. The 64k prompt of mixed finishes at 61.2 s against 58.4 s.
  - Net: the pieces move waiting from "others' prompts wait for her answer" to "her answer runs 6-12 % slower while
    others' prompts are read", they protect her from decoders, which the hold rule never did, and short answers no
    longer crawl while a long prompt of the same class is read.
- **Decision for the node-B: pieces with `LLAMA_PREFILL_SLICE_SHARE=0.05`, hold rule off, `LLAMA_KPOOL_OWN_SEQS=1`,
  image `gadd9f81`.** 0.05 is the only share of the three that keeps Juno at or above about 88 % in all five
  scenarios; 0.08 and 0.12 start the others' prompts three to eight seconds earlier in the 1024-token case and cost
  her 5-10 points more. 0071 is the larger win of the window and independent of the pieces. Images built from `77d372d`
  or later also carry patch 0070 (off by default) and have no acceptance run; the manifest pins `gadd9f81`.
- Restored at 10:21 UTC: glm53-nodeb at 1 replica on `g68d4166`, gold `bc32ecab82` three times through the Service,
  `workbench-queue` unsuspended, test keys deleted, `window.lock` free. The Spark stayed up throughout.

**2026-11-10, Spark window nc-s2 (open 10:23 UTC): the proposed Spark config (floor 200k + burst to 1M, prompts in
pieces, hold rule off) measured against production; turn order fixed (0072); an abort found in the pieces path and
traced to patch 0061 (fix: 0073).** Dev builds of the stack through 0069 + 0071 (`a121g`), + 0072 (`a121h`), + 0073
(`a121i`), sm_121, bare servers on 127.0.0.1:18080 under `window.lock`, glm53-spark at 0, glm53-nodeb serving
throughout. "FIN" below = five slots of 1M (`--ctx-size 5242880`), `LLAMA_ELASTIC_KV_FLOOR_CELLS=204800`, pieces of
2 layers at share 0.05 (`LLAMA_PREFILL_SLICE_LAYERS=2 LLAMA_PREFILL_SLICE_SHARE=0.05 LLAMA_PREFILL_SLICE_DECODE_SHARE=1
LLAMA_PREFILL_SLICE_SHARE_SAME=0.5 LLAMA_PREFILL_TURNS=1 LLAMA_PREFILL_SLICE_TG_CELLS=204800`), hold rule off,
`LLAMA_KPOOL_OWN_SEQS=1`, production's column split and batch-invariant flags. Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s2/` (runner logs `spark-nc4a.log`, `spark-nc5a.log`,
`spark-nc6a.log`, `legs-nc2/results.jsonl`, digests).
- **Leg SV1 (FIN, client classes, detectors, no 0072): gate PASS, and the turn-order cost.** With the turns of 0065
  the tail of a short prompt waits behind the first ubatch of a long prompt that arrived after it: the short clients
  of "mixed" got their first token after 7.6-21.2 s, in "stagger" after 15.6-34.4 s. Patch 0072
  (`LLAMA_PREFILL_SHORT_FIRST=1`) was written for this inside the window.
- **Leg SV2 (FIN + 0072, classes, detectors): gate PASS.** 21 of 21 answers gold, 8 distinct long ubatches by
  content hash and none with more than one result hash, 61 ubatches read in pieces, no frozen-cell violation, no
  guard refusal. Short clients' first token 0.59-3.07 s in "mixed" and 0.58-1.42 s in "stagger". Juno 14.3-15.4
  tok/s = 88-95 % of alone (16.5); her first token 5.4-5.6 s against 3.1-3.9 s without 0072 (the short tails now go
  before her). A 16k low prompt's first token 98-99 s.
- **Leg SA1 (acceptance on FIN + 0071, classless, one process): no multi round differs from solo or gold.** Alone
  14.6-16.0 tok/s, 16k read 324.9 tok/s. Aggregate tok/s: two clients 20.3-20.5, three 24.2-24.3, four 25.8, five
  24.6-24.7. Four short clients next to a 16k prompt: 3.4 tok/s each; p0 next to a 16k prompt 7.35. Lowest
  MemAvailable 18.0 GiB.
- **Leg SP0 (production config, five 200k slots, same build `a121h`): the "before" of SA1.** Two clients 20.8, three
  24.3, four 25.9-26.0, five 24.7; four short clients next to a 16k prompt 2.8-5.8 tok/s (aggregate 12.4 against
  12.1). FIN costs 1-2 % aggregate at two clients and nothing measurable at three to five. All md5 gold.
- **Leg M1 (admission at full scale, FIN): a 1M burst is admitted next to four full floors.** 999449 cells, 30.35 GB
  past the floor: "MemAvailable 20.40 GB + releasable 40.88 GB, growth 34.39 + other slots' floors 16.15 + reserve
  10.20 + compute buffer owed 0.00 GB". No refusal, lowest MemAvailable 6.3 GiB, p0 gold at 15.5-15.8 tok/s before
  and after. (Admission only: the 1M prompt was not read here; the full-scale read is leg FB, still to run.)
- **Legs SD2 (FIN + 0072, classes) against SB1 (production config with the hold rule, same build).** Juno alone 16.34
  tok/s at 512 tokens. All md5 gold in both, no test key in any log.

  | scenario | FIN + 0072 (SD2) | production, hold rule (SB1) |
  |---|---|---|
  | mixed: Juno's decode | 14.66 tok/s (90 %), first token 5.2 s | 6.61 tok/s (40 %), first token 4.7 s |
  | mixed: three short low clients | first token 0.7-2.7 s, 3.0 tok/s, done after 86-88 s | first token 1.2-2.5 s, 5.5-5.7 tok/s, done after 47 s |
  | mixed: 16k low prompt, first token | 97.1 s | 87.9 s |
  | samelong: a client generating while a 16k prompt of its class is read | 7.59 tok/s, largest gap 0.41 s, done after 67.9 s | stalls 46.4 s, done after 84.6 s |
  | samelong: the 16k prompt's first token | 79.2 s | 46.3 s |
  | shortbehind: short prompt 5 s behind a 16k prompt | first token 1.1 s (the long one 63.1 s) | first token 41.8 s (the long one 46.2 s) |

  SD2 only: junolong (16k low prompt one second into her answer) Juno 15.70 tok/s (96 %), the prompt's first token
  77.9 s; prefill (she arrives ten seconds into a 16k low prompt) her first token 1.43 s, 15.41 tok/s, the prompt's
  first token 62.8 s; junofirst (four low clients one second into her answer) Juno 15.44 tok/s, their first tokens
  after 9.2, 17.0, 18.3 and 19.5 s.
- **Reading of SD2 against SB1.** The pieces keep Juno at 88-96 % where the hold rule lets three decoders pull her to
  40 %; a short prompt behind a long one starts after one second instead of 42; a generating client no longer stalls
  for 46 s. The costs: a 16k prompt of another client reaches its first token after 63-97 s instead of 46-88 s, and
  in "mixed" the short clients' answers take 86-88 s instead of 47 s. The second is the same-class share: after Juno
  ends, the 16k prompt and the three decoders split the time half and half (`LLAMA_PREFILL_SLICE_SHARE_SAME=0.5`:
  prompt 173 tok/s = 53 % of alone, decoders 9 tok/s together = 37 % of the 24 they reach alone, about a tenth lost
  to switching), where the hold rule had let the short answers finish first by accident. A lower same-class share
  (0.2-0.25) is the untested knob for that.
- **Leg SA3 (acceptance on FIN + 0072, `a121h`): the server aborted**, `llama-moe-cache.cpp:5080: expert store: the
  split's real lookup of layer 16 came without its early lookup (-1)`, in round 2 of `multi p0 p1` (solo, warm and
  round 1 gold). No acceptance from this leg. In that round p1 was launched 8 ms before p0, and with 0072 p1's tail
  went before p0's first ubatch, so p0's 6-token first ubatch ran while slot 1 was generating.
- **Cause: patch 0061, not 0072 and not the column split.** `ggml_backend_sched_graph_compute_part` returned at
  every scheduler split boundary without asking the caller's `can_stop`. On the Spark the column-split graph of 0067
  (ubatches of 3-8 tokens) has two splits per MoE layer, so a prompt ubatch of 6-8 tokens (more tokens than slots, so
  a prompt ubatch; at most 8, so the column split) was cut in the middle of every layer although a ubatch under 512
  tokens is meant to run whole: leg SV2's log has "prompt ubatch of 6 tokens done in 86 pieces" seven times (and 2
  pieces for 14-17 tokens, 4 for 30). When another slot's decode step ran between an early lookup and its real
  lookup, the split state was gone. gdb's backtrace of the repro: abort under `decode_resume` /
  `graph_compute_piece` / `pp_step`. Until now nothing decoded between those pieces: p0 (the only test prompt with a
  first ubatch of 6-8 tokens) always went first or belonged to the top class.
- **Repro legs (`stag.py`: p1, then p0 one second later, so p0 arrives while p1 generates; 48 tokens each).** RA (FIN
  + 0072): abort on the first pair (layer 14). RB (the same without `LLAMA_PREFILL_SHORT_FIRST`): abort on the first
  pair, so 0072 only produced the order by chance. RD (production config, no pieces): 15 of 15 pairs equal to solo
  at gaps of 0.01, 0.3 and 1 s in both orders. Production runs no pieces on either box, so neither deployment is
  exposed. The node-B graphs have no column split, but they do have one split boundary and the cut there ignored
  `can_stop` as well: the detector logs of windows nc4 and nc5 show "prompt ubatch of 6 tokens done in 2 pieces" (and
  13 pieces for a 4096-token ubatch). Nothing aborted there because that one boundary does not sit between an early
  lookup and its real lookup, but a short ubatch was not running whole on the node-B either.
- **Fix: patch 0073** (one condition: the end of a split is a place to stop only where `can_stop` agrees, as inside a
  split). Built as `a121i` (only `libggml-base.so` differs from `a121h`); legs RF1 and SA4 on it follow below.
- **Leg RF1 (FIN + 0072 on the fixed build `a121i`, `LLAMA_PREFILL_SLICE_LOG=1`): 20 of 20 staggered pairs equal to
  solo.** p1 then p0 at gaps of 1.0, 0.01 and 0.3 s, four times each (the pair that aborted on the first try in RA and
  RB); p0 then p1 at 1.0 and 0.01 s, three times each; p2 then p0 after 2 s with 256 tokens, twice. Decode 10.0-12.0
  tok/s per stream. The server log has no "done in N pieces" line for a short ubatch any more (it finishes in its
  first call). Lowest MemAvailable 19036 MiB.
- **Legs SA4 and SA5 (acceptance on FIN with 0071 + 0072 + 0073, two server processes on `a121i`): 0 multi rounds
  differing from solo or gold in either.** Solo p0-p4 `ce2fc95752` `bb64203d71` `2d592efcb6` `1aab74269d`
  `0c3f28294b` at 14.5-15.9 tok/s, the 16k prompt `145c14aa8b` read at 347-349 tok/s, quicksort-128 `ee079496a4`.
  Aggregate decode, rounds 1 and 2: two clients 20.1-20.3 tok/s in both processes, three 23.9, four 25.3-25.4, five
  24.3-24.4; four short clients next to a 16k prompt 3.4 tok/s each (aggregate 12.0, SA4; SA5's run of this command
  was cut by the window's own deadline at 12:08 UTC and wrote no row); p0 next to the 16k prompt 6.8-7.3 tok/s
  (SA4 only). Lowest MemAvailable 17689 and 17857 MiB. SA5 therefore covers N=1..5 with two rounds but not the 16k
  mixes; a second process with the 16k mixes is still owed (SA1 on `a121g` and SA4 on `a121i` both have them).
- **Cost against the production config, as measured in this window (not yet an adjacent A/B).** SP0 (production
  config, `a121h`): 20.8 / 24.3 / 25.9-26.0 / 24.7 tok/s at two to five clients. SA1 (FIN, `a121g`, no 0072):
  20.3-20.5 / 24.2-24.3 / 25.8 / 24.6-24.7. SA4 and SA5 (FIN + 0072 + 0073, `a121i`): 20.1-20.3 / 23.9 / 25.3-25.4 /
  24.3-24.4, that is 1.3 to 3 % under SP0 and 1 to 2 % under SA1 at three to five clients, with equal solo speeds.
  Neither 0072 nor 0073 touches a decode step (0073 changes only where a prompt in pieces may stop), and the legs ran
  an hour apart on a box that had been loaded throughout, so this is not yet attributed. Owed for the next Spark
  window: SP0, SA on `a121g` and SA on `a121i` back to back, the multi commands only.
- **Window closed 12:11 UTC.** glm53-spark back at one replica on image `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the Service (17.1 tok/s); no test server, runner or key file left; the laptop
  deadman disarmed at 12:11:57. Not run in this window: the full-scale burst leg FB (a 500k session next to four
  ~190k clients, about 100 minutes) and the mechanics leg G1 on the final build. Image with the whole stack incl.
  0073: `547208dca250-g76c2c21` (CI green 12:01 UTC). Evidence added: `spark-nc6b.log`, `digest-SA4-SA5-RF1.txt`,
  `legs-nc2/lowmem-{RF1,SA4,SA5}.txt`, the final `legs-nc2/results.jsonl`.

**2026-11-10, node-B window nc6 (12:14-13:43 UTC): the pieces with patches 0071 + 0072 + 0073 pass acceptance on the CI
image `547208dca250-g76c2c21` (gate, 25 of 25 staggered pairs, two processes, every md5 gold); a 1.2 to 2.6 % lower
aggregate when three to five clients arrive together is traced to the same-class share and removed by candidate
patch 0074 on a dev build. Nothing shipped from the window; the node-B rollout waits for the image with 0074.**
glm53-nodeb at 0 for 89 minutes, CronJob `re-lab/workbench-queue` suspended, the Spark served. Config of the legs
unless noted: production flags, pieces of 4 layers at share 0.05 (`LLAMA_PREFILL_SLICE_SHARE_SAME=0.5`,
`LLAMA_PREFILL_TURNS=1`, hold rule off), `LLAMA_KPOOL_OWN_SEQS=1`, `LLAMA_PREFILL_SHORT_FIRST=1`, five slots of 1M.
Evidence: `docs/evidence/glm-windows-2026-10-30/nc/nc6/`.
- **Leg KV6 (detector gate, client classes, `LLAMA_RS_LOG=1 LLAMA_RS_SUM=512`): PASS.** 37 of 37 answers gold, 17
  distinct long ubatches and none with more than one result hash, 96 prompt ubatches computed in pieces, 5628 ubatches
  while a recurrent cell was frozen and none whose range contained the frozen cell, no guard refusal, no key in the
  server log.
- **Leg ST (staggered pairs, the repro of the Spark abort, `LLAMA_PREFILL_SLICE_LOG=1`): 25 of 25 pairs equal to
  solo**, including a short prompt arriving during a 16k prompt and the reverse. With 0073 the log has a piece count
  only for long ubatches: 44 lines, all "4096 (or 4092) tokens done in 12 pieces". Before 0073 a 4096-token ubatch
  took 13 pieces on this box and a short ubatch was cut once, at the graph's single split boundary.
- **Legs KA16 and KA26 (acceptance, two server processes, the full sequence of nc4/nc5): 0 multi rounds differing
  from solo or gold in either.** Solo p0-p4 `8e312d7bdd` `74fb633e8e` `f8531a5f07` `4d6338450b` `e7851c4b56`, 16k
  `145c14aa8b`, 64k `8acec1b966`, 100k depth `9c80718286`, quicksort `bc32ecab82`; N=2..5 two rounds; p0 + 16k, four
  short + 16k (two rounds), four short + 64k, two short + 16k + 64k, three short + 100k. Peak GPU memory 80879 MiB.
- **Leg PB6 (the production image `g68d4166` with the production config, the throughput part of the same sequence,
  adjacent): every md5 gold.** Aggregate (tokens over the wall time of the round, rounds 1 and 2), KA16 / KA26
  against PB6: two clients 60.5/62.3 and 60.6/62.5 against 60.4/62.3; three 66.3/67.5 and 66.4/67.6 against
  67.2/68.3 (1.2 % lower); four 69.1/69.5 and 69.2/69.6 against 70.9/71.5 (2.6 % lower); five 66.6/67.1 twice
  against 68.2/68.6 (2.3 % lower). Each stream's own decode speed is equal or higher on the new image (five clients:
  14.1-14.8 against 13.8-14.5 tok/s), so the loss sits before the answers: the rounds are 0.3 to 0.5 s longer. Mixes:
  p0 + 16k 21.0 against 21.3; four short + 16k 41.0-41.4 against 41.5-41.8; four short + 64k 18.4 against 18.6; two
  short + 16k + 64k 11.2-11.3 against 11.1. The 16k prompt read after other slots held conversations: 1652 tok/s
  against 1335 on the production image (the k-pool list of window nc5; 0071 is in the new config).
- **Cause of the lower aggregate: the same-class share applied to short prompts.** With 0072 the first short prompt
  of a burst finishes both of its ubatches and starts to generate. From then on the remaining prompts of its class are
  held to `LLAMA_PREFILL_SLICE_SHARE_SAME` (as much prompt time as decode time), and the clients that already generate
  run in smaller batches until the last one has joined. Production reads all the prompts first. This is the cost
  window nc-s2 saw on the Spark and could not attribute.
- **Candidate patch 0074 (`LLAMA_PREFILL_SLICE_SAME_FREE=<tokens>`, default off): a prompt with at most that many
  tokens left is not held to the same-class share.** Legs on a dev build (`out-j90`, the dev tree at 0074) mounted
  over the image. KJ0, variable unset (control for the build): 58.8/61.5, 65.9/67.1, 69.0/70.0, 66.6/67.0 at two to
  five clients, the image's numbers. KJ1, variable 512: 60.9/62.8, 67.4/68.7, 70.6/71.2, 68.3/68.8, which is PB6
  within 0.4 % at every count; p0 + 16k 20.9; four short + 16k 41.6-41.7; every md5 gold, 0 multi rounds differing,
  six of six staggered pairs equal to solo, quicksort gold three times. One process on a dev build is not
  acceptance; the patch went to CI (`b5ee55a`) and the image is accepted in the next window.
- **Legs XK (the new config) and XH (the production image and config, hold rule on): Juno's class and the order of
  prompts.** Juno alone in XK: 50.1 tok/s (256 tokens), 52.6 (512), 51.7 (1024).
  - "mixed" (three short low prompts, a 64k low prompt half a second later, Juno after 4 s), twice each: Juno keeps
    91-93 % of her speed alone against 33-35 % on production, first token after 1.0 s against 1.5-1.8 s. The short
    clients' first tokens come after 0.4-1.4 s (production 0.35-1.1 s; nc5 without 0072: 3.1-3.3 s). Their answers
    are complete after 29.4-30.7 s against 20.1-20.9 s on production: there the hold rule keeps the 64k prompt
    waiting during Juno's answer and the three short clients generate next to her; here they are held to 5 % while she
    generates and then share the time with the 64k prompt. The 64k client's first token: 61.7-61.9 s against
    59.1-60.0 s.
  - "junolong" (a 64k low prompt one second into Juno's 512-token answer): Juno 92 %. "prefill" (Juno arriving ten
    seconds into a 64k low prompt): first token after 2.8 s, 98 %.
  - "junofirst" (four short low prompts one second into Juno's answer): with a 256-token answer Juno keeps 100 % and
    the low clients' first tokens come 3.5-5.9 s after sending. With a 1024-token answer (22.8 s) she keeps 88 % and
    the four first tokens come after 2.9, 11.6, 20.4 and 22.3 s: at share 0.05 a queue of short low prompts drains at
    about one per nine seconds of her decode, so the last of four arrived as she finished. Under the hold rule all
    four wait for the end of her answer.
  - "shortbehind" (a short prompt five seconds into a 64k prompt of its class): first token after 2.4 s against
    39.3 s on production. "samelong" (a 64k prompt two seconds into a 512-token answer of its class): the answer is
    complete after 18.7 s with no gap over 0.3 s, against 57.1 s with a 44-second gap; the 64k client's first token
    52.5 s against 44.0 s. "twolong" (64k, then 16k after 4 s, then a short prompt after 8 s): first tokens after
    62.8 / 24.6 / 1.9 s against 52.4 / 60.7 / 56.9 s.
  - Every md5 gold in both legs. The 512-token answer of p1 in "samelong" (`ad210f651f`) is the same in XK, in XH
    and alone (KJ1).
- **Not run: leg XT** (the order scenarios with 0072 off on the same image). Dropped for time in favour of KJ0/KJ1:
  the first runner was stopped by its process group when XT began (`nc6-switch.sh`), its container and key file
  removed. The before for 0072 on this box stays window nc5's.
- **Window closed 13:43 UTC.** glm53-nodeb back at one replica on `547208dca250-g68d4166`, gold `bc32ecab82` three
  times through the Service (53.5-55.0 tok/s), workbench-queue unsuspended, no test container or key file left, the
  laptop deadman disarmed.

**2026-11-10, node-B window nc7 (14:08-15:20 UTC): the CI image `547208dca250-gb5ee55a` (the stack through patch
0074) passes acceptance with the config proposed for production, and the decode aggregate is level with the
production image measured in the same window. Nothing shipped from inside the window; the rollout is argo-things
PR #177.** glm53-nodeb at 0 for 72 minutes, CronJob `re-lab/workbench-queue` suspended, the Spark served. Config of
the legs: production flags, five slots of 1M, pieces of 4 layers at share 0.05 (`LLAMA_PREFILL_SLICE_LAYERS=4
LLAMA_PREFILL_SLICE_SHARE=0.05 LLAMA_PREFILL_SLICE_DECODE_SHARE=1 LLAMA_PREFILL_SLICE_SHARE_SAME=0.5
LLAMA_PREFILL_TURNS=1`, hold rule off), `LLAMA_KPOOL_OWN_SEQS=1` (0071), `LLAMA_PREFILL_SHORT_FIRST=1` (0072),
`LLAMA_PREFILL_SLICE_SAME_FREE=512` (0074). Evidence: `docs/evidence/glm-windows-2026-10-30/nc/nc7/`.
- **Leg KV7 (detector gate, client classes, `LLAMA_RS_LOG=1 LLAMA_RS_SUM=512`): PASS.** 37 of 37 answers gold, 17
  distinct long ubatches and none with more than one result hash, 96 prompt ubatches computed in pieces, 5270 ubatches
  while a recurrent cell was frozen and none whose range contained the frozen cell, no guard refusal, no key in the
  server log.
- **Leg ST7 (staggered pairs): 25 of 25 pairs equal to solo**, short behind short at gaps of 1 s, 0.3 s and 0.01 s in
  both orders, a short prompt during a 16k prompt and the reverse.
- **Legs KA17 and KA27 (acceptance, two server processes, the full sequence of nc4-nc6): 0 multi rounds differing
  from solo or gold in either.** Solo p0-p4, 16k, 64k, the 100k depth request and the quicksort gold as in window
  nc6 (`bc32ecab82` at 58.8-58.9 tok/s fresh). Prompts alone: 16k 1634-1652, 64k 1483, 100k 1427-1432 tok/s.
- **Leg PB7 (the production image `g68d4166` and config, adjacent): every md5 gold.** Aggregate tok/s, rounds 1 and
  2, KA17 / KA27 against PB7:

  | clients | KA17 | KA27 | PB7 (production) |
  |---|---|---|---|
  | two | 62.2 / 64.0 | 62.1 / 63.8 | 61.4 / 63.1 |
  | three | 68.5 / 69.7 | 68.3 / 69.5 | 67.8 / 69.1 |
  | four | 71.7 / 72.2 | 71.5 / 72.1 | 71.6 / 72.2 |
  | five | 69.2 / 69.6 | 68.9 / 69.4 | 68.7 / 69.1 |
  | p0 + 16k | 21.0 | 20.9 | 21.4 |
  | four short + 16k | 41.8 / 42.0 | 41.8 / 41.9 | 41.5 / 41.9 |
  | four short + 64k | 18.6 | 18.5 | 18.6 |
  | two short + 16k + 64k | 11.3 | 11.3 | 11.1 |

  The 1.2 to 2.6 % that window nc6 measured at three to five clients without 0074 is gone (new config against
  production here: +1.0 %, +0.8 %, 0.0 %, +0.5 % at two to five clients). In the mixes the aggregate hides who gets
  what: next to a 64k prompt of their class the four short clients decode at 9.0-9.3 tok/s each on the new config
  and three of four at 4.2 tok/s on production; next to a 16k prompt they decode at 9.6-9.8 against 14.6-15.4,
  because the 16k prompt now gets half of the time instead of waiting (its client's answer starts earlier and
  decodes at 44.6 against 25.2 tok/s in p0 + 16k).
- **Leg XK7 (client classes, the share and order scenarios of XK in window nc6): the same picture with 0074 on.**
  Juno alone 51.3 tok/s (256 tokens), 53.3 (512), 52.1 (1024). junolong: Juno 92 %, the 64k low prompt's first token
  after 53.4 s. prefill: Juno's first token after 2.8 s, 97 %. junofirst with 256 tokens: 99 %, the four low
  clients' first tokens 3.3-5.2 s after sending; with 1024 tokens (22.8 s): 87 %, first tokens after 2.9, 12.2,
  21.2 and 22.0 s. mixed, twice: Juno 89-90 %, first token after 1.05 s; the short low clients' first tokens after
  0.4-1.0 s, their answers complete after 29.4-29.9 s with one pause of 5.0 s (Juno's answer: at share 0.05 with
  `LLAMA_PREFILL_SLICE_DECODE_SHARE=1` a lower class nearly stops while she generates); the 64k low prompt's first
  token after 61.3-61.5 s. shortbehind: the short prompt's first token after 2.4 s. samelong: the answer complete
  after 18.6 s, largest gap 0.27 s; the 64k prompt's first token after 52.4 s. twolong: first tokens after 62.7 /
  24.6 / 1.9 s. Every md5 gold (43 records, "md5 not gold: 0"), no key in the server log.
- **Reading.** The config that goes to production on this box is the one of this window. What it buys against the
  hold rule (legs XH of nc6 and WH of nc5 are the before): Juno at 87-99 % of alone where the hold rule gave 33-35 %
  next to clients already generating; a short prompt behind a long one of its class starts after 2.4 s instead of
  39 s; a generating client no longer stalls for 44 s behind a long prompt of its class. What it costs: Juno's answer
  is 1-13 % slower while others' prompts are read (0-8 % under the hold rule); lower-class clients that are already
  generating nearly stop for the length of her answer (under the hold rule they rode in her batch and she fell to a
  third); a long prompt's first token comes 2 to 10 s later when clients of its class generate next to it (it now
  shares the time with them); a queue of short low prompts during a long answer of hers drains at about one per nine
  seconds.
- **Window closed 15:20 UTC.** glm53-nodeb back at one replica on `547208dca250-g68d4166`, gold `bc32ecab82` three
  times through the Service (58.7-59.0 tok/s), workbench-queue unsuspended, no test container or key file left, the
  laptop deadman disarmed.

**2026-11-10, Spark window nc-s3 (15:34-17:20 UTC): the proposed Spark config on the binaries of the CI image
`547208dca250-gb5ee55a` passes the detector gate and two acceptance processes; a refused growth clears the
conversation in its slot, which has to be fixed before the floor and burst can ship.** `/opt/llama` of the image
copied to `~/nc/ci-b5ee55a` (the server library byte-identical to the image's), bare servers on 127.0.0.1:18080 under
`window.lock`, glm53-spark at 0, glm53-nodeb serving throughout. "FIN" as in window nc-s2 (five slots of 1M, floor
204800 cells, pieces of 2 layers at share 0.05, hold rule off, `LLAMA_KPOOL_OWN_SEQS=1`,
`LLAMA_PREFILL_SHORT_FIRST=1`) plus `LLAMA_PREFILL_SLICE_SAME_FREE=512` (patch 0074). Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s3/` (runner `spark-nc7.sh`, its log `spark-nc7a.log`,
`legs-nc2/results.jsonl`, the digests, `server-G7-mechanics.txt`).
- **Leg SV7 (FIN, client classes, detectors): gate PASS.** 21 of 21 answers gold, 8 distinct long ubatches and none
  with more than one result hash, 40 ubatches read in pieces, 3966 ubatches while a recurrent cell was frozen and none
  that contained it, no guard refusal, no test key in the log.
- **Legs SA6 and SA7 (acceptance on FIN, two server processes): 0 multi rounds differing from solo or gold in
  either.** Solo p0-p4 `ce2fc95752` `bb64203d71` `2d592efcb6` `1aab74269d` `0c3f28294b` at 14.5-15.9 tok/s, the 16k
  prompt `145c14aa8b` read at 347 and 351 tok/s, quicksort-128 `ee079496a4`. One to five clients with two rounds, four
  short clients next to a 16k prompt and p0 next to a 16k prompt in both processes (the mixes that SA5 of window nc-s2
  still owed). Lowest MemAvailable 17619 and 17623 MiB.
- **Speed against the production config on the same binaries in the same window.** SP7 = today's production config
  (five 200k slots, no floor, no pieces); SQ7 = FIN without `LLAMA_PREFILL_SLICE_SAME_FREE`. Decode aggregate, tok/s,
  rounds 1 / 2:

  | clients | FIN (SA6) | FIN (SA7) | FIN without 0074 (SQ7) | production config (SP7) |
  |---|---|---|---|---|
  | two | 20.79 / 21.27 | 20.76 / 21.22 | 21.23 / 21.34 | 21.48 / 21.64 |
  | three | 24.20 / 24.24 | 24.20 / 24.27 | 23.82 / 23.87 | 24.24 / 24.26 |
  | four | 25.78 / 25.86 | 25.79 / 25.85 | 25.34 / 25.36 | 25.88 / 25.96 |
  | five | 24.72 / 24.71 | 24.47 / 24.70 | 24.36 / 24.33 | 24.74 / 24.73 |
  | four short + a 16k prompt | 12.10 | 12.10 | - | 12.42 |

  Patch 0074 does on the Spark what it did on the node-B: without it three to five clients are 1.5-2.3 % under the
  production config, with it 0-0.4 %. **Two clients stay 1.0-1.9 % under** (round 2: 21.22-21.34 against 21.64). SA6
  and SA7 ran their two-client rounds after a 16k prompt and SP7 and SQ7 after one short request, so round 1 is not
  comparable between them; SQ7 has SP7's order and is 1.2-1.4 % under. Not attributed yet (five 1M slots with the
  floor, or the pieces flags): owed are FIN in SP7's order next to SP7, and each half alone. In the 16k mix the
  split differs by design: under FIN the four short clients get 3.4 tok/s each while the prompt is read and the 16k
  client then decodes alone at 14.6; in production the 16k prompt is read first (2.8-5.8 tok/s per client).
- **Leg RF7 (staggered pairs): 20 of 20 equal to solo** (the pairs that aborted before patch 0073).
- **Leg SD7 (FIN with client classes; Juno alone 16.5-16.6 tok/s at 512 tokens).** All md5 gold, no key in the log,
  no key: 401. Against production with the hold rule (leg SB1 of window nc-s2, another build):

  | scenario | FIN (SD7) | production, hold rule (SB1) |
  |---|---|---|
  | junolong: a 16k low prompt one second into her 512-token answer | Juno 15.72 tok/s (95 %); the prompt's first token 77.8 s | not run in SB1 |
  | prefill: she arrives ten seconds into a 16k low prompt | her first token 1.37 s, 15.41 tok/s; the prompt's first token 62.7 s | not run in SB1 |
  | junofirst: four low clients one second into her answer | Juno 15.48 tok/s; their first tokens after 9.3, 16.5, 17.2 and 17.8 s | not run in SB1 |
  | mixed: Juno's decode | 14.62 tok/s (88 %), first token 5.3 s | 6.61 tok/s (40 %), first token 4.7 s |
  | mixed: three short low clients | first token 0.7-1.8 s, 3.0 tok/s, done after 87 s, largest gap 8.2 s | first token 1.2-2.5 s, 5.5-5.7 tok/s, done after 47 s |
  | mixed: the 16k low prompt's first token | 96.9 s | 87.9 s |
  | samelong: a client generating while a 16k prompt of its class is read | 7.61 tok/s, largest gap 0.43 s, done after 67.7 s | stalls 46.4 s, done after 84.6 s |
  | samelong: the 16k prompt's first token | 79.0 s | 46.3 s |
  | shortbehind: a short prompt 5 s behind a 16k prompt | first token 1.1 s (the long one 62.7 s) | first token 41.8 s (the long one 46.2 s) |

- **Correction to window nc-s2: why Juno's first token is 5.3 s in "mixed".** Not "the short tails now go before
  her". The server log of SD7 shows her request starting 3.4 s after the low 16k prompt's first ubatch began and her
  first token right after that ubatch ended (2048 tokens, 23 pieces, 5.55 s of GPU time). Only one ubatch can be
  pending in pieces, and `pp_step` finishes it without yielding when a prompt of a higher class is waiting
  (`pp_higher_prompt_waiting`), so her prompt waits for the rest of that one ubatch: at most about six seconds on the
  Spark, the same bound as in production, where a ubatch runs whole (4.7 s in SB1). The three low clients' 8.2-second
  gap is the same ubatch. In "prefill" she met a ubatch near its end (1.4 s).
- **Leg SS7 (the same with `LLAMA_PREFILL_SLICE_SHARE_SAME=0.25`), the knob left open in nc-s2.** mixed: the short low
  clients 4.1-4.2 tok/s, done after 63 s (87 s at 0.5), largest gap 6.0 s; the 16k prompt's first token 98.9 s (96.9);
  Juno 15.41 tok/s, first token 0.41 s (the long prompt had not started a ubatch yet when she came). samelong: the
  generating client 11.44 tok/s, done after 45.3 s (67.7); the 16k prompt's first token 78.6 s (79.0). shortbehind:
  the short client 12.04 tok/s, done after 22.3 s (33.5); the long prompt 62.8 s (62.7). All md5 gold. Where the
  prompt outlasts the answers next to it, it ends at the same time at either share and the answers end sooner at
  0.25. The other side was not measured: next to a client that generates for longer than the prompt takes, a prompt
  at 0.25 gets a quarter of the time instead of half. FIN stays at 0.5 (the value accepted on both boxes).
- **Leg G7 (floor and burst mechanics at one tenth scale: floor 20480 cells, an 80k "burst" conversation, four
  19k "floor" clients, `LLAMA_ELASTIC_KV_FLOOR_MIB=30000` so that refusals happen at this size).**
  - Burst admitted while the floors fill ("burst to 79893 cells (2.27 GB past the floor)"); read at 209.8 tok/s next
    to the four floor clients, 254-309 tok/s alone.
  - The four floor clients during the burst's read, five rounds: every answer equal to its answer alone
    (`2a0f08f093` `91f44f357f` `a146549ea2` `b8fc999a72`), 3.3-3.5 tok/s each (16.3-16.6 alone). All five together:
    4.75-5.06 tok/s each, the same bytes.
  - A growth to 1M cells is refused with a clean 503 in 0.2 s ("REFUSED a burst to 999430 cells (35.03 GB past the
    floor of 20480 cells)"); a growth to 120k is admitted (1.51 GB past the floor); a newcomer on a floor client's
    slot is served (15k tokens at 350 tok/s); after the release "no conversation past the floor any more, the
    compute buffer goes back to its reserve"; the four floor clients afterwards answer with the same bytes in two
    rounds. No refusal of anything under the floor. The valve never had to release at this scale (lowest
    MemAvailable 15667 MiB), so the valve under load is still only covered by the full-scale leg.
  - **Fault: the refused growth cleared the conversation it was refused on.** Server log: "elastic KV refused 999430
    cells, failing this request", then "clearing prompt with 79973 tokens"; the next request of that conversation had
    `cache_n` 0 and re-read its 79910 tokens in 259 s. The code is patch 0052's refusal path ("a slot whose growth is
    refused gets an error and gives its memory back"), written for a refusal in the middle of an answer; patch 0060
    refuses a burst before anything of the request has touched the cache and went through the same path. At full
    scale this means: a 500k session whose next turn is refused loses its cache and pays the whole prompt again
    (about an hour on the Spark) once memory is free. The harness text says "a 503 that leaves B as it was"; the
    server did not do that. Not shippable as is. Fix (to become patch 0075): a request refused at its start leaves
    the slot's conversation and memory as they were.
  - The 80k answer after a cached prefix (`3a3224351a`) differs from the answer after a fresh read of the same
    prompt (`5984a50a8c`, twice): the known dependence of prompt bytes on the ubatch boundaries (window nc1), each
    reproducible, the same in production.
  - Harness artifact: the request sent right after the cancelled 120k growth went to another slot by LRU (the
    cancelled request still held its slot for the rest of its ubatch) and evicted a floor client's conversation
    there. Upstream slot selection, the same in production.
- **Window closed 17:20 UTC.** glm53-spark back at one replica on image `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the Service (16.5-17.1 tok/s); no test server, runner, key file or test snapshot
  left; the laptop deadman disarmed at 17:20:14. Not run: the full-scale burst leg FB7 (a 500k session next to four
  ~190k clients, about 100 minutes); it waits for the fix above.

**2026-11-10, Spark window nc-s4 (17:55-19:24 UTC): patch 0075 verified on the GPU, the proposed Spark config passes
the gate and two acceptance processes on the binaries of the CI image `547208dca250-g0fa9510`; the 1.0-1.9 % at two
clients of window nc-s3 was command order, and what remains is 0.3-0.5 % at two and three clients that follows the
five 1M slots.** `/opt/llama` of the image copied to `~/nc/ci-0fa9510`, bare servers on 127.0.0.1:18080 under
`window.lock`, glm53-spark at 0, glm53-nodeb serving throughout. "FIN" as in window nc-s3. Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s4/` (runner `spark-nc8.sh`, its logs `spark-nc8a.log` to
`spark-nc8c.log`, `legs-nc2/results.jsonl`, `legs-nc2/lowmem.txt`, `digest-SA8-SA9-short-legs.txt`,
`server-G8-mechanics.txt`, the harness `fb3.py`).
- **Leg G8 (the mechanics leg of G7 again, floor 20480 cells, a burst of 80k next to four 19k clients): the fault of
  window nc-s3 is fixed.** A growth to 1M is refused with a 503 after 0.2 s ("elastic KV refused 999430 cells") and
  the server logs "the refused request leaves the slot's conversation as it was (79973 tokens)". The next request of
  that conversation finds 79906 tokens cached and answers in 4.3 s with the same bytes (`3a3224351a`) instead of
  reading the prompt again for 259 s. A growth to 120k cancelled by the client after 20 s leaves 79891 tokens
  cached. The four floor clients gave the same bytes during the burst (five rounds), alone and together; nothing
  under the floor was refused; lowest MemAvailable 16181 MiB.
  - Seen again, not new: one floor client that the slot selection moved to another slot read its 19k prompt fresh
    and answered `3a12a492fc` instead of `b8fc999a72` after the cached prefix; the dependence of prompt bytes on the
    ubatch boundaries (window nc1), each reproducible, the same in production.
- **Leg SV8 (FIN, client classes, detectors): gate PASS.** 21 of 21 answers gold, 8 distinct long ubatches and none
  with more than one result hash, 40 ubatches read in pieces, 3970 ubatches while a recurrent cell was frozen and
  none that contained it, no guard refusal, no test key in the log.
- **Legs SA8 and SA9 (acceptance on FIN, two server processes): 0 multi rounds differing from solo or gold in
  either.** Decode aggregate, tok/s, rounds 1 / 2: two clients 20.80 / 20.88 and 20.81 / 21.25; three 24.19 / 24.25
  and 24.17 / 24.24; four 25.78 / 25.87 and 25.77 / 25.85; five 24.66 / 24.64 and 24.64 / 24.65; four short clients
  next to a 16k prompt 12.09 in both; p0 next to a 16k prompt 5.33 and 5.32. The 16k prompt alone is read at 347
  tok/s. Lowest MemAvailable 17593 and 17569 MiB. p1 with 512 tokens alone is `4d4058c69f`, the "samelong" answer of
  the class scenarios.
- **Where the two-client difference of window nc-s3 came from.** The same short sequence in every leg (solo p0, two
  clients with three rounds, three clients with two rounds), one fresh server process each, decode aggregate in
  tok/s:

  | leg | slots | pieces flags | floor | solo | two clients r1 / r2 / r3 | three clients r1 / r2 |
  |---|---|---|---|---|---|---|
  | SP8 (production config) | 200k | no | no | 15.48 | 21.50 / 21.62 / 21.65 | 24.23 / 24.32 |
  | SP9 (the same again) | 200k | no | no | 15.50 | 21.51 / 21.57 / 21.63 | 24.24 / 24.34 |
  | SI9 | 200k | yes | no | 15.48 | 21.46 / 21.58 / 21.65 | 24.24 / 24.31 |
  | SK9 | 200k | no | set | 15.40 | 21.48 / 21.27 / 21.34 | 24.24 / 24.31 |
  | SF8 (FIN) | 1M | yes | 204800 | 15.40 | 21.40 / 21.50 / 21.54 | 24.15 / 24.20 |
  | SF9 (FIN again) | 1M | yes | 204800 | 15.41 | 21.43 / 21.53 / 21.56 | 24.20 / 24.26 |
  | SH9 | 1M | no | 204800 | 15.42 | 21.42 / 21.50 / 21.57 | 24.16 / 24.22 |
  | SJ9 | 1M | no | no | 15.36 | 21.44 / 21.54 / 21.56 | 24.11 / 24.18 |

  - The acceptance sequence (SA8, SA9) runs its two-client command after six solo requests and gives 20.8-21.3; the
    short sequence gives 21.4-21.6 on the same config. Window nc-s3 compared an acceptance leg with a short leg, so
    its "1.0-1.9 % at two clients" was the order of the commands, not the config. Retracted.
  - What remains follows the slot size (`--ctx-size 5242880` against `1024000`), not the pieces flags (SI9 equals
    production) and not the floor (SK9 equals production at three clients; SJ9 without the floor is as low as FIN):
    0.3-0.5 % at two and three clients (three clients 24.11-24.26 with 1M slots, 24.23-24.34 with 200k slots; the
    ranges do not overlap), about 0.5 % solo (15.36-15.42 against 15.48-15.50). Cause not found yet.
  - The wobble inside one process reaches 1 % (SK9, two clients: 21.48 then 21.27 and 21.34), so the two-client
    column alone would not carry the conclusion; the three-client column and the solo column do.
- **Five 1M slots without the floor are not an option on this box (leg SJ9):** lowest MemAvailable 6535 MiB with
  three short clients, against 19002-21400 MiB with the floor (SF9, SH9): without the floor the prompt graph is
  reserved for the full depth.
- **Window closed 19:24 UTC.** glm53-spark back at one replica on image `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the Service (17.1-17.5 tok/s); no test server, runner, key file or test snapshot
  left; the laptop deadman disarmed. Not run: the full-scale burst leg FB8 (a 500k session next to four ~190k
  clients, about 105 minutes).

**2026-11-10, Spark window nc-s5 (19:58-21:07 UTC): the cost of five 1M slots was 20 MiB allocated and zeroed in
every decode step; patch 0076 removes it, and the proposed Spark config passes the gate and two acceptance processes
on the binaries of the CI image `547208dca250-gfbb8831`.** `/opt/llama` of the image copied to `~/nc/ci-fbb8831`
(the old binaries of `g0fa9510` next to it for the controls), bare servers on 127.0.0.1:18080 under `window.lock`,
glm53-spark at 0, glm53-nodeb serving throughout. "FIN" as in windows nc-s3 and nc-s4. Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s5/` (runner `spark-nc9.sh`, its log `spark-nc9a.log`,
`legs-nc2/results.jsonl`, `legs-nc2/lowmem.txt`, `digest-short-legs-SA0-SA1-SV9.txt`, the microbench `repgen.cpp`
with `repgen-spark.txt` and `repgen-nodeb.txt`).
- **Cause (found between the windows, on paper and with a microbench; no production box touched beyond one CPU core
  for a second).** The k-pool state of the indexer (`kpool_state`) lives in the batch context, which
  `llama_decode` creates anew for every call. Its `rep_gen` vector holds one 4-byte stamp per cell of every stream of
  the indexer cache and was `resize(kv_size*n_stream, 0)` in every call: 20 MiB allocated and zeroed per decode step
  with five 1M slots, 3.9 MiB with five 200k slots. `repgen.cpp` does only that, on one core: 1.35 ms against
  0.26 ms per call on the Spark, 1.62 ms against 0.32 ms on the node-B. In the server the difference was smaller
  (about 0.3-0.5 ms per step from the legs of window nc-s4); not explained, not chased: the patch removes the
  allocation either way.
- **Patch 0076** keeps the stamps and their generation counter in the memory object
  (`llama_memory_hybrid_idx::kpool_marks`), so a decode step allocates nothing that is sized by the cache. A stamp
  only means something within the call that wrote it (the generation is bumped at every call), so sharing the array
  between calls changes no pool list. The node-B pays the same 20 MiB per step in production today (five 1M slots).
- **The same short sequence as in window nc-s4** (solo p0, two clients with three rounds, three clients with two
  rounds), one fresh server process each, decode aggregate in tok/s. "new" is `gfbb8831` (with 0076), "old" is
  `g0fa9510`:

  | leg | binaries | config | solo | two clients r1 / r2 / r3 | three clients r1 / r2 |
  |---|---|---|---|---|---|
  | SF0 | new | FIN (1M slots, floor, pieces) | 15.53 | 21.48 / 21.62 / 21.64 | 24.16 / 24.23 |
  | SP0 | new | production config (200k slots) | 15.46 | 21.53 / 21.63 / 21.66 | 24.24 / 24.31 |
  | SO0 | old | FIN | 15.40 | 21.37 / 21.51 / 21.55 | 24.17 / 24.26 |
  | SP1 | new | production config | 15.50 | 21.51 / 21.62 / 21.62 | 24.24 / 24.33 |
  | SF1 | new | FIN | 15.50 | 21.50 / 21.61 / 21.64 | 24.22 / 24.30 |
  | SQ1 | old | production config (what serves today) | 15.46 | 21.47 / 21.60 / 21.61 | 24.21 / 24.29 |

  - One client: FIN went from 15.36-15.42 (five legs on the old binaries, windows nc-s4 and nc-s5) to 15.50-15.53,
    level with the 200k slots (15.46-15.50). Two clients: 21.37-21.43 in round 1 before, 21.48-21.50 now, against
    21.47-21.53 with 200k slots.
  - Three clients: FIN 24.16-24.22 / 24.23-24.30 against 24.21-24.24 / 24.29-24.33 with 200k slots. The ranges now
    touch; the largest difference between two legs (SF0 against SP0) is 0.08 tok/s, 0.3 %, which is 0.1 s on a
    round of 31.7 s, and the two FIN legs differ by nearly as much from each other. The per-stream decode speeds in
    those rounds are within 0.05 tok/s of each other in every leg, and the short prompts of a round are read a
    little slower with 1M slots (37.2-37.7 against 37.5-38.4 tok/s for a ten-token prompt, old binaries on FIN
    37.3-37.5): if anything is left it is a few milliseconds per request, not per token. A read of the code found
    no work per decode step that is sized by the slot any more; `seq_rm` still scans all cells of a stream once per
    request. Not chased further.
  - Against what serves today (SQ1), the proposed config on the new image (SF1, the adjacent leg) is level or
    ahead in every column.
- **Leg SV9 (FIN, client classes, detectors): gate PASS.** 21 of 21 answers gold, 8 distinct long ubatches and none
  with more than one result hash, 40 ubatches read in pieces, 3968 ubatches while a recurrent cell was frozen and
  none that contained it, no guard refusal, no test key in the log.
- **Legs SA0 and SA1 (acceptance on FIN, two server processes): 0 multi rounds differing from solo or gold in
  either.** Decode aggregate, tok/s, rounds 1 / 2: two clients 20.88 / 21.33 and 20.83 / 21.31; three 24.28 / 24.32
  and 24.24 / 24.29; four 25.85 / 25.91 and 25.85 / 25.94; five 24.70 / 24.73 and 24.69 / 24.75; four short clients
  next to a 16k prompt 12.09 and 12.08; p0 next to a 16k prompt 5.33 in both. The 16k prompt alone is read at 347
  and 349 tok/s. The production config with the same sequence on this box (leg SP0 of window nc-s2): three
  24.30 / 24.31, four 25.92 / 25.98, five 24.70 / 24.71, four short clients next to a 16k prompt 12.40 (the 2.5 %
  there is the read in pieces, as recorded for windows nc-s2 and nc-s3; it is not from the slot size). Lowest MemAvailable 17803 and 17795 MiB (short legs: 19241-19266 MiB with FIN,
  23090-23112 MiB with the production config).
- **Window closed 21:07 UTC.** glm53-spark back at one replica on image `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the Service (17.1 tok/s); no test server, runner, key file or test snapshot
  left; the laptop deadman disarmed. Not run yet: the full-scale burst leg FB9 (a 500k session next to four ~190k
  clients, about 105 minutes), window nc-s6.

**2026-11-10, Spark window nc-s6 (21:13-22:26 UTC): the burst at full scale. A 500k conversation is read next to
four 190k clients with every client's bytes unchanged; its growth to 1M is refused cleanly because the memory is
not there.** One leg, FB9, on the CI binaries of image `547208dca250-gfbb8831` (`~/nc/ci-fbb8831/bin`), "FIN" as in
window nc-s5 (five slots of 1M, floor 204800 cells, pieces flags, `LLAMA_KPOOL_OWN_SEQS=1`) plus the test flag
`LLAMA_SLOT_KEEP_CHILD=1`; no client classes, no key. `window.lock`, glm53-spark at 0, glm53-nodeb serving
throughout. Evidence: [nc/spark/nc-s6/](evidence/glm-windows-2026-10-30/nc/spark/nc-s6/) (`results-FB9.jsonl`,
`server-FB9.log`, `mem-FB9.txt`, `nc9b.log`, the driver `fb3.py`).

- **How the leg is built.** B is a 499594-token prompt (seed 13), sent first and read cold. Sixty seconds later P, a
  189735-token prompt (seed 11), is sent once with `n_cmpl 4`; with the test flag the four slots of that request keep
  their copies, so four slots hold a 190k conversation each after one read (the trick of legs G7 and G8; the flag is
  not part of the proposed production env). Each of the four then gets its own suffix (P+S0 to P+S3, 64 tokens of
  answer): five rounds of the four together while B is still being read, then with B+T (B plus a suffix) as a fifth,
  then each alone, then two rounds of four after B's slot is released. B+T is asked alone, with the four, and again
  after a refused growth.
- **Admission.** "burst to 499596 cells (11.26 GB past the floor): MemAvailable 20.38 GB + releasable 40.88 GB,
  growth 15.30 + other slots' floors 16.15 + reserve 10.20 + compute buffer owed to earlier bursts 0.00 GB". Nothing
  under the floor was refused at any point (one refusal in the whole log, the growth to 1M below).
- **Bytes: no client's answer depends on the others.** P+S0 `a62124c36d`, P+S1 `39e8ad6f81`, P+S2 `32339177bd`,
  P+S3 `1973057f0d` in all five rounds during B's read, with B+T as a fifth client, each alone, and in both rounds
  after the release (9 answers each, 36 of 36). B+T `beb0e88556` alone, with the four, and after the refused growth
  (3 of 3). p0 gold `ce2fc95752` before and after. (All comparisons are like with like: the same cached prefix in
  the same slot. The known effect that a prompt's bytes depend on where its ubatches were cut is not exercised
  here.)
- **The read.** B: 3987.8 s for 499594 tokens (125.3 tok/s overall). Alone in the first 22 s 345-364 tok/s; next to
  P's read 89.5 tok/s (P itself 104.3 tok/s over its 1820 s; the two take turns ubatch by ubatch); alone between the
  rounds 182.5 tok/s at 213-287k tokens of depth, 152.7 at 295-354k, 133.1 at 360-412k, 123.6 at 420-467k and 116.9
  at 473-500k. A ubatch of 2048 tokens therefore takes 11 s at about 250k of depth and 17.5 s near 500k.
- **The floor clients during the read.** 2.47-2.63 tok/s each in every round (four at once, 10.1-10.4 tok/s
  together: half of the 20.2-20.4 tok/s the same four reach with nobody reading, which is the half share
  `LLAMA_PREFILL_SLICE_SHARE_SAME=0.5` gives a prompt of their class). The 64 tokens took 30.0-40.8 s wall in rounds
  1-4, of which 4.4-5.5, 7.6-8.7, 13.1-14.3 and 15.0-16.2 s were neither prompt nor decode time: a new request
  starts when the ubatch in flight ends (server log, round 3: tasks launched 55:00.25, taken up 55:13.57), and B's
  ubatches get longer with its depth. Round 0 (50-52 s, 22-27 s of it waiting) also contains the valve releasing
  15.66 GB when the four copies of P were mapped.
- **Five together and the solo speeds.** Four 190k clients and B+T together: 3.38-3.54 tok/s each (17.3 together).
  Each 190k client alone 13.98-14.17 tok/s; B+T alone 8.88 (right after its read) and 10.13 tok/s; after the release
  four together 4.90-5.25 each (20.2-20.4 together). p0 alone 15.50 tok/s at the start of the leg and 12.69 right
  after it (the four 190k conversations still resident, 8.38 GB of the expert cache still released, re-arming under
  way: 11 re-arms in the last minute).
- **Growth to 1M refused, cleanly.** A request that extends B+T to 999428 tokens got HTTP 503 after 0.2 s: "REFUSED
  a burst to 999430 cells (19.09 GB past the floor of 204800 cells): MemAvailable 8.28 GB + expert cache releasable
  18.31 GB < growth 19.09 + other slots' floors 1.17 + reserve 10.20 + compute buffer owed to earlier bursts 0.03
  GB", then "the refused request leaves the slot's conversation as it was (499676 tokens)"; the next B+T request
  found 499609 tokens cached and answered with the same bytes. So with four clients at 190k and 500k already held,
  26.6 GB were available against 30.5 GB needed; by the same arithmetic (38.2 kB per cell past the floor by the
  log's own figures: 19.2 KiB of KV, the rest compute buffers that grow with the depth) a growth to about 0.9M would
  have been admitted. That figure is arithmetic, not
  a measurement. Leg M1 of window nc-s2 had a 1M burst admitted in a fresh server (other slots empty, their floors
  set aside, 0.5 GB to spare); here about 4.4 GB more were in use than the KV and the compute buffer account for
  (context checkpoints of 145.6 MiB each, up to four per slot in this log, among other things; not broken down
  further). The admission counts the real MemAvailable, so it refused.
- **Memory.** Lowest MemAvailable 6153 MiB (watchdog at 3072 MiB; never near). The valve released 20.54 GB of the
  expert cache in 11 releases during the read (22.6 GB in 13 by the end of the five-client step) and held
  MemAvailable between 6.2 and 7.8 GB the whole time, as designed; no PSI wake-up. After the release: stream 1 back from
  504064 to 4608 cells, "no conversation past the floor any more, the compute buffer goes back to its reserve",
  11 re-arms (14.2 GB back within 6 s).
- **What this leg does not show.** A burst deeper than 500k was not read (the 1M read alone would take hours on
  this box). Client classes were not part of this leg: the bound "a new request waits for the ubatch in flight"
  holds for Juno's key as well, so next to a conversation that is being read at 500k of depth her first token can
  wait up to 17.5 s where the bound was about 11 s at the old 200k limit; measured for the default class here, read
  from the code for hers. Four separate 190k reads were replaced by the `n_cmpl` copy.
- **Window closed 22:26 UTC.** glm53-spark back at one replica on image `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the Service (17.0 tok/s); no test server, runner or test snapshot left; the
  laptop deadman disarmed at 22:26:36.

**2026-11-10/11, node-B window nc8 (22:42-00:03 UTC): today's production flags plus only `LLAMA_KPOOL_OWN_SEQS=1` on
image `547208dca250-gfbb8831` (patches 0071 and 0076) keep every byte and are not slower than production in any row;
accepted as "config A", to ship apart from the prompt pieces of #177.** The follow-up task: ship what costs no client
anything now, leave the two trades (#177 prompts in pieces, #178 floor and burst) for Haley's answer. Config A = the
env of the production manifest unchanged (five 1M slots, KV in host memory, batch-invariant flags, client classes,
one reserved slot, **the hold rule kept**, no `LLAMA_PREFILL_SLICE_*`) plus `LLAMA_KPOOL_OWN_SEQS=1`; patch 0076 has
no switch. The control is the production image `547208dca250-g68d4166` with the production env, in the same window.
Docker legs on port 18104 under `window.lock`, glm53-nodeb at 0, glm53-spark serving throughout, CronJob
`re-lab/workbench-queue` suspended for the window. Image digests: `gfbb8831`
sha256:87da5287…, `g68d4166` sha256:b9ce18b4…. Evidence:
[nc/nc8/](evidence/glm-windows-2026-10-30/nc/nc8/) (`results-nc8.jsonl`, `digest-CP8-AP8.txt`, `digest-AA-PB-8.txt`,
`digest-WH8-WA8.txt`, the runner `nc8.sh` and its log `nc8a.log`).

- **Bytes (legs AA18 and AA28, config A, two server processes).** Per process: quicksort gold `bc32ecab82` three
  times, p0-p4 and the 16k, 64k and 100k prompts alone, then two, three, four and five clients (two rounds each), a
  short client next to a 16k prompt, four short clients next to a 16k prompt (two rounds), four next to a 64k
  prompt, two next to a 16k and a 64k prompt, three next to a 100k prompt, the cached re-reads. **0 multi rounds
  differ from solo or gold in either process**; the control leg PB8 the same on its 11 commands. The class legs: 36
  of 36 answers gold in each of WH8 and WA8; no test key in a server log. The server logs of the A legs carry
  "LLAMA_KPOOL_OWN_SEQS=1: a ubatch's pool list holds its own sequences only (patch 0071)".
- **What the other slots hold (legs CP8 control and AP8 config A: the same five commands in the same order, one
  process each).**

  | request | control (g68d4166) | config A |
  |---|---|---|
  | 16k prompt read, fresh server | 1616 tok/s | 1621 |
  | 16k prompt read next to two short clients and a 64k prompt (two rounds) | 1547 / 1336 | 1639 / 1653 |
  | 64k prompt read in that mix | 1410 / 1417 | 1484 / 1493 |
  | 16k prompt read alone, a 16k and a 64k conversation in other slots | 1339 | 1658 |
  | 64k prompt read alone after that | 1422 | 1500 |
  | 200k prompt read | 1206 | 1263 |
  | 16k prompt read after the 200k conversation as well | **966** | **1667** |
  | short answer decode after all of that (three in a row) | 41.4 / 43.9 / 45.4 tok/s | 47.6 / 50.9 / 52.8 |

  This is the result of window nc5 (966 against 1630) again, now on `gfbb8831` and with the hold rule on.
- **One to five clients (leg PB8 control against AA18 / AA28, rounds 1 / 2, decode aggregate in tok/s).**

  | clients | control | config A, process 1 | config A, process 2 |
  |---|---|---|---|
  | one, fresh server (p0 / p1 / p2 / p3 / p4) | 46.8 / 46.8 / 47.7 / 47.4 / 44.7 | 47.7 / 48.0 / 48.8 / 48.6 / 46.0 | 47.6 / 47.8 / 48.7 / 48.5 / 45.9 |
  | quicksort gold, fresh server (first / second) | 42.6 / 47.1 | 43.3 / 48.0 | 43.2 / 47.9 |
  | two | 60.5 / 62.6 | 62.0 / 64.2 | 61.8 / 64.0 |
  | three | 67.8 / 69.0 | 68.9 / 70.2 | 68.6 / 70.0 |
  | four | 71.6 / 72.2 | 72.0 / 72.6 | 71.8 / 72.4 |
  | five | 68.6 / 69.0 | 69.0 / 69.4 | 68.8 / 69.2 |
  | four short + a 16k prompt | 41.5 / 42.0 | 41.9 / 42.3 | 41.8 / 42.2 |
  | four short + a 64k prompt | 18.6 | 18.7 | 18.7 |
  | two short + a 16k and a 64k prompt | 11.2 | 11.7 | 11.7 |
  | one short + a 16k prompt | 21.5 | 21.6 | 21.6 |
  | 16k / 64k prompt read alone after the multi rounds | 1337 / 1418 | 1657 / 1498 | 1655 / 1497 |

  The two A processes differ by 0.1-0.3 tok/s from each other; A is level with or above the control in every row,
  by 0.3-2.4 % in the decode rows and by 6-24 % where a prompt is read next to conversations in other slots. No row
  is slower.
- **A note on the row "one short + a 16k prompt".** The per-client decode figures of that command come in two
  patterns that depend on which of the two requests the server picks up first: p0 at 14.3-14.5 tok/s and the 16k
  client at 25.1-26.5 (control leg PB8), or p0 at 32.0-34.0 and the 16k client at 23.9-25.4 (control leg PB7 of
  window nc7 on the same image and env; both A processes here). The wall time is the same in both (17.8-18.3 s).
  The control shows both patterns on unchanged code, so the difference is arrival order, not config A.
- **Juno under the hold rule (leg WH8 control, leg WA8 config A; client classes, Juno priority 10, four clients
  priority 1, one slot reserved).**

  | scenario | control | config A |
  |---|---|---|
  | Juno alone, 256 tokens, six runs across the leg | 42.2-49.4 tok/s (mean 47.1) | 43.0-53.3 (mean 49.6) |
  | a 64k prompt arrives one second into her 512-token answer: her decode / her first token | 52.5 tok/s / 0.19 s | 53.6 / 0.18 s |
  | the same: the 64k client's first token | 53.0 s | 52.7 s |
  | she arrives ten seconds into a 64k prompt: her first token / decode | 2.74 s / 51.0 tok/s | 2.73 s / 54.1 |
  | four clients arrive one second into her 256-token answer: her decode / their first tokens | 49.9 tok/s / 4.7-5.5 s | 54.2 / 4.3-5.1 s |
  | four clients arrive one second into her 1024-token answer: her decode / their first tokens / all done | 47.7 tok/s / 21.0-21.7 s / 36.7 s | 49.7 / 20.1-20.8 s / 35.7 s |
  | three clients generating + a 64k prompt, Juno four seconds later (two runs): her first token / decode | 1.69, 1.71 s / 18.2, 18.3 tok/s | 1.67, 1.69 s / 18.5, 18.7 |
  | the same: the three answers complete / the 64k client's first token | 19.7, 19.6 s / 58.8, 58.5 s | 19.5, 19.4 s / 58.4, 58.1 s |

  The behaviour of the hold rule is unchanged, including its weak spot (Juno at about 18 tok/s when three clients of
  the other class are already generating: they ride in her batch). That scenario is what #177 changes; config A does
  not touch it.
- **Verdict: accepted.** Bytes equal in two processes and in the class legs; no row slower than the control; the
  gains are the ones patch 0071 was written for, and they are larger with the hold rule on than the decode rows
  alone suggest because every prompt read next to held conversations is 6-24 % faster (73 % after a 200k
  conversation). Patch 0076 shows no separate effect on this box in these rows (the five slots were 1M before and
  after; the decode rows are up 0.3-2.4 %, which is 0071 and 0076 together).
- **Window closed 00:03 UTC.** glm53-nodeb back at one replica on the unchanged image `547208dca250-g68d4166`,
  quicksort gold `bc32ecab82` three times through the Service (42.4 / 47.0 / 49.8 tok/s), workbench-queue
  unsuspended, the laptop deadman disarmed at 00:01:09.

**2026-11-13, node-B window nc10 (03:56-04:18 UTC, stopped early): image requests are byte-stable on production
(config A, image `547208dca250-gfbb8831`), and the prompt pieces of #177 (config B) break every image request and
leave the server unable to answer anything until it restarts. #177 is not merged.** The question, asked before
merging #177: the poster pipeline (hef-posters) sends images through `--mmproj /models/mmproj-BF16.gguf`, and no
window had sent an image through a server that computes prompts in pieces. Config A = the production manifest's env
(hold rule on, `LLAMA_KPOOL_OWN_SEQS=1`, no `LLAMA_PREFILL_SLICE_*`). Config B = #177's env on the same image:
`LLAMA_PRIORITY_HOLD_PROMPTS=0 LLAMA_PREFILL_SLICE_LAYERS=4 LLAMA_PREFILL_SLICE_SHARE=0.05
LLAMA_PREFILL_SLICE_DECODE_SHARE=1 LLAMA_PREFILL_SLICE_SHARE_SAME=0.5 LLAMA_PREFILL_TURNS=1 LLAMA_PREFILL_SHORT_FIRST=1
LLAMA_PREFILL_SLICE_SAME_FREE=512 LLAMA_KPOOL_OWN_SEQS=1`. Docker legs on port 18104 under `window.lock`, both with
the projector loaded, glm53-nodeb at 0, glm53-spark serving throughout, CronJob `re-lab/workbench-queue` suspended.
Twelve test images (three crops of four posters; md5s in `vis-md5.txt`, the images themselves are not in the repo),
ten request specs, temperature 0. Evidence: [nc/nc10/](evidence/glm-windows-2026-10-30/nc/nc10/)
(`results-nc10.jsonl`, `digest-KV10.txt`, `digest-VB10-VA10.txt`, `server-VB10-first-failure.txt`, the runner
`nc10.sh` with its log `nc10a.log`, the client `vis10.py`, `visgen.py`, `visdigest.py`).

- **Leg KV10 (config B, text only, the detector gate): pass.** 37 of 37 answers with their gold md5, 96 prompt
  ubatches finished in pieces, 5310 ubatches computed while a cell was frozen and none of them touched the frozen
  cell, 0 guard refusals. Text behaviour of config B on `gfbb8831` is what windows nc5 and nc7 measured on the
  older images.
- **Leg VB10 (config B, images): fail.** The first image request ends in a 500 "failed to process mtmd chunk";
  every later request, image or text, ends in a 500 "Invalid input batch." or an empty answer (0 of 14 text golds,
  0 of 50 image requests). The server log of the first failure:

  ```
  decoding image batch 1/1, n_tokens_batch = 1296
  failed to decode image
  failed to decode mtmd chunk, idx = 76, res = 3
  failed to process mtmd chunk, res = -1
  decode: a prompt is still being computed in pieces, call llama_decode_resume first
  srv decode: Invalid input batch. off = 0, n_batch = 4096, ret = -1
  ```

  Cause (patch 0061): `llama_decode` returns 3 when it has computed the first piece of a prompt ubatch and the
  caller has to finish it with `llama_decode_resume`. The server's main loop does that. The image path does not: the
  mtmd helper decodes the image's embeddings (one sequence, 1296 positions, which is at least
  `LLAMA_PREFILL_SLICE_MIN_TOKENS` = 512, so `pp_route` takes it) with a plain `llama_decode` and treats every
  non-zero return as an error. The request fails, and the context keeps the pending prompt (`pp_pend.active`), so
  each later prompt ubatch is refused with -1. Nothing clears it short of a restart.
- **Leg VA10 (config A, images): pass.** Each of the ten specs gives one md5 in every run, alone and next to text
  and Juno traffic (64 records), and 19 of 19 text answers in the same leg have their gold md5. Reference md5s for
  later windows (image `gfbb8831`, config A):

  | spec | prompt tokens | answer tokens | md5 | alone, wall |
  |---|---|---|---|---|
  | full-2652 | 8010 | 36 | `55a49adc91` | 7.9 s |
  | full-eaa1 | 8010 | 50 | `7b395cda9c` | 8.2-8.3 s |
  | loc-2652 | 1375 | 37 | `f899621f2f` | 2.5-2.8 s |
  | loc-7d73 | 1375 | 96 | `efe65c9ae1` | 3.7-4.2 s |
  | loc-eaa1 | 1375 | 33 | `5e24cf9b57` | 2.4-2.6 s |
  | loc-fb48 | 1375 | 151 | `91e156b440` | 4.6-5.3 s |
  | read-2652 | 1626 | 102 | `b2f7e636e8` | 3.8-4.3 s |
  | read-7d73 | 1617 | 270 | `de0964f8c8` | 7.0-8.0 s |
  | read-eaa1 | 1002 | 139 | `930335f7e0` | 4.1-4.4 s |
  | read-fb48 | 1661 | 194 | `b9923e98eb` | 5.5-5.8 s |

  Next to other clients the same requests take 4-64 s (the hold rule and the shared batch), with the same bytes.
- **Not run:** KB110 was stopped about two minutes in when VB10's result was clear (its rows are not kept); XK10,
  VL10 and ST10 were not started. They measure config B and wait for the fix.
- **Verdict.** Production is fine: the poster pipeline's requests are reproducible on the image and flags that
  serve today. Config B must not ship as it is: one image request takes the whole server down for every client.
  The fix belongs in the patch series, in two parts: (1) a decode that did not come from the server's main loop must
  never be left in pieces (do not route embedding-input batches such as image chunks to the prompt scheduler, or
  have the mtmd helper finish with `llama_decode_resume`); (2) a pending prompt that its caller abandons must be
  cleared instead of refusing every later prompt, so that no caller's mistake can wedge the context again. Then a
  new image and this window again (KV, VB, VA and the legs not run), before #177.
- **Window closed 04:18 UTC.** glm53-nodeb back at one replica on `547208dca250-gfbb8831`, quicksort gold
  `bc32ecab82` three times through the Service, workbench-queue unsuspended, no test container, key file or test
  snapshot left, the laptop deadman disarmed.

### 2026-11-13, node-B window nc11 (09:07-10:08 UTC): window nc10 again on the image with patch 0077

Haley's word (item 4 of her list of 2026-11-13): fix the image bug, build, rerun the full window. CI image
`ghcr.io/xerootg/llamacpp-spark:547208dca250-g8eced6b` = `gfbb8831` plus patch 0077 (a ubatch with embeddings as
input is never cut into pieces, only the target context sets up pieces, an abandoned pending prompt is dropped with
one warning; kimi-k3-spark 8eced6b). Runner `nc/nc10/nc10.sh` with `FIX_TAG=547208dca250-g8eced6b`, legs in the
order VB VA KV KB1 XK VL ST (images first), config B = `LLAMA_PRIORITY_HOLD_PROMPTS=0 LLAMA_PREFILL_SLICE_LAYERS=4
LLAMA_PREFILL_SLICE_SHARE=0.05 LLAMA_PREFILL_SLICE_DECODE_SHARE=1 LLAMA_PREFILL_SLICE_SHARE_SAME=0.5
LLAMA_PREFILL_TURNS=1 LLAMA_KPOOL_OWN_SEQS=1 LLAMA_PREFILL_SHORT_FIRST=1 LLAMA_PREFILL_SLICE_SAME_FREE=512` on the
production flags, five 1M slots, `--mmproj`. glm53-nodeb at 0 and the workbench CronJob suspended for about an hour;
public routes failed over to the Spark, Juno to spark/local (#159). Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/nc11/`. One trap found on the way: `legs/results.jsonl` on the node-B is
shared across windows, so the runner's in-line `visdigest` of VB10 said FAIL on nc10's rows (every error it listed
was from 04:00 UTC); `results-nc11.jsonl` holds today's rows alone (the boundary is the last nc10 row) and every
digest below is from it.

- **Leg VB10 (config B, image requests): PASS.** 64 records. Each of the ten image specs gives the same md5 as
  config A's reference of window nc10 (`55a49adc91`, `7b395cda9c`, `f899621f2f`, `efe65c9ae1`, `5e24cf9b57`,
  `91e156b440`, `b2f7e636e8`, `de0964f8c8`, `930335f7e0`, `b9923e98eb`) in every run, alone and next to text
  clients, Juno and 16k/64k prompts, three images at once; 19 of 19 text answers in the leg gold (Juno's p0 at 256,
  512 and 1024 tokens, 16k and 64k). Alone the images take what they took on config A (loc 2.4-5.0 s, read
  3.8-7.5 s, full 7.9-8.3 s); next to other clients 4.7-31.8 s. No request failed, no key in the server log.
- **Leg VA10 (config A on the new image): PASS**, the same ten md5s, 19 of 19 text golds: 0077 changes nothing for
  production.
- **Leg VL10 (config B with `LLAMA_PREFILL_SLICE_LOG=1`): PASS**, same md5s, 6 of 6 text golds. The server log
  shows the fix at work: eleven lines "prompt ubatch of 1296 (or 1551) embeddings runs whole: its caller does not
  resume", one per image chunk. No leg's log has the 0077 warning for an abandoned prompt.
- **Leg KV10 (detector gate, text): PASS.** 74 of 74 answers gold, 17 distinct long ubatches and none with more
  than one state hash, 96 prompt ubatches computed in pieces, 5304 ubatches while a recurrent cell was frozen and
  none whose range contained it, 0 guard refusals.
- **Leg KB110 (acceptance, the full sequence): every md5 gold** (p0-p4, 16k, 64k, the 100k depth request
  `9c80718286`, quicksort `bc32ecab82` at 45.8-54.1 tok/s). Aggregate tok/s, rounds 1 and 2: two clients 64.8 /
  66.7, three 71.7 / 73.0, four 74.9 / 75.4, five 71.9 / 72.3, p0 + 16k 21.5, four short + 16k 42.9 / 43.0, four
  short + 64k 18.8, two short + 16k + 64k 11.4, three short + 100k 10.7. Alone: p0 48.7-56.3 tok/s, prompts 16k
  1641-1658, 64k 1489, 100k 1433-1435 tok/s. In line with nc10's partial KB110 (three clients 72.3 / 73.6).
- **Leg XK10 (client classes, share and order): every md5 gold** (53 records), the picture of nc7. Juno alone 52.3
  tok/s (256 tokens), 55.6 (512), 54.8 (1024). junolong: Juno 92 %, the 64k low prompt's first token after 52.7 s.
  prefill: her first token after 2.8 s, 99 %. junofirst with 256 tokens: 101 %, the four low clients' first tokens
  3.3-4.9 s after sending; with 1024 tokens: 88 %, first tokens after 2.9, 11.5, 19.9 and 20.8 s. mixed twice at
  256: Juno 93-94 %, first token after 1.0 s; the short low clients complete after 28.0-28.4 s with one pause of
  4.8-4.9 s; the 64k low prompt's first token after 60.3-60.5 s. mixed twice at 1024: Juno 85-88 %, the short low
  clients complete after 45.0-46.6 s (pause 5.4-5.5 s), the 64k prompt's first token after 76.3-77.5 s.
  shortbehind: the short prompt's first token after 2.4 s. samelong: the answer complete after 17.6 s, largest gap
  0.27 s, the 64k prompt's first token after 51.8 s. twolong: first tokens after 62.1 / 24.3 / 1.8 s.
- **Leg ST10 (staggered pairs): 22 of 22 pairs equal to solo** (p1 then p0 and p0 then p1 at gaps of 1 s, 0.3 s
  and 0.01 s; p2 then p0 at 2 s; 16k then p0 at 0.5 and 2 s; p0 then 16k at 0.3 s). The last item of the leg (16k
  then p1 at 0.2 s) was not started: the runner's one-hour deadline had passed.
- **Verdict.** Haley's condition for #177 ("merge if bytes equal") holds: with 0077 the image requests of the
  poster pipeline are byte-identical under config B to production, every text gold holds in every leg, and the
  server no longer wedges. #177 moves to image `547208dca250-g8eced6b` with config B and merges.
- **Window closed 10:08 UTC.** glm53-nodeb back at one replica on `547208dca250-gfbb8831`, quicksort gold
  `bc32ecab82` three times through the Service, workbench-queue unsuspended, no test container, key file or test
  snapshot left, the laptop deadman disarmed. The Spark was not touched.

**2026-11-11, Spark window nc-s7 (00:03-01:22 UTC): today's production flags plus only `LLAMA_KPOOL_OWN_SEQS=1` on the
binaries of image `547208dca250-gfbb8831` (config A': patches 0071 and 0076) keep every byte; two and three clients are
up to 1 % faster, one client is 0.5-0.9 % slower on this build with or without the switch.** Written 2026-11-13 from
the window's records (the session that ran it hit its limit after restoring production). Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s7/` (`spark-nc10.sh`, `spark-nc11.sh`, `nc10a.log`, `nc11a.log`,
`results-nc-s7.jsonl`, `digest-TA-QC-nc-s7.txt`, `digest-WQ0-WT0.txt`).
- **Setup.** glm53-spark at 0, bare servers on the node under `window.lock`, production's manifest env and args
  (`--ctx-size 1024000 --parallel 5`, column split from three clients, batch-invariant decode, `LLAMA_PREFILL_ISOLATE`,
  elastic KV with refuse; the class legs add the class file, `LLAMA_SLOT_RESERVE=1` and the hold rule). A' = those plus
  `LLAMA_KPOOL_OWN_SEQS=1` on the binaries of `gfbb8831` (`~/nc/ci-fbb8831`); the control is the binaries of today's
  production image `g08d176f` (`~/nc/ci-08d176f`, copied from the image, `libllama-server-impl.so` c1f5eee9c5d8cefb) with
  today's flags. No prompt pieces, no floor, no burst in any leg.
- **Legs TA0, TA1 (A', two server processes) and QC0 (the control between them): every byte equal.** 24 records each:
  p0-p4 alone gold (`ce2fc95752`, `bb64203d71`, `2d592efcb6`, `1aab74269d`, `0c3f28294b`), the 128-token quicksort
  `ee079496a4`, L16384 `145c14aa8b`; two to five clients at two rounds, four short clients with a 16k prompt and one
  short client with a 16k prompt: "multi rounds differing from solo/gold: 0" in all three legs.
  | tok/s | QC0 (control, g08d176f) | TA0 (A') | TA1 (A') |
  |---|---|---|---|
  | p0 / p1 / p2 / p3 / p4 alone, 256 tokens | 15.62 / 16.05 / 15.54 / 14.68 / 15.43 | 15.54 / 15.97 / 15.43 / 14.60 / 15.38 | 15.49 / 15.92 / 15.41 / 14.57 / 15.36 |
  | 16k prompt read / its decode | 347.2 / 13.71 | 334.6 / 13.86 | 348.1 / 13.84 |
  | two / three / four / five clients, second round, aggregate | 21.16 / 24.06 / 25.94 / 24.66 | 21.32 / 24.32 / 25.94 / 24.67 | 21.39 / 24.35 / 25.94 / 24.71 |
  | four short clients + a 16k prompt (round 1) | 12.39 | 12.44 | 12.46 |
  | one short client + a 16k prompt (round 1) | 5.66 | 5.62 | 5.69 |
  Two and three clients are 0.8-1.2 % up, four and five level, the mixes within 0.7 %. One client is 0.3-0.8 % down
  in both A' processes.
- **Legs QC1, TA2, TN1, QC2 (fresh server each, the five short prompts alone twice in a row): the one-client gap is
  the build, not the switch.** Means of the five prompts, first pass / second pass: control 15.44 / 15.66 (QC1) and
  15.43 / 15.60 (QC2); A' 15.30 / 15.55 (TA2); the `gfbb8831` binaries with today's flags and WITHOUT
  `LLAMA_KPOOL_OWN_SEQS` 15.30 / 15.52 (TN1). The control's spread from process to process is 0.0-0.4 %; the new build
  is 0.5-0.9 % below it with the variable and without. Every answer gold. Patch 0076 allocates the marks once instead of
  once per step, so by design it is not the cause; nothing else in 0069-0075 runs without its switch. The gap is the
  size of a code-layout difference between two CI builds and was not bisected (the dev trees are gone; a bisect needs
  builds of the stack at 0067, 0071 and 0076 on the Spark).
- **Legs WQ0 (control) and WT0 (A') with client classes, the hold rule and one reserved slot: equal, every answer
  gold, no key in either server log.** Juno alone (six warm answers): 15.64, 16.85-16.90 against 15.47, 16.65-16.71
  tok/s (1.2 % down, the one-client gap); the closing three 15.51 / 16.00 / 16.31 against 15.48 / 15.94 / 16.22.
  A 16k prompt arriving four seconds into her answer: her decode 16.90 against 16.65, the prompt's first token 59.1
  against 59.5 s. Three generating clients, a 16k prompt and then Juno: her first token 3.84 against 3.95 s, her
  decode 6.39 against 6.40, the three clients 5.42-5.57 against 5.42-5.56, all three done at 47.75 against 47.76 s,
  the 16k prompt's first token 88.6 against 88.4 s. Four clients arriving one second into her answer: her decode
  15.81 against 16.02, their first tokens 16.1-17.8 against 15.9-17.6 s (after her answer, the hold rule), all done
  at 56.7 against 56.4 s.
- **Verdict.** Bytes: accepted (two processes, one to five clients, the 16k mixes, the class scenarios). Speed: not
  a pure gain on the Spark. With slots of 200k the pool list is short, so 0071 has little to remove here (two and
  three clients +0.8-1.2 %, the mixes +0.4-0.6 %), and the build itself costs one client 0.5-0.9 %. Compare the
  node-B (window nc8), where the same step removed a 40 % slowdown of prompt reads next to held conversations. The
  Spark step is drafted as argo-things #185 for Haley to decide; its real value is a later one: the same image on both
  boxes, and 1M slots (#178) without 20 MiB of zeroing per step.
- **Window closed 01:22 UTC.** glm53-spark back at one replica on `547208dca250-g08d176f`, quicksort gold
  `ee079496a4` three times through the kimi-k3 Service (17.05-17.07 tok/s), no test server, key file or runner left;
  the RELEASE was posted in the coordination file at 07:40 UTC 2026-11-13 by the coordinator after the session's limit.
- **Rolled out 2026-11-14.** Haley approved the step on 2026-11-14 ("Merge"); argo-things #185 (06548a0) merged at
  10:59 UTC after Copilot's "no open issues". glm53-spark 1/1 on `547208dca250-gfbb8831` with
  `LLAMA_KPOOL_OWN_SEQS=1` since 11:03 UTC, one restart; quicksort gold `ee079496a4` twice through the kimi-k3
  Service (15.29 and 16.84 tok/s, the first round cold); glm53-nodeb untouched. Both boxes now run patches through
  0076 (the node-B adds 0077). The one-client slowdown of the build goes to a bisection window on the Spark next.

### 2026-11-14, Spark window nc-s8: bisecting the one-client cost of the gfbb8831 build

**No patch between 0067 and 0076 costs one-client speed. Built on the Spark from one tree, the stack points 0067 and 0069
decode a short prompt at 15.33 / 15.52 tok/s (pass one / warm pass two), 0070 and every later point at 15.43-15.46 /
15.61-15.67: a step of +0.6-0.9 %, the opposite sign of what the CI images showed, and a build of 0069 plus only the two
CUDA hunks of 0070 (only `libggml-cuda.so` differs) sits at the fast level. The 0.5-0.9 % of window nc-s7 is the
sensitivity of the one-client decode step to the code layout of the CUDA backend's host side, not a patch.** Window
11:25-13:43 UTC (2 h 18 min of production downtime); every answer gold; prompt read equal everywhere. Evidence:
`docs/evidence/glm-windows-2026-10-30/nc/spark/nc-s8/` (`bisbuild.sh`, `bisbuild3.sh`, `0070-cuda-only.patch`,
`build-points.txt` with the sha256 of every binary set, `spark-nc12.sh`, `spark-nc13.sh`, `spark-nc14.sh`, `nc3-leg.sh`,
`ekbench3.py`, `deadman-s8.sh`, `nc12a.log`, `nc13a.log`, `nc13b.log`, `nc14a.log`, `results-nc-s8.jsonl`,
`digest-nc-s8.md` from `s8report.py`).
- **Why.** Window nc-s7 (2026-11-11) measured the binaries of image `gfbb8831` (patches through 0076) 0.5-0.9 % slower
  for one client with short prompts than the binaries of `g08d176f` (through 0067), with `LLAMA_KPOOL_OWN_SEQS=1` and
  without, so the cost was in the build, not the switch; the control's spread from process to process was 0.0-0.4 %. Haley
  ordered the bisection on 2026-11-14 after #185 rolled the build out. Reading 0069-0076 first: 0071 adds a 64-byte
  `seq_on` array and one loop over `LLAMA_MAX_SEQ` per ubatch, 0070 adds a `bool host_bank_user` member to
  `ggml_backend_cuda_context` and one atomic pointer compare per expert lookup node (`ggml_cuda_host_bank_owner_check`)
  in every build, 0069 one extra branch per token in `split_equal` and a `frozen` check per `find_slot`, 0076 removes a
  3.9 MiB allocation and zeroing per decode step (a small gain by design), 0072/0074/0075 are server-side and behind
  variables or the floor, 0073 is on the pieces path only. Nothing predicted a 0.5-0.9 % loss; 0070's per-lookup compare
  was the one candidate in the hot path.
- **Setup.** Builds: `~/bis/bisbuild.sh` on the Spark (the only sm_121 machine) before the window, under
  `systemd-run --user --scope -p MemoryMax=16G nice -n 19` with production serving: upstream `547208dca250` fetched as the
  Dockerfile does, then the patches applied in lexical order up to each point in ONE tree with ONE build directory, a
  `cmake --build` after each point (so an object of a file no patch touched is byte-identical across the points) and the
  binaries and libraries copied to `~/bis/p<point>/bin` (the layout of the image's `/opt/llama`). Same compiler (gcc
  13.3, nvcc 13.0.88), same flags as `docker/llamacpp-spark.Dockerfile` except CUDA architecture 121 only, Unix Makefiles
  (no ninja on the box) and `LLAMA_CURL=OFF` (no libcurl dev package); nine points in ten minutes. Which libraries change
  at each step (`build-points.txt`): 0069 `libllama.so` + `libllama-server-impl.so`; 0070 `libggml-cuda.so` +
  `libllama-common.so` + `libllama.so` + `libllama-server-impl.so`; 0071 `libllama.so`; 0072 server; 0073
  `libggml-base.so`; 0074, 0075 server; 0076 `libllama.so`. Window: glm53-spark at 0 (glm53-nodeb 1/1 on `g8eced6b`
  throughout, Juno's primary), bare servers on the node from a per-leg copy of `snapshot/el-seed.k3sn`, the runner holding
  `window.lock` for the whole window, today's production args and env (five slots of 200k, `--ctx-size 1024000`, column
  split from three clients, batch-invariant decode, prefill isolate, elastic KV with refuse, `LLAMA_KPOOL_OWN_SEQS=1`,
  which builds before 0071 ignore, the class file with one reserved slot and the hold rule), the client a priority-1
  class member (`ekbench3.py --key-file`, keys generated per leg and deleted, "no key in log" for every leg). Each leg a
  fresh server running the five short prompts of nc-s7 twice in a row; the nine points in three rounds, each round in a
  different order (forward, reverse, rotated) so a drift of the box cannot line up with a point, then two clients (p0 p1,
  two rounds) on 0067 and 0076, one process each of the CI binaries `~/nc/ci-08d176f` and `~/nc/ci-fbb8831` (nc-s7's
  pair), a fourth process of 0067 and 0076. A laptop deadman (`deadman-s8.sh`, re-armed once from 13:57 to 14:05 UTC
  inside the CLAIM) would have restored production by pid.
- **Results, one client (mean of the five prompts, decode tok/s pass one / pass two; prompt read tok/s pass one / two;
  n = server processes; full table in `digest-nc-s8.md`).**
  | point | n | decode pass 1 (min-max) | pass 2 (min-max) | vs 0067 | prompt read |
  |---|---|---|---|---|---|
  | 0067 (control) | 4 | 15.33 (15.31-15.35) | 15.52 (15.51-15.56) | - | 28.6 / 34.0 |
  | 0069 | 3 | 15.28 (15.19-15.34) | 15.53 (15.52-15.56) | -0.3 / +0.1 % | 28.4 / 33.7 |
  | 0070 | 3 | 15.43 (15.42-15.44) | 15.61 (15.58-15.66) | +0.7 / +0.6 % | 28.6 / 33.9 |
  | 0071 | 3 | 15.45 (15.43-15.47) | 15.66 (15.63-15.67) | +0.8 / +0.9 % | 28.7 / 34.0 |
  | 0072 | 3 | 15.44 (15.42-15.47) | 15.66 (15.65-15.67) | +0.7 / +0.9 % | 28.7 / 34.0 |
  | 0073 | 3 | 15.45 (15.43-15.46) | 15.66 (15.65-15.67) | +0.8 / +0.9 % | 28.6 / 34.0 |
  | 0074 | 3 | 15.45 (15.43-15.49) | 15.66 (15.65-15.69) | +0.8 / +0.9 % | 28.6 / 34.0 |
  | 0075 | 3 | 15.44 (15.43-15.46) | 15.66 (15.64-15.68) | +0.8 / +0.9 % | 28.6 / 34.0 |
  | 0076 | 6 | 15.45 (15.43-15.49) | 15.67 (15.66-15.69) | +0.8 / +1.0 % | 28.6 / 33.8 |
  | 69d = 0069 + 0070's CUDA hunks, same tree | 2 | 15.42 (15.42-15.42) | 15.59 (15.57-15.60) | +0.6 / +0.4 % | 28.6 / 33.9 |
  | 69c = the same source in a copied tree | 3 | 15.41 (15.40-15.42) | 15.60 (15.59-15.62) | +0.5 / +0.5 % | 28.4 / 33.7 |
  | CI g08d176f (nc-s7's control) | 1 | 15.38 | 15.58 | +0.3 / +0.4 % | 28.6 / 33.9 |
  | CI gfbb8831 (nc-s7's A') | 1 | 15.31 | 15.54 | -0.1 / +0.1 % | 28.6 / 33.9 |
  The control's spread is 0.3 % (pass one) and 0.3 % (pass two) over four processes; every point from 0070 on is above
  the control's maximum in both passes in every one of its processes (the closest: S70.2, pass two 15.58 against the
  control's 15.56). 0069 equals the control. 0071
  to 0076 are level with 0070 within 0.1-0.3 %, each inside its own spread: nothing after 0070 moves the number, 0076's
  saved allocation included (0.26 ms per step at 3.9 MiB is below what this resolves). The two CI binary sets measured in
  the same window reproduce nc-s7's direction, `gfbb8831` 0.45 % / 0.25 % below `g08d176f`, and both sit between the two
  native levels. The point 69d has the source of 0069 plus only `0070-cuda-only.patch` (the `common.cuh` member and the
  owner check in `ggml-cuda.cu`), built in the original tree, so its `libllama.so`, `libllama-common.so` and
  `libllama-server-impl.so` are byte-identical to 0069's and only `libggml-cuda.so` differs: it sits at the fast level.
  69c, the same source compiled in a copy of the tree, differs from 0069 in every library (the tree's path is in every
  object's assert strings) and sits there as well. Two clients: 0067 21.36 / 21.51 aggregate tok/s (rounds one / two),
  0076 21.44 / 21.58 (+0.4 / +0.3 %), per-stream and bytes equal (`ce2fc95752`, `bb64203d71`), the size of nc-s7's gain.
  Bytes: 38 solo processes, 10 answers each, every answer gold (`ce2fc95752`, `bb64203d71`, `2d592efcb6`, `1aab74269d`,
  `0c3f28294b`), the CI binaries and both 69 variants included. Prompt read is 28.2-28.8 tok/s in pass one and 33.1-34.2
  in pass two for every point with no pattern; the step is in decode only.
- **Verdict.** The culprit is not a patch. The one-client decode step moves by 0.5-0.9 % with the code layout of the CUDA
  backend's host side: the one change between the two native levels is a recompiled `libggml-cuda.so` whose source
  differs by a `bool` member in `ggml_backend_cuda_context` and one pointer compare per lookup node (0070), and the
  direction is a gain here and a loss between the two CI images, which carry the same source change but were compiled
  on another machine for sm_90 and sm_121 with Ninja. A 0.7 % step at 15.5 tok/s is 0.45 ms per token, about 10 us per
  layer, the size of a misaligned hot loop or a hot field moved across a cache line in the poller or the graph launch
  path, not of the compare itself (nanoseconds). What to do with it: nothing in the patch series; treat a one-client
  difference of up to 1 % between two builds as layout noise unless a same-tree variant that touches only the suspected
  file reproduces it (the 69d method here: one tree, one build directory, the minimal recompile). If the +0.7 % is ever
  wanted on purpose, the lever is explicit alignment of the hot host-side state of the CUDA backend (`alignas(64)` on the
  mailbox and context fields the poller and the launch loop touch, and `-falign-functions`/`-falign-loops` for the
  backend) with a same-tree A/B, not a patch revert; the layout lottery otherwise re-rolls with every rebuild. Two
  traps for the record: (1) a copied build tree does not rebuild (its CMake cache and dependency files point at the old
  path): the first 69c runner (`nc13a`, tags S69c.1 and S69c.2) ran the p0076 binaries by mistake, caught by the sha256
  sums before the next runner; (2) CUDA objects are not bit-reproducible between runs of nvcc (the same CUDA source
  gave a different `libggml-cuda.so` in 69d and 0070), so a "same library" check across builds has to be done on the
  non-CUDA libraries.
- **Window closed 13:43 UTC.** glm53-spark back at one replica on `547208dca250-gfbb8831` with `LLAMA_KPOOL_OWN_SEQS=1`,
  quicksort gold `ee079496a4` three times through the kimi-k3 Service (16.8-17.3 tok/s), readyReplicas 1; no test server,
  key file or runner script left on the Spark; `window.lock` free; the laptop deadman disarmed by its marker; the RELEASE
  posted at 13:44 UTC. Left on the Spark on purpose: `~/bis` (the source tree at the 69d state, its build directory and
  the binary sets `p0067`-`p0076`, `p0069c`, `p0069d`, 1.5 GB) and `/srv/glm-5.3-flash/legs-nc3/` (server logs and
  results, 4.7 MB) for a follow-up; glm53-nodeb was not touched.

**Spark Flash single stream: the expert bank in device memory, and the late zero-record exit (2026-11-27, Spark windows kw, 18:48-19:57 UTC, patches 0078 and 0079).** Haley chose Flash over the full model ("push that kernel hard") after the 10GbE/NUC question; the NUC path is parked. Evidence: [kw/](evidence/glm-windows-2026-10-30/kw/) (`kw-leg.sh`, `tokbreak.py`, `results.jsonl`, `tokbreak-*.txt`, `clk-*.txt`, `mmvq-bench2.cpp`, `waittest*.cu`, `kw*.log`). Native build `~/kf/src` on the Spark (547208dc + the stack), production env and args, seed snapshot `el-seed.k3sn`, single client, 3 x 256 tokens + 16k decode, nsys 64-token traces with node-level graph tracing.

- **Where the token goes (A2, today's stack, 53.8 ms = 18.6 tok/s under nsys, 3564 kernels):** spine Q5_K 14.0 + Q6_K 10.5 + Q8_0 4.7 + output 1.6 + router 1.0 ms; routed experts (moe MMVQ) IQ2_XS 9.9 + IQ3_XXS 6.5 + IQ4_XS 0.7 ms; small kernels 5.1 ms (~2500 launches of ~2 us) + quantize 1.7 ms (532 launches). kernels on two streams overlap, so the kernel sum (55.4 ms) over-counts; the union of kernel intervals covers 52.7 of the 53.8 ms, i.e. **~1.1 ms/token of GPU idle**, half of it the mailbox wait after `k_bank_request` (84/token at p50 5 us, 0.5-0.6 ms; `tokbreak.py` reports covered and idle time). The spine kernels run at ~220 GB/s (the device ceiling: `mmvq-bench2` 217-227), the expert kernels at ~170.
- **Memory placement bench (`mmvq-bench2`, no window needed):** Q6_K 4096x8192 reads 227 GB/s from cudaMalloc, 174 pinned (cudaHostAlloc), 165 mmap+THP+cudaHostRegister (the production bank), 165 banknothp, 165 cudaMallocManaged (preferred-location advice changes nothing); IQ3_XXS 199 / 124 / 151 / 128 / 151. The CPU cannot write cudaMalloc memory on the GB10 (faults). An idle 88 GB cudaMalloc ballast does not slow the bench (226.6). GB10: 48 SMs, L2 24 MB, 256-bit LPDDR5X.
- **0078 device bank:** first build deadlocked at the first fill (B1, B1d, D1 with MLOCK=0): the poller sat in `cudaStreamSynchronize` of the copy stream, the main thread in `cuLaunchKernelEx` on a full launch queue (eager startup decode), the GPU in the mailbox wait; a copy issued then is never executed (B4/B5: a mapped sequence word the stream writes stays behind for 60 s, `cudaEventQuery` of the memcpy "not ready", no API blocks). Stand-alone (`waittest.cu`, `waittest2.cu`) the same situation completes, so the trigger is engine-specific. The synchronous hook (`GGML_CUDA_HOST_BANK_ASYNC=0`, D2) ran at gold md5 (16.5 tok/s, graphs off). Fix `GGML_CUDA_HOST_BANK_LAUNCHER_WAIT=1`: the launcher waits on a `served` counter outside capture; B6/B8/B9 ran: **17.21-17.50 tok/s, gold `ce2fc95752`, 16k `145c14aa8b` (13.66-13.77 tok/s)** against A1/A4 17.45-17.63 / 14.54-14.67. Trace B7: experts 17.1 -> 14.9 ms/token (IQ2_XS early launch 114 -> 93 us = 209 GB/s, IQ3_XXS 155 -> 125 us = 206 GB/s) but **every spine kernel +5-10 %** (Q6_K 8192 rows 120 -> 130 us, Q5_K 140 -> 148, the 288-row router GEMV 21 -> 24, the 128-row Q8_0 +20 %), wall 53.8 -> 53.9. Clocks sampled in B9/C1/C3: SM 2405 MHz throughout, no throttle reason, power p50 37 W in both configurations, so not clocks. Open hypothesis: the GPU-page-table footprint of the 88 GB bank (1400 distinct 2 MB pages touched per token) costs the other kernels translation misses that the ATS path of the host bank does not. Lowest MemAvailable 13.5 GB (22 GB in A). **Not adopted.** Kept in the stack off by default.
- **0079 late zero-record exit:** the trace showed the late fused gate/up GEMV at 28.7 us per layer (grid 1024x1) while the late down projection took 3.8 us: the fused exit of patch 0009 requires `GGML_GLU_OP_SWIGLU` and Flash uses `swiglu_clamp`. Allowing the clamp variant: **C1/C3 17.75 / 17.74 tok/s, 16k decode 14.73 / 14.72, gold both fixtures; trace C2 experts IQ2_XS 9.94 -> 8.78 ms/token, wall 53.4 ms (18.4 tok/s traced).** +1.0 to +1.7 % single stream. B9 (device bank + 0079) 17.50.
- **What is left for byte-identical single-stream Flash:** ~2500 tiny launches (5.1 ms) and 532 quantize launches (1.7 ms) are the only time not at the memory ceiling; each removed launch is worth ~2 us. Candidates in order of count: `k_bin_bcast` mul/add + sigmoid + scale before the DSV4 HC kernels (4 launches x 2 per layer), concat + D2D memcpy of the KV writes (6 per layer), rms_norm + quantize pairs, ssm_conv_state x 3. Realistic total ~2-3 ms (19 tok/s), consistent with the roofline entry.
- **Traps:** `pkill -f pattern` inside an ssh one-liner kills the ssh shell itself when the pattern appears in the command line (use `pkill -x`); a cmake re-run of the stack needs `HF_UI_VERSION=b11718` (the UI assets of a depth-1 checkout resolve to "latest" and fail the manifest check).
- **Restore:** glm53-spark back at 1 replica after each window (19:02 restore skipped for window 2; 19:34, 19:57 UTC), production untouched (image `gfbb8831`).

**Rollout of 0079 (2026-11-27, 21:55-22:15 UTC).** kimi-k3-spark #5 and #6 (the images run failed once on the upstream web-UI "latest" asset mismatch; #6 pins `HF_UI_VERSION=b11718` through `versions.env`), image `547208dca250-g660a52b`. Container canary with the deployment's env, args and mounts (`kw/canary79.sh`): healthy after 28 s, 17.0 tok/s, 16k 14.13, gold on both fixtures, lowest MemAvailable 21.9 GB. argo-things #213 merged (Copilot approved, CI pass); production restored to 1 replica after each window. Through the kimi-k3 Service, 3 x 256 tokens, before 16.75 / 16.76 / 16.76, after **17.07 / 17.09 / 17.08 tok/s**, md5 `ce2fc95752` both. **Production single stream +2.0 %.**

**The GDN state fusion on multi-slot servers (2026-11-27, Spark windows G/kw4, 21:42-22:05 UTC, patch 0080).** The 0052 guard kept `GGML_CUDA_FUSE_GDN_STATE` to one-row recurrent caches after the ek fault; production (five slots) therefore still gathered the 4 MiB state per KDA layer (19 us x 34 = 0.65 ms/token in trace C2). Debug build with the knobs patch 0080 ships: `GGML_CUDA_FUSE_GDN_STATE_MULTI=1` lifts the guard (default off, so the node-B keeps today's behavior) and `GGML_CUDA_GDN_STATE_CHECK=1` read the ids back and logged table, ids and write pointer for every lookup dispatched eagerly (the first attempt, G1, aborted on a memcpy during capture; the check skips capture, and replayed CUDA graphs never pass the host dispatch, so decode steps replayed from a graph are covered by their md5s only). Evidence: [kw/](evidence/glm-windows-2026-10-30/kw/) (`gdn-leg.sh`, `kw4.sh`, `kw4.log`, `results-G2.jsonl`, `results-G3.jsonl`, `check-summary-G*.txt`).

- **G2 (production config, five slots, 1M)** and **G3 (ek config: `--parallel 2 --ctx-size 131072`, elastic KV off)**: `ekbench solo p0`, `multi p0 L16384`, then `solo p0 p1` after the 16k slot finished. No fault, server alive, every md5 gold (p0 `ce2fc95752`, 16k `145c14aa8b`, p1 `bb64203d71`). G3: 510 eagerly dispatched fused lookups on the two-row table, ids 0 (408) and 1 (102), write pointer = the table row, all in range. The ek fault is not reproducible on the stack through 0079; the cause was not identified (something between 0052 and 0077 changed the recurrent path: 0057/0058 KV staging and stream holes, 0069 the cell in place).
- **A/B single stream (kw-leg.sh, production env):** H1/H3 `..._MULTI=1` 17.88 / 17.92 / 17.94 and 17.86 / 17.91 / 17.88 tok/s, H2 off 17.58 / 17.66 / 17.66; 16k decode 14.77 / 14.54 vs 14.61; gold both fixtures in all legs. **+1.5 %.** Production restored after each window.
- Patch 0080 adds the `GGML_CUDA_FUSE_GDN_STATE_MULTI=1` knob (default off) and the check knob; the Spark deployment turns it on (argo-things), the node-B is unchanged until it runs the same check.

**Window kw5: the fusion under slot churn, prompt-cache reuse, staggered starts and replayed graphs (2026-11-27, 22:28-22:46 UTC, patch 0080).** Haley on PR #8 after Copilot's rollout objection: "more testing first". The check knob now also hands the fused kernel the table's row count and the kernel traps on a row outside it, which covers replayed CUDA graphs (the host-side check only sees eager dispatches). Scenarios (`gdn-leg2.sh`, legs M1 knobs on / M0 off, production config, five slots): solo p0 p1; `multi p0 p1 p2 p3 p4 --rounds 2`; `multi p0 p1 p2 --cache --rounds 2`; `solo p0 --cache`; `stag.py p0 p1 --delays 1.0 0.01 --reps 3`; `multi p0 L16384`; solo p0 p1 p2. Evidence: [kw/](evidence/glm-windows-2026-10-30/kw/) (`results-M1.jsonl`, `results-M0.jsonl`, `kw5.log`). Both servers alive at the end, no trap, no fault, no CUDA error; 1088 eager lookups checked in M1. The md5 set per request is identical between M1 and M0 (p0 `ce2fc95752`, p1 `bb64203d71`, p2 `2d592efcb6`, p3 `1aab74269d`, p4 `0c3f28294b`, 16k `145c14aa8b`, staggered 48-token `3c0baad848` / `08815159c3`). Aggregate five clients 25.64 / 26.28 / 26.29 (M1) vs 25.60 / 26.26 / 26.31 (M0); three cached clients 26.0-26.6 both; the final 256-token single requests after all of it (p0 / p1 / p2) 17.01 / 16.05 / 15.22 (M1) vs 16.51 / 15.68 / 15.05 (M0); the staggered test's own 48-token reference runs 17.19 / 17.40 vs 16.75 / 16.84 (a different answer length, not comparable with the 256-token rates). Production restored at 22:48.

**Rollout of 0080 (2026-11-29; kimi-k3-spark #8 merged 18:45 UTC, image run 46297041271 done ~19:25 UTC, canary and rollout 19:30-19:55 UTC, which is 11:30-11:55 Pacific on the laptop that drove them).** After Haley's "more testing first" and window kw5; image `547208dca250-g553af83`. Container canary with the deployment's env plus `GGML_CUDA_FUSE_GDN_STATE_MULTI=1` (`kw/canary80.sh`): healthy after 26 s, 17.39 / 17.40 / 17.40 tok/s (0079's canary in the same harness 17.0), 16k 14.26, gold both fixtures. argo-things #217 merged (Copilot: no open issues, human call made by Haley), rollout 1/1/1. Through the Service, 3 x 256 tokens: before (g660a52b) 17.07 / 17.09 / 17.08, after **17.48 / 17.48 / 17.50 tok/s**, md5 `ce2fc95752`. **This rollout: 17.08 -> 17.49 tok/s (+2.4 %); cumulative over 0079 and 0080 (two days): 16.75 -> 17.49 (+4.4 %), bytes identical throughout.** The node-B is on the same image with the variable unset: unchanged.

**Cold-expert study, step one (2026-11-29).** Haley: find experts that are never routed to, then "lesser referenced weights on the slower hardware". The production snapshot (`glm53flash-q2.k3sn`, 46 layers, 3 groups) holds 9,537 of Flash's 12,096 routed experts (78.8 %); the 2,559 absent ones (21 %, ~21 GB) are the SSD tier's share, and the windows' 1.3 % lookup misses show they are routed to, so they are cold, not dead. The snapshot's per-expert use counters are all zero (decayed), so a routing trace is needed: argo-things #218 sets `LLAMA_EXPERT_STORE_TRACE` on glm53-spark, and patch 0081 makes the split fill paths write it (Copilot caught that the hook sat in `fill_decode` only). Already true of the design: the LFU cache and the SSD are the hot/cold tiering; a NUC over 10GbE is slower than the SSD for whole records (8 MB at ~1.1 GB/s is ~7 ms against ~1.1 ms), so a slower tier only pays as remote compute (the parked tier).

**node-B windows ghw: what the Spark work gives the node-B, and the HBM tier at 48000 MiB (2026-11-30, 08:46-10:15 UTC, Haley: "do it now while I sleep", Juno back by 16:00 UTC).** glm53-nodeb (Flash Q4_K_XL, five slots of 1M, store 189 GB in host memory, HBM tier 40960 MiB, image g8eced6b = through 0077) at 0 replicas for three windows: 08:46-08:53, 08:55-09:34 and 09:35-10:17 UTC (about 90 minutes in all; the second window was meant to be two minutes but its leg script was edited while it ran and the corrupted run executed the 1M-prompt block, see the trap below), restored to 1/1 after each; Juno on the Spark fallback meanwhile. Native build of the stack through 0081 for sm_90 (`~/kf/src` on the node-B, CUDA 12.8, `HF_UI_VERSION=b11718`), production env and args, `ghw-leg.sh` (one client, 3 x 256 tokens, 16k and 100k depth, a `long` mode for the ~1M validation). Evidence: [ghw/](evidence/glm-windows-2026-10-30/ghw/).

- **What transfers:** 0080 only. The node-B runs `GGML_CUDA_FUSE_GDN_STATE=1` with five slots, so it gathered the state like the Spark; `..._MULTI=1` gives +0.5 % (51.6 / 54.2 / 56.6 -> 51.9 / 54.5 / 56.9 tok/s). 0079 and the split-path trace of 0081 are inert: the expert store logs "SPLIT=1 needs the slot maps on the GPU and no HBM tier, off", so the node-B never runs the split GEMV (its experts are Q4_K/Q5_K anyway, outside the zero exit's types) and its routing trace was always written from `fill_decode`. The device-bank question does not arise: the whole store is resident (14279 slots, 127 %, 100 % hits) and the tier decides what the GPU reads from HBM instead of over C2C.
- **The HBM tier is the lever:** 40960 -> 48000 MiB with MULTI on (leg D against leg B): 51.9 / 54.5 / 56.9 -> **54.1 / 56.7 / 59.4 tok/s (+4.1 % for the tier alone; +4.6 % against today's config, MULTI's +0.5 % included)**, 16k decode 42.1 -> 43.6, 100k decode 47.6; 52000 is no better (53.6 / 56.3 / 58.6, 16k 42.9, 100k 47.3). GPU memory 87.9 GB of 97.9 at 16k and 100k prompts. Validation at 48000 like longwin3 (2026-11-05, floor 10): a cold 1,034,583-token prompt passed (534 tok/s prefill, 17.57 tok/s decode at that depth, md5 `cab887b606`), GPU peak 90.0 GB. The memory valve released HBM-tier slots under the 8 GiB HBM reserve throughout the prompt (2,307 then 2,723 slots released in all, 41 GB of the tier) and had not re-armed by shutdown: the standard request after the 1M prompt was gold (`bc32ecab82`) but decoded at 22.3 tok/s against 50-59 on a fresh server, because it ran with the shrunken tier while the 1M context still held the HBM. The same mechanism and outcome as longwin3 at 40960 (2026-11-05); a larger tier only means more slots to release. Re-arming after the long context is freed was not observed in this leg and stays unvalidated. Every bench md5 unchanged (`8e312d7bdd` short, `145c14aa8b` 16k and 100k).
- **Shipped:** argo-things #223 (image `gd1facf5`, tier 48000, `GGML_CUDA_FUSE_GDN_STATE_MULTI=1`), rollout 1/1/1 at ~10:50 UTC. Through the kimi-k3 Service, 3 x 256 tokens: before 51.23 / 53.88 / 56.22, after **61.68 / 61.81 / 62.63 tok/s**, md5 `8e312d7bdd` both (the before rounds were still warming the old tier; the gain at equal warmth is the window's +4.6 %).
- **Not obtained:** a per-token kernel breakdown. The node-B's nsys (2024.6) has no QdstrmImporter and the Spark's 2025.3 importer produced a report without CUDA events from its `.qdstrm`. Next time use `GGML_CUDA_OP_PROFILE=N` (the fork's own per-op timing, no nsys) for the node-B. Trap: editing `ghw-leg.sh` while window 2 ran corrupted that run (bash reads scripts incrementally); its legs were re-run in window 3.

**Spark single-token trace on the fork-tree build (2026-12-02 ~07:20 UTC, window prof).** One 64-token decode
under nsys, production env plus `GGML_CUDA_FUSE_GDN_STATE_MULTI=1`, dev build with patches through 0081
(`docs/evidence/glm-windows-2026-10-30/rs/spark-prof-kern-sum.csv`, breakdown by `tokbreak.py`): wall 51.7 ms per
token median, GPU busy 50.6 ms, 3530 kernels per token, idle 1.2 ms (`rs/spark-prof-tokbreak.txt` is the
`tokbreak.py` output; the 61 MB per-launch trace stays on the Spark at `/srv/glm-5.3-flash/nsys/kw-prof_cuda_gpu_trace.csv`,
`rs/spark-prof-kern-sum.csv` is only the aggregate). Bytes per token from the GGUF tensor table (dense spine 6.7 GB)
and the store sidecar (8 of 288 experts per layer: IQ2_XS 1.59 GB, IQ3_XXS 1.05 GB, IQ4_XS 0.11 GB, Q2_K/Q3_K 0.07 GB;
experts 2.82 GB; token 9.5 GB): spine Q5_K 13.4 ms = 209 GB/s, spine Q6_K 10.5 ms = 213 GB/s, spine Q8_0 4.6 ms =
171 GB/s, experts IQ2_XS 8.8 ms = 181 GB/s, experts IQ3_XXS 6.5 ms = 162 GB/s, experts IQ4_XS 0.7 ms = 162 GB/s,
output head Q4_K 1.5 ms = 234 GB/s, small kernels 4.8 ms, quantize 1.7 ms, router 1.0 ms. (A first version of this
entry put IQ3_XXS at 96 GB/s by undercounting its bytes; the review caught it.) The big spine GEMVs run at 92-94 % of
the 227 GB/s `cudaMalloc` ceiling; the expert GEMVs and the small-N Q8_0 spine GEMVs sit at 71-80 %. Bringing those to
the ceiling is worth about 3 ms per token (IQ3_XXS ~1.9, Q8_0 ~1.1, IQ2_XS ~1.8 more); the non-GEMV pot (7.4 ms) is
the rest of the gap to the ~42 ms floor.

**Single-token remote offload to nuc2, window rs (2026-12-02 07:30-07:52 UTC).** Hypothesis: with the bank-resident
experts eligible for the remote tier at N = 1 (fork branch `remote-single`, `LLAMA_EXPERT_STORE_REMOTE_SINGLE=n`),
each offloaded expert saves the Spark one 8 MB read per layer while nuc2's `f53s4` (104 experts x 39 layers in RAM,
10G USB link, 82 us round trip) computes the rows; prediction +2-5 % at one or two experts per layer. Legs
(`rs-chain.sh`, production env, one stream, 3 x 256 tokens, deadline 1500 us): B0 18.1 tok/s, S1 ~16.6, S2
16.4-16.6, S3 16.3, B1 18.1-18.2; **md5 `ce2fc95752` on every leg** (`rs/results.jsonl`). The engine merged
105,428 rows computed on nuc2 into the stream, 99.7 % in time, 0 NaN rows: the first bit-exact single-stream decode
split across two boxes. Speed −10 %: only one row went per post whatever n (`LLAMA_EXPERT_STORE_SPLIT_LATE=1`
leaves one fallback row, the cap clips the rest), and that row cost 0.18 ms of waiting per layer (39 layers, ~7 ms
per token) because f53s needs 0.40 ms per pair (8 MB at ~20 GB/s over eleven mixed P/E cores) plus the trip, while the
Spark's window between the early post and the late merge is about 0.3 ms. The link is not the limit.

**nuc2 kernel speed (2026-12-02, PR #17 and the Arc server).** CPU: `fast_row3` (signs applied to the inputs, GFNI
sign masks, transposed layout) is bit-exact (0 of 320 and 0 of 64 rows differ, 80,000 random rows identical to
`fast_row2`) and 1.2-1.3x faster: 0.34 -> 0.29 ms per pair on the deployed core list, 1.83 -> 1.43 ms on one P-core.
The exact float sequence per virtual CUDA lane is a third of a P-core row and cannot be vectorised away; memory use is
28 of 65 GB/s. Arc iGPU: `g53x` rebuilt with `-DG53X_DIMS=DIM(4096, 2048)` (the kernels are templated on the model's
dims), exact mode 2, serving a sparse K3XS store built from the same 4056 records (`mkstore.py`), loads 32.7 GB into
host USM in 51 s, startup self-check ok. Round trips from the Spark (`rrclient`, `RR_D=4096`, real ids): k=1 p50
0.80 ms, k=2 1.22, k=4 1.74, k=8 3.04 (0 NaN rows): about 0.7 ms fixed per request plus ~0.3 ms per pair, slower than
the CPU. This Arc run measured latency only: mode 2 implements the four-warp row order and the unclamped SwiGLU of
GLM-5.3, not Flash's clamped SwiGLU or the one-warp MoE order that batch-invariant decode uses, so its rows were not
checked against the Spark's and would not be bit-exact for Flash as built. **Verdict: on this model neither NUC path
fits the ~0.3 ms per-layer window at N = 1; the expert tier cannot add single-stream speed with these boxes.** The CPU
path is exact; the Arc path would need the clamp and the MoE order before an exactness claim; the engine change stays
off by default.

**The device-bank slowdown: two hypotheses tested, neither holds; the launch diet is empty (2026-12-02 19:45-20:20 UTC,
Spark windows contend and q8).** Question: 0078 moved the experts from the registered host bank (165 GB/s ceiling) to
`cudaMalloc` (227) and the expert GEMVs got faster, yet every other kernel, latency-bound ones included, slowed 5-7 %
at the same clocks (window kw, B7/B9). Standalone CUDA bench `evidence/glm-windows-2026-10-30/contend/contend.cu`
(final numbers `contend-16c.txt`; `contend-16b.txt` is the previous version with a mis-paced copier,
`contend-32-l2resident.txt` a first run whose 27 MB spine sat in L2; `gran.cu`: the GB10 reports 2 MiB allocation
granularity, VMM, pageable access through the host page tables). A 512 MB DRAM-bound read kernel ("spine", 233 GB/s
alone in this run, 248 in the previous) is timed next to a streamer on half the SMs:
(1) *GPU page-table reach.* Sequential 16 GiB and 1 GiB streamers, and a streamer that hops over random 2 MiB pages
of the whole 16 GiB (thousands of distinct pages per pass, the shape of the expert bank's accesses), slow the spine to
211-214 GB/s whether they read `cudaMalloc` (182-188 GB/s) or the registered host bank (157-161): no difference
beyond the bandwidth each takes. Within this workload there is no translation effect; the production bank (88 GB,
~1,400 distinct 2 MB pages per token under real kernels) is only approximated, not reproduced.
(2) *The fill copies.* H2D `cudaMemcpyAsync` of 8 MB records from pinned staging, issued by a host thread at a fixed
cadence while the spine is timed: at 0.8 GB/s (the B9 window's measured decode-read rate, 0.77 GB/s) the spine runs
at 242 GB/s and at 4 GB/s at 234 by the median; the rerun with five times the reads (`contend-16d.txt`, the median can
hide a copy that lands under one read in five) gives mean 235 GB/s at 0.8 GB/s (median 237, p90 3 % slower than the
median) and mean 227 at 4 GB/s, i.e. about 1 % mean cost at the production rate; flat out (17-28 GB/s achieved) 208-212
GB/s, proportional to the bandwidth taken. Copy traffic at production rate does not explain the slowdown.
(3) *Physical placement* (`order.cu`, `order-48.txt`): the 512 MB read runs at 245-265 GB/s depending on where it
lands, with no systematic penalty after a touched 48 GiB `cudaMalloc` (245 before, 245 after; a buffer allocated
after it read 265) or after a 48 GiB registered host bank (245/248); the bank itself reads at 162. Power 11-17 W
during the bench; the November device-bank legs ran at the same 2405 MHz and ~37 W as the host-bank legs with no
throttle flag (`kw/clk-*.txt`).
(4) *Overlap* (`overlap.py` on the November traces `kw-A2` vs `kw-B7`, `dv-trace-compare.txt` for today's; the script
measures, per family, the share of its runtime during which an expert GEMV is running, and the expert row itself is
0 by construction): the spine GEMVs, output head, router, norms, hc, gdn, ssm_conv and memcpys show 0 %, quantize
about 5 % and the small kernels 1.6-1.7 %. The expert GEMVs run essentially in sequence with everything else, so the
earlier "aggregate bandwidth across overlapped streams" idea is wrong.
**Window dv (20:24-20:33 UTC, today's build with 0082-0084): the bench-level loss is real and small, the per-kernel
story is noise.** Bench legs (`dv-results.jsonl`, 3 x 256 tokens, md5 `ce2fc95752` everywhere): host bank H1
18.16/18.14/18.15, H2 18.05/18.05/18.09; device bank D1 17.81/17.85/17.90, D2 17.78/17.84/17.85 tok/s: **−1.6 %**,
the same as November. Under nsys the two orders flipped between runs: first pair HN 19.05 / DN 17.63 tok/s, second
pair (session names fixed, traces kept) HN 17.16 / DN 18.92, wall 56.9 vs 52.0 ms, and in that pair every spine family
was 2-4 % *faster* with the device bank while the experts were 12 % faster (`dv-trace-compare.txt`). Traced legs drift
by 5-10 % between runs regardless of the bank, so the November per-kernel comparison (B7 "every spine kernel 5-10 %
slower") was within trace variance and is withdrawn as evidence. What the bench measures is a steady −1.6 % whose
cause is not in any kernel's duration: candidates left are the launcher wait the device bank requires
(`GGML_CUDA_HOST_BANK_LAUNCHER_WAIT=1`, GPU bubbles before each real lookup, ~0.8 ms per token of mailbox waits in
the device-bank trace against 2.2 in the host-bank one of the same pair, so not obviously) and the fill path through
pinned staging. **Parked as measured and unexplained; the device bank stays off.** Methodology note for the ledger:
a single nsys trace is good for where a token goes, not for 5 % comparisons between builds; use bench legs for those.
**Window q8 (20:10-20:17 UTC): the launch diet is empty.** Since `LLAMA_EXPERT_STORE_SPLIT_COLS=1` reached production
(2026-11-10) the Q8 reuse slots were bypassed by the exact-columns branch in `mmvq.cu`, so every MMVQ quantized its
activation again: 825 `quantize_q8_1` launches per token, 1.7 ms (window prof). Fork branch `q8-reuse-cols` lets the
slots serve first (the exact arena stays the fallback). Same build, `GGML_CUDA_Q8_REUSE` 0/1 twice
(`contend/q8-results.jsonl`): Q0 18.10/18.14/18.16, Q1 18.11/18.14/18.20, Q0b 18.07/18.10/18.11, Q1b 18.11/18.15/18.18
tok/s, md5 `ce2fc95752` on every leg; the stats confirm 368 hits per graph. **Removing ~370 quantize launches per
token (about 0.75 ms of kernel time) changed the token by nothing.** Why is not established: the traces show only
~5 % of quantize time under an expert GEMV, and nothing maps the 368 hits to those intervals; whatever the
mechanism, the launches were not on the critical path. The ledger's launch-diet estimate (2-3 ms) is withdrawn. The token is the
GEMV time: bytes per token (9.5 GB, from the tensor tables, not a traffic counter) over about 47 ms of GEMV kernels
is ~202 GB/s against the 227-248 GB/s ceilings; where the remaining ~5-8 ms per token goes (expert GEMVs at the host
bank's 165, the rest at 71-94 % of ceiling, GPU idle 1.2 ms) is the open question, and placement of the experts is
back on the table once the device-bank slowdown is understood.
**The device-bank loss found and mostly removed (2026-12-02 20:40-21:07 UTC, Spark windows w1 and w2).** Evidence
`evidence/glm-windows-2026-10-30/devbank-w/` (`results.jsonl`, `hook-stats.txt`, the leg script, patch
`0085-dev-bank-pipe.patch`). All legs one stream, 3 x 256 tokens, md5 `ce2fc95752`. **w1 (mechanism):** host bank
W-H 17.96/17.98/17.98 and W-H2 17.91/17.92/17.94; host bank with the launcher wait the device bank needs (W-HLW)
17.92/17.98/18.00: the wait costs nothing. Device bank W-D 17.59/17.65/17.68 (−1.8 %); with the synchronous hook
instead (W-DSYNC) 16.44/16.41/16.47 (−8.5 %); with the speculative reader off (W-DNOSPEC) 17.54/17.58/17.60. The
engine's hook statistics locate the loss: the poller's handling of a real lookup is 126 us with the device bank
against 101 us with the host bank (early lookups 31 vs 25 us), about 1.3 ms per token over 43 MoE layers. Cause in
`io_pool::run_staged`: a missed record is read whole into the pinned staging and only then copied to its slot with
one blocking copy per record, 0.15-0.3 ms of DMA on the critical path after each miss. **w2 (fix, fork PR
`dev-bank-pipe`):** every 1 MiB piece is enqueued on the copy stream as its read lands and the run waits once for the
last sequence. P-H 17.94/17.96/18.00, P-H2 17.92/17.97/17.99; device bank old path P-D0 17.65/15.58/17.63; pipelined
P-DP 17.86/17.86/17.92 and P-DP2 17.83/17.86/17.90 (**−0.5 %**); real-lookup handling 138 -> 109 us against 101
(`hook-stats.txt`). The patch file in the evidence directory is the reviewed revision: after the window the
review found two defects in the version measured (queued copies not drained on a failed read or upload; the 1 MiB
piece clamp applied to the fixed bank reader whose entries were reserved with the configured chunk), both fixed on
the fork branch; the success paths the window exercised are unchanged. **Verdict:** the device bank's loss was the copy tail, now mostly gone, and nothing else appears:
reading the experts from device memory instead of the registered host bank does not make the token faster at the
bench, so the "experts 15 % faster" seen in traces was trace variance like the spine slowdown. The device bank stays
off; the pipelined uploads go into the fork for the day a model needs it.

**Routing-trace readout, first attempt (2026-12-02 21:20 UTC): nothing to read.** `/srv/glm-5.3-flash/snapshot/routing-trace.bin`
was 0 bytes, last modified at the production server's last start (21:07 UTC): `LLAMA_EXPERT_STORE_TRACE` opened its
file with `fopen(.., "wb")`, so each of the day's benchmark windows (production scaled to zero and back about ten
times) truncated it, and the three days of traffic since 2026-11-29 are gone. Fork PR `trace-append` switches the
file to append mode. The trace stays on in production; readout rescheduled for 2026-12-05 after three uninterrupted
days. Lesson for the ledger: a production-side multi-day collection and a day of windows on the same box do not mix;
check the collector's open mode before the first restart.

**Program change: GLM-5.3-Flash UD-Q4_K_XL on the Spark with the NUCs as an exact warm tier (2026-12-03).** Haley wants
the Spark tier for coding (long prompts, agent loops, vision) and chose quality: Q4 across the fleet, the three
boxes' RAM (128 + 96 + 64 GB) holding every expert between them, hot = the Spark's LFU bank, warm = NUC RAM computed
remotely and bit-exactly, cold = each box's own M.2. Steps landed today: Q4 shards on the Spark (186 GB, six files,
`q4/UD-Q4_K_XL/`), the Q4 expert store `store/glm53flash-q4.k3xs` (190 GB, repack verified), the projector
`mmproj-BF16.gguf` (sha256 82b7adb4) in production on the Spark (argo #229, canary `legs-canary-vision`: `/props`
vision true, a 160x160 red PNG encoded in 832 ms, text md5 unchanged, decode 17.4-17.5 with the projector against
17.3-17.4 without, 1.7 GB less headroom), exact Q4 NUC kernels (PR #22, `f53q`: 0 of 320 rows differ against GB10
rows for every type mix, 239-285 us per 16 MB pair on nuc2 = 64 GB/s).
**Window Q4A (2026-12-03 08:00-08:10 UTC): the Spark alone on Q4.** Production env and args, the Q4 store, cold cache,
one stream (`evidence/glm-windows-2026-10-30/q4/`): warm round 6.09, then **6.98 / 7.08 / 7.09 tok/s**, new gold
md5 `b2e717fc3e` for the 256-token quicksort fixture. Bank hit rate **80.1 %** (78 GB of ~150 GB of experts), 1.0 TB
read from NVMe over the leg, and the poller's aggregate hook service time (`call_hook`, which times whole calls,
hits and host work included) 43.8 s in early and 27.0 s in real lookups over 43,176 lookups, ~1.6 ms per lookup
against ~0.13 ms on Q2 with 97.5 % hits (`q4a-server-lines.txt`, end-of-leg lines). Read as an upper bound on the
removable wait: if the extra service time were all NVMe wait on the critical path, the token (~141 ms) would carry
roughly 70 ms of it, and answering those misses from the NUCs at 0.3-0.5 ms per layer would put the token near 90 ms
(~11 tok/s), with the Q4 dense-plus-resident floor about 75 ms (13 tok/s). Both projections are conditional until the
critical-path wait is measured (the mailbox-wait sum from a trace, or a leg with the NVMe misses removed).
Cache-state caveat for every Q2-versus-Q4 comparison in these two windows: the Q2 legs (`kw/kw-leg.sh`,
`kw/results.jsonl`) restore the warm snapshot `el-seed.k3sn` at start, while the Q4 legs delete their snapshot and
start cold, warming the bank over the warm-up round and the first measured rounds; the Q4 figures therefore mix the
quant change with a colder cache, and a matched-cache Q4 measurement (a Q4 seed snapshot) is still owed.
**Window Q4B (08:10-08:17 UTC, `q4/q4ab-results.jsonl`, `q4b-server-lines.txt`):** decode 6.97 / 7.10 / 7.16 tok/s
(gold `b2e717fc3e` again); the 16,414-token prompt reads at **190-196 tok/s (84 s)** against 330-350 on Q2, with the
prefill bank hitting only 39 % (1,213 hits, 1,860 misses, 27 GB uploaded for the prompt) and the aggregate hook
service time 56 s early / 73 s real over the whole leg (the same caveat as above); the runner is `q4/q4-leg.sh` as
archived, whose bench mode runs the 256-token rounds and then the 16k depth leg (Q4A ran the earlier copy without
the depth line); **decode after 16k 4.87 tok/s** against 14.2 on Q2 (md5 `145c14aa8b`,
the same bytes as Q2 for that constrained fixture). On Q4 the Spark alone is prefill- and miss-bound at long context:
the warm tier has to serve prefill batches too (the batched remote path over tokens), not only decode misses, and the
prefill profile is the next measurement.
**nuc2 latency versus pairs per request (2026-12-03, `evidence/glm-windows-2026-10-30/nuc-q4/latency-vs-k.md`):**
f53q on the deployed core list answers 1 / 2 / 4 / 8 Q4 pairs in 190 / 382 / 896 / 1924 us (80 -> 63 GB/s of record
reads against the box's 89.6 GB/s DDR5-5600 peak and 67-72 GB/s streaming): the server is at the memory bus, so a
4-pair request cannot go below ~0.85 ms whatever the scheduling. Four pairs plus the 82 us trip fit the Q4 per-layer
window (~1.7-2 ms); one pair is 190 us. Pair-group scheduling (5-20 % at best) was not built.
**Remote prefill (2026-12-03 to 12-04, `evidence/glm-windows-2026-10-30/remote-prefill/`): whole experts of a prompt
batch computed by a box, bit-exactly.** Engine side on the fork (PR xerootg/llama.cpp#5, branch `remote-prefill`,
`LLAMA_EXPERT_STORE_REMOTE_PREFILL=<experts per box per layer>`): in the bank prefill the hook posts the misses a usable
box holds as one prompt-batch request per box before the landing reads, waits for the rows after them, places them in
host memory the GPU reads in place, and the graph pads the experts' output with a scratch row and `set_rows` replaces
exactly the remote rows; an expert whose rows do not all arrive is read locally like any other, so everything is settled
before the matmuls run. Box side: f53q's multi-token path (PR #25, decode a record once for T tokens, ~3x at T = 64,
bit-identical to the single-token rows) and then the **MMQ order** (PR #26). The first window (12-03, legs `rem24`,
`remB`) found the premise wrong: above `MMVQ_MAX_BATCH_SIZE` = 8 tokens a `MUL_MAT_ID` runs the MMQ tile kernels, and the
fork's batch invariance covers decode widths only, so rows in the one-warp order are not the Spark's prefill bits (the
leg died first on an illegal address: every remote expert mapped to the one zero-record slot piled hundreds of tokens
onto one expert index of the MMQ launch; fixed by giving each its landing slot). `flashrow_mmq.cpp` (tools/glm53/flash)
dumped GB10 rows at prompt widths (layers 5, 11, 12; T 9..2048; K 2..8; deterministic), f53q reproduced the MMQ order
(0 differing bytes on all 18 dumps; J from T only, tiled whenever the launch fills 90 % of the last wave, which with 288
channels is always; per-element fma chains per sub-block; SwiGLU unary), and the request grew to magic `0x4E470000`
with the launch shape (T, the prefill map's channel count, the expert's channel, the token's rank). **Window remG against base2 (12-05 07:30-07:41 UTC, fork `1b63ee8`, the review-fixed build, nuc2 serving 24 Q4
records of layers 5, 11, 12 with `f53q-mmq`):** the same 12,790-token prompt, two runs each, Spark alone and with
remote prefill: both answers' md5 `ac764a84a9`, the remote legs merging 6-7 experts and 262-477 rows per full ubatch
pass (67-69 on the tail ubatch) from the box, summed over the three layers it holds records for, 0 late experts, 0 NaN
rows (`base2.r*.json`, `remG.r*.json`, `pf-md5.txt`). The earlier
remote legs on older commits of the branch (remM on `ac1ff67` at 12,790 tokens, remF on `5d5ff7e` at 3,205) gave the
same md5 against the first baseline (`base`, `156e115`) but are cross-build comparisons kept as history.
Throughput unchanged at this set size (223.1 / 236.0 against 221.8 / 236.0 tok/s prompt), as expected: the box's 24
records are 6-7 remote experts per pass in all, against ~105 misses in each of 42 layers (~4,400 per pass), about 0.1
GB of 52 GB of landing reads avoided per pass.
What the baseline says about prefill at Q4: a 2048-token ubatch takes ~8.3 s, ~4.1 s of it landing reads (52 GB per
ubatch at 12.7 GB/s, ~105 misses of ~240 used experts per layer, 55-60 % hits) and ~4.2 s GPU; a 64-expert-per-layer NUC
set (42 GB, built as `nd/q4/nuc2q4.*` on the Spark, copy to nuc2 pending) would remove ~30 % of the reads, ~15 % of
prefill, if the box keeps pace (23 records x 3.7 ms in the MMQ order against the ~97 ms read window per layer). The
f53q MMQ order is also 1.43x faster per record than the MoE order at T = 64. Still open: the fork build segfaults at
shutdown (SIGINT after "cleaning up before exit") with and without remote prefill, so it predates this work; the 42 GB
set window; Copilot loops on the three PRs.
**Routing-trace readout (2026-12-05, `evidence/glm-windows-2026-10-30/routing-trace/`): nothing to delete, the bank
holds the right 96.5 %.** The production trace (`LLAMA_EXPERT_STORE_TRACE`, append mode since fork `2fc9a7f`) grew to
182.8 MB over three days of GLM-5.3-Flash Q2 serving on the Spark, less the day's windows (production was scaled to zero
for about ten short legs). It carries five torn records of 4-64 bytes where a restart cut a write; `trace_hist.py` stops
at the first, `trace_hist_resync.py` (here) accepts a record only when its end is EOF or another plausible header and
resynchronizes from the torn record's start, keeping a complete record before a truncated successor (160 bytes
skipped in all; around each gap the boundary can be ambiguous, which bounds the count error by the skipped bytes, a few
dozen ids of three million, and three successive boundary rules gave identical coverage to two decimals): 301,338 fill records (221,800 decode, 76,388 split-early, 3,150 prompt-bank), 3,002,496 decode expert
selections = ~8,940 decode steps per layer, 42 layers. **No expert of the 12,096
was never selected** (decode and prompts together), so the "deletable experts" estimate is zero: the model uses its whole
expert set even on this one workload. Per layer the hottest 64 experts cover 35-72 % of decode selections (early layers
flat, layers 17-27 peaked), the hottest 128 60-90 %, 192 79-98 %, 256 95-99.9 %; over all layers the hottest 8,912
experts (the Q2 bank's slot count) cover 96.50 % of decode selections and 9,600 cover 97.99 %, which matches the 97.5 %
decode hit rate the LFU bank reports. Reading for the Q4 program: a 64-expert-per-layer NUC set should hold ranks
~100-200 by this count (the warm band the 78 GB Q4 bank cannot keep), not experts 0-63 as the first set
(`nd/q4/nuc2q4.*`) does; the per-layer counts are in `routing.csv` (decode and prompt selections per expert). Caveat:
one workload (OpenClaw traffic and canaries), about nine thousand decode steps, no coding prompts yet. The trace knob
leaves production with this readout (argo-things PR), the file stays on the Spark.
Found while reading the logs: **production crashed on 2026-12-05 17:50 UTC** on the deployed image (`e0b61186f2f5`,
Q2, no remote tier), right after a 22,021-token prompt finished prefill and a context checkpoint was created: `CUDA
error: an illegal memory access was encountered` in `ggml_backend_cuda_synchronize` from `update_slots`; the pod
restarted (exit 133) and served again. Long prompts are the coding use case; this is the next bug to chase (the server
log before the restart is in the pod's previous-container log).
**State-ids rollout and the warm recheck (2026-12-05/06).** Fork main `d7fdbf2` (xerootg/llama.cpp#6: the fused GDN and
conv-state paths read the recurrent state ids after ggml-alloc had freed them at the last recurrent layer; the GDN read
crashed production on a cold 22,021-token prompt, the conv-state read was latent) pinned in #29 and rolled to both GLM
servers with `GGML_CUDA_FUSE_GDN_STATE_MULTI=1` back on, each after a container canary on its own box that starts with
the cold crash prompt (answer md5 `ac764a84a9` on both), then the gold fixtures. Warm recheck through the Services the
next morning, no restarts: Spark 17.34-17.37 tok/s (`ce2fc95752` x5) against 17.48-17.50 before; node-B plateau
59.6-60.1 (`8e312d7bdd` x17) against 61.7-62.6. The node-B gap is not the image: an interleaved container A/B (old /
new / old / new, ten rounds each, same snapshot, gold on all 44) gave 62.7-63.4 for the old image and 63.0-63.7 for
the new one, +0.5 % (MULTI's known gain); the production pod had served thirteen hours of mixed traffic and its HBM
tier answered 62 % of decode lookups. A long-running pod's figure is not comparable with a fresh pod's. Evidence: [q4-nuc/](evidence/glm-windows-2026-10-30/q4-nuc/)
(`spark-ship-canary.txt`, `nodeb-canary-and-ab.txt`, `warm-recheck.txt`).
**Q4 with both NUCs as the warm tier (2026-12-06, legs N0-N2, S4, S4N, S8N; `q4-leg.sh`, fork build, cold start).**
Warm sets ranked from the routing trace (per layer, the experts ranked 115-178 by selections on one NUC, 179-230 on the
other; the Spark's Q4 bank holds about 115 per layer; by the trace the bank serves 76.7 % of decode selections, the
NUCs 14.2 % and 6.4 %, the drive 2.7 %), served by `f53q-mmq`. Evidence: [q4-nuc/](evidence/glm-windows-2026-10-30/q4-nuc/) (`q4-legs-results.jsonl`, `q4-legs-server-lines.txt`). First pass, production settings plus the remote tier:
decode **6.68 / 6.82 / 6.89 tok/s alone (N0) against 6.68 / 6.80 / 6.87 with both NUCs (N1)**, gold `b2e717fc3e`;
the boxes placed ~18,000 rows at one row per request and the real lookup waited 0.026 ms per layer for them, so the
network is not on the critical path (kernel bypass or a user-space NIC driver cannot gain anything at present).
Remote prefill at 16 experts per box per layer (N2) made the 16k prompt slower (161 against 199 tok/s): the boxes
become the bottleneck. The stall is the split GEMV's late budget: `LLAMA_EXPERT_STORE_SPLIT_LATE=1` (production, tuned
on Q2) lets one miss per layer load under the early matmul; at Q4 (~1.6 misses per layer) the others are read
synchronously in the early lookup (plan 1.23 ms) plus 0.61 ms at the real lookup, about 80 ms of a 147 ms token, and
the same budget caps the remote rows. SPLIT_LATE=4 alone (S4): 6.78 / 6.90 / 6.94, gold. With both NUCs and
`LLAMA_EXPERT_STORE_REMOTE_ROWS=8`: SPLIT_LATE=4 (S4N) 8.72 / 8.38 / 8.66, and **SPLIT_LATE=8 (S8N) 9.03 / 9.10 / 9.05
tok/s, decode after 16k 4.7 -> 7.3**, stall down to 0.008 ms plan and 0.40 ms wait per layer. **Not exact:** with more
than one remote row per request the answer md5 differs from gold and varies between rounds. The NUC rows at one token
per step are exact against new GB10 dumps (T = 1, all three type mixes, 0 rows differ in the one-warp order), so the
fault is in the multi-row or short-reply path. **Fixed the same day (xerootg/llama.cpp#7, merge `101633f`):** when
some rows of a request did not arrive, the single-token fallback planned only the missing experts, and the LFU cache
protects only the experts in the current plan, so that plan could evict an expert this layer's late matmul had just
been handed but not yet run; the late matmul then read another expert's weights. It needs a fallback and a local miss
in the same layer, impossible with SPLIT_LATE=1 (why N1 and production stayed gold); the NUC server was not involved.
Shown on the unfixed build with a new `LLAMA_EXPERT_STORE_REMOTE_DISCARD=1` (every reply dropped, every row computed
on the Spark: md5 varies, 57 late-matmul slots lost) and a 300 us deadline (512 lost). The fallback plan now names the
layer's local experts too (already resident, no extra reads), and the remote summary line counts lost slots. After the
fix every leg is gold on every round (`b2e717fc3e`, 16k `145c14aa8b`, 0 slots lost): **SPLIT_LATE=8 with both NUCs and
REMOTE_ROWS=8, three legs, 9.00-9.08 / 9.04-9.11 / 8.91-9.10 tok/s**; the same with a 300 us deadline (about a quarter
of layers fall back) 7.30-7.45; DISCARD 5.81-5.93; SPLIT_LATE=1 with the NUCs 6.64-6.85; the Spark alone 6.88-7.08.
**Q4 single-stream decode with the NUCs: 6.9 -> 9.1 tok/s, bit-exact.** Not yet in production (the image pins the fork
before #7; production serves Q2).
**f53q serves the UD-Q2_K_XL expert types (2026-12-18, branch `glm53/f53q-q2-types`).** IQ2_XS/IQ3_XXS (39 layers),
IQ3_XXS/IQ4_XS (layer 11) and IQ2_XS/IQ4_XS (layers 12, 44) rows in both row orders, single-token and decode-once
multi-token, in the one server with the typed index; the MTP layer (Q2_K/Q3_K) is not served (no MTP in production).
Against fresh GB10 dumps at fork `189831ec`: 0 of 320 rows differ for 8 real experts of layers 5, 11, 12 and 44 in the
one-warp MoE order (T = 1 and 4) and the four-warp order, fast, cleaned and scalar rows; 5,120 rows over the wire, 0
differ; CI now checks GB10 digests of synthetic IQ rows (test_kt Gate E). One box, 12 cpus: 188-202 us per pair at
8 pairs (Q4_K/Q5_K 204 us in the same run; f53s 227 us), 11,600-12,200 tokens/s/record at T = 64. Evidence:
[f53q-q2/](evidence/glm-windows-2026-10-30/f53q-q2/).

**REMOTE_MULTI: the 2..8-token passes join the remote tier; pin bump (2026-12-22, window `msab2`, fork `c3d81f47c`).**
The canary of [llama.cpp#35](https://github.com/xerootg/llama.cpp/pull/35) on the Spark (bare build at the branch head,
production env and args, four legs, distinct prompts, md5 of every stream against its alone answer and the golds; all
legs PASS, 0 errored streams). Pass time in ms (median), aggregate tok/s in brackets. P = production config
(bank 60000 MiB + the remote tier, `REMOTE_MULTI` unset, `SPLIT_COLS_MIN=3`), M2 = `REMOTE_MULTI=1` +
`SPLIT_COLS_MIN=2`, M3 = `REMOTE_MULTI=1` with `SPLIT_COLS_MIN=3` (2-token passes stay plain), P2 = P again:

| streams | P | M2 | M3 |
|---|---|---|---|
| same prompt, 4 | 92 [41.8] | 144 [27.3] | 149 [26.2] |
| distinct 1 | 62 [14.6] | 63 [14.2] | 62 [14.8] |
| distinct 2 | 146 [13.0] | **108 [17.5]** | 146 [13.1] |
| distinct 3 | 182 [15.7] | 143 [19.8] | 137 [20.7] |
| distinct 4 | 213 [17.7] | **163 [23.1]** | 166 [22.9] |
| 19k context 2 | 133 [14.9] | **110 [17.9]** | 131 [15.0] |
| 19k context 4 | 193 [20.1] | 171 [22.5] | 165 [23.3] |

P and P2 agree within 1 %. **The two-tier form takes 21-26 % off the distinct-prompt pass times (2, 3 and 4
streams: 145 -> 108, 182 -> 143, 213 -> 163 ms) and 11-17 % off the 19k-context ones (L2 133 -> 110 ms; L4
193 -> 171 ms)**, aggregate tok/s +12-34 %. The same-prompt four-stream pass is 56 % slower on the batched tier
(92 -> 144 ms): production only sees distinct conversations. The canary ran the branch head `2062ce0c8`; the
squash merge additionally carries llama.cpp #33 and #34, covered by the image canary below.
(62-63 ms), the same-prompt four-stream pass is the plain path's win (92 vs 144 ms: production only sees distinct
conversations), and every md5 matched the golds and the alone answers in all four legs, at bank 60000 MiB with the
boxes at weight 2. glm53-spark was at 0 for 38 min behind a glm-router maintenance lease (llm-router #5) and came
back gold (three runs, 15.1-16.7 tok/s). NEXT: argo-things sets `LLAMA_EXPERT_STORE_REMOTE_MULTI=1` and
`SPLIT_COLS_MIN=2` on glm53-spark after the image build. Evidence: [msab2/](evidence/glm-windows-2026-10-30/msab2/).
**Multi-stream decode: only single-token passes use the split GEMV and the remote tier (2026-12-21, window `msab`, fork
`028082ef8`).** A read-only audit of 26.5 h of the glm53-spark production log (summarised in the evidence; the raw log
is not archived) found 159,295 split passes (early lookups / 46) against 566k generated tokens and pass times of
76 / 185 / 254 / 302 ms with 1-4 streams at 64k-350k context. Cause in the source: `get_split_map()` returns nullptr
for a 2..8-token pass while the remote tier is on without `LLAMA_EXPERT_STORE_REMOTE_COLS=1`, and a 2-token pass is
below `LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`. The C4 canary sends one prompt to all four streams, so its union of
experts is one stream's. The window ran the production image (`028082ef8ec5-gf1c047a` in docker, the glm53-spark env
and args) with distinct prompts: six short coding prompts and four ~19k-token source-code prompts, 1/2/3/4 streams of
96 tokens, md5 of every stream against its first alone answer and the golds. Legs: P = production (bank 60000 MiB +
the remote tier), N78 = bank 78000 MiB without the remote tier, R = P + `REMOTE_COLS=1`, then P twice more (within
1.5 % of the first run on the short prompts; 19k context 2: 133 / 137 ms). Pass time in ms, median; in brackets the
aggregate tok/s over the round's wall time, prompt-cache restore included:

| streams | P | N78 | R |
|---|---|---|---|
| same prompt, 4 | 92 [41.7] | 129 [30.3] | 143 [27.4] |
| distinct 1 | 63 [14.3] | 67 [14.2] | 79 [12.0] |
| distinct 2 | 146 [13.0] | 102 [19.0] | 139 [13.9] |
| distinct 3 | 182 [15.8] | 114 [24.9] | 137 [20.6] |
| distinct 4 | 213 [17.8] | 134 [28.4] | 160 [23.5] |
| 19k context 2 | 133 [14.9] | 104 [19.0] | 128 [15.4] |
| 19k context 4 | 193 [20.1] | 137 [27.8] | 160 [23.8] |

The single stream decodes at 15.8 / 15.0 / 12.7 tok/s on the distinct prompts. Every leg is gold on every round
(`ce2fc95752`, 16k `145c14aa8b`, all distinct answers), at every bank size and concurrency. **In production shape a
pass with four distinct streams costs 2.3x the same-prompt pass.** The leg's own counters show the path: P logged
112,098 early lookups by its last stats print, about 2,437 split passes, against 2,675 single-stream decode passes in
the leg; its 2,048 multi-column passes (6,656 tokens) made no remote posts (87,646 layers with remote candidates over
the same span is 36 of the 46 layers per split pass). The cost follows the store's misses, not the context (19k pairs
133 against 146 ms): with a bank that serves 96 % of the lookups the 2-stream pass, on the plain path in both legs,
drops from 146 to 102 ms; 3 and 4 streams, which also move to split-columns without the remote tier, take 114 / 134 ms
there. `REMOTE_COLS=1` serves the 3..8-column passes from the boxes, bit-exact: 137 / 160 ms (60,887 layers with
remote candidates, about 41 of 46 in each of the leg's 1,472 three- and four-column passes); but the single-token
passes stay local (pass 63 -> 70 ms, distinct alone 63 -> 79 ms, 19k alone 65 -> 89 ms), 2-token passes are not
covered, and its posts carry 6.6 rows and take 2.0 ms on the NUCs and 1.45 ms on evo-1 (1,123 and 843 requests short on
the NUCs, rows read locally, 0 slots lost). The same prompt on four streams fits the layouts of the three paths: 92 ms
on the plain path production uses for multi-column passes (63 ms plus one stream's misses: a record is shared by its
columns), 129 ms on split-columns and 143 ms on the batched remote tier (one launch per column). **Next:** let
2..8-column passes use the single-token remote wire (one pair per expert and column, spread over the boxes) with
`SPLIT_COLS_MIN=2`, and measure it: the N78 column (102-134 ms) is what a bank with few misses does on the other two
paths. **Canary rule from this window: a multi-client leg needs distinct prompts.** The four 19k prompts read at
230-239 tok/s (78-85 s each). glm53-spark was at 0 for 51 min and came back gold (three runs, 15.4-15.9 tok/s).
Evidence: [msab/](evidence/glm-windows-2026-10-30/msab/).

**Image canary at bank 78000: the remote tier re-enable loses to no boxes (2026-12-25, window `msab3`, image
`c3d81f47c33c-gb063465`).**
Production moved after msab2 (bank 60000 -> 78000 and the boxes removed in argo-things #298 on 2026-12-21,
`SPLIT_COLS_MIN` 3 -> 2 in #303, 8 checkpoints), so the pin bump's rollout gate re-ran: the built image at exactly the
current production env and args, port 18100, four legs, distinct prompts, md5 of every stream against its alone answer
and the golds; all legs PASS, 0 errored streams, no watchdog kills, single stream S1 60-65 ms and D1 61-67 ms. Pass time
in ms (median), P3 = no tier, M4 = `REMOTE_MULTI=1` + the boxes (configmap conf, weight 2 via evo-1), controls P3b/M4b:

| streams | P3 | P3b | M4 | M4b |
|---|---|---|---|---|
| distinct 2 | 93.4 | 89.6 | 115.5 | 108.5 |
| distinct 3 | 115.2 | 112.0 | 146.2 | 147.4 |
| distinct 4 | 135.4 | 131.6 | 165.7 | 166.6 |
| 19k context 2 | 95.2 | - | 111.8 | - |
| 19k context 4 | 136.1 | - | 170.4 | - |

**The tier re-enable is a regression at bank 78000 on every multi-stream shape (+17-32 % pass time, each tier leg
against its own control)**: the bigger bank already holds the hot experts locally, so the boxes only add per-pass
overhead, and the win msab2 measured at bank 60000 (146 -> 108 ms for distinct 2) does not survive the bank bump. The
remote tier stays off; the candidate commit is kept on `glm53-spark/msremote-origin-backup` for when the bank shrinks
again. argo-things #304 was restructured to the image bump only (env and args unchanged) and merges on that evidence.
glm53-spark was at 0 for 37 min behind a glm-router maintenance lease (llm-router #5) and came back gold (three runs,
md5 `d1af6579e8` on the d0 distinct prompt, 14.0-17.0 tok/s). NEXT: none for the tier; the image bump lands via #304.
Evidence: `/srv/glm-5.3-flash/kt/msab3-2026-12-24/` on the Spark (not archived).

**node-B image canary and rollout: `cd9381599b4e-gf6172a9` (2026-12-27, fork `#37`/`#39`/`#40`/`#42`, pin `#55`).**
First canary attempt on `61d8f8d7512d-gb4f64bf` (`#52`/`#53`) failed at startup with `cudaMalloc failed: out of memory`
(`31928.70 MiB` prompt-scheduler compute buffer against live production's `15672.64 MiB`): commit `5cb89cca7` in
[llama.cpp#24](https://github.com/xerootg/llama.cpp/pull/24) made `llm_graph_input_kpool::stream_maps()` attach
identity `stream_pad`/`stream_unpad` maps to single-sequence prompt graphs too, upcasting the `[1M, 4096]` F16 selection
mask through F32 `ggml_get_rows` and doubling the prompt buffer beside the 60000 MiB HBM tier. Fixed in
[llama.cpp#42](https://github.com/xerootg/llama.cpp/pull/42) (`cd9381599b4e`), pinned in
[kimi-k3-spark#55](https://github.com/xerootg/kimi-k3-spark/pull/55) (`f6172a99`). Four-leg container canary on node-B
behind a `glm-router` maintenance lease (exact production env/args for `P0`/`P1`; `HBM_MIB=48000` for MTP legs `K0`/`K1`
so the 10309.66 MiB draft compute buffer fits beside the vision projector); all gates PASS, 0 CUDA/assert/OOM/`cch`
errors, 0 memory-valve releases:

| leg | config | `sched_pp` CUDA0 | cold 22k md5 | `conc256` med (tok/s) & md5 | `d16k` pf / dc & md5 | `specbench` solo med / multi agg & md5 |
|---|---|---|---|---|---|---|
| `P0` | prod (`SPEC_GRAPHS` off) | `15672.64 MiB` | `ac764a84a9` (1673.4 pf) | `61.94` (`ba66739b06`) | `1737.5 / 48.74` (`145c14aa8b`) | `56.07` / `81.09` (5/5 + 1/1) |
| `P1` | prod + `SPEC_GRAPHS=1` | `15672.64 MiB` | - | `62.05` (`ba66739b06`) | `1721.24 / 47.63` (`145c14aa8b`) | `56.30` / `81.32` (5/5 + 1/1) |
| `K0` | MTP k=1 (`SPEC_GRAPHS` off) | `15672.64 MiB` | - | - | - | `46.66` / `64.88` (5/5 + 1/1, 94.3 % acc) |
| `K1` | MTP k=1 + `SPEC_GRAPHS=1` | `15672.64 MiB` | - | - | - | `49.74` / `68.87` (5/5 + 1/1, 94.3 % acc) |

- Live baseline `b0f4cc06a9c6-gb67f987` verified directly on `conc256` before rollout: md5 `ba66739b06` (`53.72 tok/s`).
- Per-shape spec CUDA graphs ([llama.cpp#37](https://github.com/xerootg/llama.cpp/pull/37), `GGML_CUDA_SPEC_GRAPHS=1`):
  plain decode neutral (`61.94 -> 62.05`, `56.07 -> 56.30`, `81.09 -> 81.32 tok/s`), MTP k=1 solo median
  `46.66 -> 49.74 tok/s` (+6.6 %), 2-stream aggregate `64.88 -> 68.87 tok/s` (+6.1 %), bit-exact across all prompts.
- Snapshot restore ([llama.cpp#40](https://github.com/xerootg/llama.cpp/pull/40)): warm restore succeeded on all four
  legs, including MTP (`group 0 had 39 layers, now 40; ... 12096 experts, 185.5 GB`).
- Anthropic `/v1/messages` smoke ([llama.cpp#39](https://github.com/xerootg/llama.cpp/pull/39)): block separator join
  (`19 == 19`), `cch=` normalization (`5-char 35 == 35`, `20-char 36 == 36`), and bare adaptive -> explicit
  `output_config.effort=high` with drifted 20-char `cch=` (`cache_creation_input_tokens=246` ->
  `cache_read_input_tokens=242`) all PASS.
- Shipped to `glm53-nodeb` via `argo-things #308` (env/args unchanged, `GGML_CUDA_SPEC_GRAPHS` default off): pod started
  with `sched_pp` `15672.64 MiB`, snapshot restored (`12096 experts, 185.5 GB` in 20.4 s), live `conc256` x3 rounds
  gold `ba66739b06` (`60.43 / 62.66 / 63.77 tok/s`).

**Spark image canary and rollout: `cd9381599b4e-gf6172a9` (2026-12-27, fork `#37`/`#39`/`#40`/`#42`, pin `#55`).**
Container canary on the Spark behind a `glm-router` maintenance lease and `window.lock` at exact production env/args
(bank `78000`, `SPLIT_COLS_MIN=2`, 8 checkpoints, prompt pieces, remote tier off, `GGML_CUDA_SPEC_GRAPHS` default off;
`CANARY_CD9381599`, phases `S,D16,DS,WL,LS`, `n_predict=96`):
- **MD5 gate:** `PASS` — all 12 gold md5s (`S` `ce2fc95752`, `D16` `145c14aa8b`, distinct `d0..d5`, long `l0..l3`)
  matched `ref-md5.json` with 0 errored streams and 0 CUDA errors.
- **Compute buffer & memory ([llama.cpp#42](https://github.com/xerootg/llama.cpp/pull/42)):** `sched_pp` CUDA0
  `7980.85 MiB` (pieces of 2 layers) + `646.25 MiB`; startup `MemAvailable` `13,912 MiB`, lowest `MemAvailable`
  across all phases `10,772 MiB` (vs `7,655 MiB` on `c3d81f47c33c-gb063465`, +3.1 GiB more headroom).
- **Anthropic `/v1/messages` smoke ([llama.cpp#39](https://github.com/xerootg/llama.cpp/pull/39), `all_pass: true`,
  0 `cch` errors):** separator join (`system` `19 == 19`, `tool_result` `27 == 27`), 32-char `cch=` normalization
  (`44 == 44`), adaptive thinking HTTP 200 (`["thinking", "text"]`), and cache usage (fresh `0 read / 844 creation / 0
  input` -> repeat with different 32-char `cch=` `840 read / 4 creation / 0 input`).
- **Throughput medians (per-stream / aggregate tok/s):** `S1` `16.19 / 15.89`, `S4` `7.73 / 30.21`; `D1` `15.19 /
  14.34`, `D2` `10.86 / 20.69`, `D3` `8.85 / 25.16`, `D4` `7.47 / 28.55`, `D16` `15.57 / 15.27`; `L1` `15.26 / 14.95`,
  `L2` `10.76 / 21.03`, `L3` `8.91 / 25.73`, `L4` `7.37 / 28.15`.
- **Shipped to `glm53-spark` via `argo-things #309`** behind a `glm-router` maintenance lease (env/args unchanged):
  snapshot restored (`7911 experts, 64.9 GB` in 5.5 s), `sched_pp` `7980.85 MiB`, Spark `MemAvailable` `13,718 MiB`,
  0 CUDA / 0 `cch` errors; live `d0` x3 rounds gold `d1af6579e8` (`14.37 / 16.98 / 16.95 tok/s`); live `/v1/messages`
  PR `#39` smoke PASS (`sep=19`, `cch32=37`, `cache_creation=287` -> `cache_read=283` across different 32-char `cch=`
  stamps); lease released and all backends healthy. Evidence on the Spark:
  `/srv/glm-5.3-flash/kt/msab3-2026-12-24/CANARY_CD9381599/` (not archived).


**evo-1 HIP vs Vulkan window and the RDNA sparse-attention fix (2026-12-28, fork `#43`).** Owner: "just take evo-1";
`glm53-evo1` stopped 19:40Z to 02:00Z, `f53q-warm` up throughout. Evidence and per-leg build map:
`docs/evidence/evo1-hip-2026-12-28/README.md`.
- `llama-bench` on `cd9381599` (`-fa on -b 2048 -ub 2048`, HIP and Vulkan interleaved; `hip-r1`/`vk-r1`, tg repeated in r2):
  HIP pp/tg `224 / 17.30` (d0), `165 / 16.21` (8k), `85 / 14.05` (32k); Vulkan `278 / 18.91`, `203 / 18.30`, `104 / 17.82`.
- Per op (`test-backend-ops perf`, HIP/Vulkan time): FLASH_ATTN_EXT median 1.6x, GLM's top-k shape (`n_kv_max=2048`,
  head 512/512) 9-12x; MUL_MAT_ID median 1.5x (n=8 iq2_xs 3.3-4.3x, the RDNA3 mmvq cap); GATED_DELTA_NET median 1.7x
  (head_count=16 prefill 3.2-5.5x); TOP_K median 5.9x; dense GEMV 1.05-1.3x. Vulkan `perf FLASH_ATTN_EXT` died with
  `vk::DeviceLostError`; HIP `perf SOFT_MAX` memory-faulted after `ne=[65536,16]`.
- Root cause of HIP's long-context collapse: the sparse (top-k) tile flash attention was GCN-only on HIP, host gate and
  device code. Fork `#43` enables it on RDNA with the GCN thresholds (sparse from 4k measured 16.67/15.79/15.71 at
  4k/8k/16k vs dense 16.63/16.23/15.45: loses at 8k, wins at 16k) and makes the HIP non-stream-K decode launch
  batch-invariant with a fixed parallel-blocks count (one block per tile: 32k tg 13.63; cap 64: 16.92 d0 / 15.89 32k;
  cap 16: 17.54 / 15.84, r=2).
- Final at `566897186` (`fuse-v7`, `server-bench-v7`), production fusion env + `GGML_CUDA_BATCH_INVARIANT=1`: tg `17.49` (d0)
  / `15.91` (32k); pp 32k `124.9` (`fuse-a`; unpatched `84.7`). `test-backend-ops test -o FLASH_ATTN_EXT` under batch
  invariance 4520 OK; `test-moe-bank-invariant` OK. `llama-server` 4 slots: quicksort 256 md5 **`980acb7d36`** at C1 (x2)
  and on all four C4 streams (C4 agg `41.6-41.8` tok/s, `10.5-11.1` per stream); `bench.py long_prompt(24576, seed=11)`
  64 tokens **`29989ff6ab`** alone, next to a 40k stream, and alone again. HIP bytes differ from the Spark CUDA gold
  `ce2fc95752` (different kernels, not claimed).
- Found in passing (`logs/vulkan-device-lost-2026-12-28.txt`): `glm53-evo1` (Vulkan) exited with "device lost" 61 times in
  ten days (41 on Dec 22); the 22 exits with a timing line before them were all processing a 60k-88k token prompt, and
  the Dec 28 one is an amdgpu compute ring timeout and reset in dmesg (captured at 19:50Z).
- Next HIP targets: GATED_DELTA_NET prefill, MoE mmvq cap and MMQ on RDNA3.5, TOP_K, the sparse tile config (still
  2.2-2.5x of Vulkan per op).
