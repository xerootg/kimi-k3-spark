# Kimi K3 roadmap: what we are doing next, in order, and where it stands

Living document. Update it whenever a step starts, finishes or changes, with the date and the measured numbers. The ledger
(`docs/experiments.md`) keeps the full record of every experiment. This file is the plan and its status.

Haley's unconventional ideas and their sanity checks live in `docs/ideas.md`; check it before proposing a direction.

## Goal and rules

- **Goal.** A research demonstration that pooled commodity hardware gives sovereign, usable inference of a very large model (Kimi K3,
  2.8T MoE). Reliability first, speed second.
- **Quality rule.** No quality loss: output bit-identical at temperature 0, relative to the UD-IQ1_S checkpoint.
  - **Spark gold md5:** warm-up `b2c79009…`, 200-token coding run `e801484d…`.
  - **node-B:** 800-token run `ac78af0e5d` with `cache_prompt: false` on an idle server.

## Where we are (2026-10-28 evening)

**Spark production: 2.048-2.053 tok/s, gold md5** (1.93 on 10-26, 1.98 this morning).

| change today | effect |
|---|---|
| second-chance eviction | about +1.8 % |
| `/dev/cpu_dma_latency` held at 0 on the Spark (argo-things `configs/kimi-k3/spark-dma-latency.yaml`) | +3.5 % |
| remote expert tier on nuc2 | neutral on speed |

**The remote tier.** nuc2 (ASUS NUC 15 Pro, Core Ultra 5 225H, Arc 130T, 64 GB) computes 6967 experts (46 GB) bit-exactly on its iGPU. It runs as the k8s pod `kimi-k3-k3x-nuc2`, and the engine uses at most 2 remote experts per layer. Output is identical with any box missing, and NVMe reads drop by 13-17 %. It does not pay yet: the engine's round trip is p50 ~2.0 ms against ~1.24 ms from a bare client, and the Spark's window is ~1.3 ms.

**Hard limits, see the ledger.**
- The disk is ~80 % busy at about 4.1 GB per token.
- Zero misses would give ~2.46 tok/s, because the spine is 45.5 GB read per token.
- Batching or speculation does not reduce misses per accepted token.

## Plan, in priority order

### 1. Remote tier: remove the marshaling (RUNNING since 2026-10-28)

Workflow `k3-remote-marshaling` (run `wf_2a8d1716-f97`), steps:
1. Measure: timestamp every remote request at both ends.
2. Build, in parallel:
   - a zero-copy nuc2 server: one host-USM arena shared by CPU and iGPU, fixed request slots, no H2D/D2H copies, fewer submissions, flag-based completion;
   - the Spark-side fix;
   - a bit-exact AVX-VNNI CPU kernel.
3. Integrate: split each request's experts between iGPU and CPU, then an interleaved Spark A/B with gold md5.
4. Adversarial verification.

Done when the engine's round trip sits inside the window and the tier is faster than tier-off in an interleaved A/B.

- Status: **done 2026-10-29** (see the ledger).
- Result:
  - The cost was nuc2's iGPU sleeping (RC6) between requests, not marshaling.
  - Measured candidates: forcewake alone 2.12 tok/s; the CPU half (AVX-VNNI on the shared arena) 2.103 tok/s at a 0.66 ms round trip; the Spark-side fix +0.5 %.
  - Next: an interleaved A/B of forcewake + memwarm against the CPU half, then deploy the winner plus the S2 engine (`gc4efdca`).

### 2. Spark: aligned expert store (next on the Spark)

- **Evidence** (`tools/readbench.cpp`, 2026-10-28):

  | store | GB/s |
  |---|---|
  | written 10-18 | 11.07 |
  | fresh sequential copy | 11.9-12.0 |
  | fresh copy, reads starting on 512 KiB boundaries | **12.9-13.0 (+17 %)** |

- **Plan:**
  1. Store format version 2: a record stride padded to 512 KiB, with the engine still reading only `record_size`, so the bank does not grow. About +3 % file size.
  2. Engine support for the version-2 header.
  3. Repack from the fresh copy (`/srv/kimi-k3/store/kimi-k3-ud-iq1_s.experts.fresh`).
  4. Interleaved A/B against the old store.
  5. If it wins, swap the files and drop the old store.
  6. Then check whether the fresh-copy gain decays with age; if it does, add a periodic rewrite (rewrite cost ~2 min at 5.8 GB/s).
- **Expected:** about +8-10 % tok/s, the disk being the main wall.
- **Status:** not started; waits for the workflow's Spark windows to end.

### 2b. Spark: cheap power-state and I/O-path tests (added 2026-10-29)

Same lesson as the nuc2 RC6 find and the `cpu_dma_latency` win: power management costs that nobody measured.
Each is an interleaved A/B with gold md5; none changes arithmetic.

| test | evidence | expected | status |
|---|---|---|---|
| Lock the GB10 SM clock at its 3003 MHz max (`nvidia-smi -lgc`) | decode runs at a steady 2411 MHz (application clock 2418), no throttle reason active | 0-3 %; the dense kernels stream at 77 % of memory bandwidth, part of the gap may be issue rate | queued with the pool agent |
| `--threads` re-sweep (4, 6, 8, 10) | 8 dates from the CPU-matmul era; the CPU does far less now | 0-2 % | queued with the pool agent |
| Multi-user throughput with the pool on (1, 2, 3 clients) | dense weights are read once per batch; last multi-client number predates the pool | a throughput headline, not single-user speed | queued with the pool agent |
| Polled NVMe completions (`nvme.poll_queues` + `IORING_SETUP_IOPOLL`) | ~4 reads of ~0.7 ms gate each layer, each completion is an interrupt | 50-100 us per layer, 1-2 %; needs a reboot and a small reader change | after the aligned store |
| Reclaim the 6.7 GB prefill staging during decode | lazy staging thrashed on 10-19, before mlock and the valve existed; 6.7 GB = +13 % cache slots | about +1.5 % (replay: +20 % slots = best eviction policy) | after the aligned store |
| NVMe APST off (`nvme_core.default_ps_max_latency_us=0`) | APST on with a 100 ms cap; the drive is never idle long during decode | probably nothing; free on the same reboot | with the polled-I/O reboot |

### 2c. A faster link to the Spark (hardware, user's call)

- **Cheap, ~$100:** a USB 3.2 10GbE adapter on a Spark USB-C port (20 Gbps USB 3.2, not USB4). Latency through USB is worse, so it suits a NUC RAM byte tier (raw records, predicted layers ahead): the study put that at +3-5 % with 10G against 0-1 % at 2.5 GbE.
- **Proper, ~$250:** the ConnectX-7's QSFP28 cage with a 10GBASE-T SFP+ module in a QSA adapter, direct to a Thunderbolt 10GbE adapter on nuc2. Lowers every expert round trip too.

### 2d. Engine hot-path audit findings (2026-10-29, `docs/audit-2026-10-29.md`)

Ranked by expected gain per hour. All bit-identical by construction.

| # | change | expected | status |
|---|---|---|---|
| 1 | skip zero-record ids inside `mul_mat_vec_q` (about 9 dummy ids per layer at 28 us) and set SPLIT_LATE=16 | +5-6 % | done as patch 0009 (GLM-5.3 +4.8 %, in production). Q's K3 variant (op-param sentinel) measured 2.052 -> 2.094 tok/s (+2.0 %, gold, sync excess reads 0.16 -> 0) on 2026-10-29, not merged; `docs/experimental/q-audit-items.md` |
| 2 | bound the speculative reader's bytes in flight (own piece size, stop issuing on preempt) | +3-6 % (guess) | built by Q (`PREFETCH_CHUNK_KIB`, `PREFETCH_PAUSE`), not measured: the Spark went to GLM-5.3 mid-window; parked in `docs/experimental/q-audit-items-on-c4efdca.patch`, needs a rebase onto the stack |
| 3 | fused SiTU GLU op with the gate/up MUL_MAT_ID fusion (27 tiny kernels per layer) | +2-3 % | after Q |
| 4 | remote tier: REMOTE_ROWS 3-4 and a shorter deadline now that the round trip is 0.66 ms | +1-2 % | pool agent, env only |
| 5 | store v2 needs a per-entry file stride (5 offset sites), not only a header change; `max_sectors_kb` is already 512 | part of the aligned store | with step 2 |
| 6 | fill and spec thread wake-ups on the critical path (condvar per layer) | +0.5-1 % | after Q |
| 7 | io_uring SINGLE_ISSUER, DEFER_TASKRUN, COOP_TASKRUN | 0-1 % | built by Q (`URING_DEFER=1`, Spark kernel 6.17 / liburing 2.5 qualify), not measured; parked with item 2 |
| 8 | predictions should not promote hits or earn second chances | +/-1 %, replay first | replayed by Q (`tools/cachepolicy.py`): about 1 % fewer misses on both K3 traces, below A/B resolution; built (`PREFETCH_PROMOTE=0`), not measured; parked with item 2 |
| 9 | byte strides in mmvq, drop the IQ2_XXS slot padding (+3 % cache) | +0.3 % | later |
| 10 | k3cpu tail: re-execute a claimed-but-unfinished chunk; SO_BUSY_POLL | +1 % on the remote leg | pool agent |

### 3. Spark: the CPU computes missed experts as their records land

The GPU waits for all of a layer's misses, then runs one 8-row late matmul. Instead, the GB10's idle Arm cores compute each missed expert's row as soon as its record arrives, during the fill wait when the memory bus is mostly idle. The GPU then waits only for the last row.

- **Bit-exact:** an Arm (i8mm/SDOT) port of the bit-exact CPU kernel from step 1, with the same spec and MUFU tables.
- **Expected:** about +3-5 %.
- **Status:** not started; depends on step 1's CPU kernel.

### 4. Spark: GB10 variant of the Q6_K TMA GEMV

The node-B kernel is 5-10 % faster per kernel but not bit-identical on the GB10. The variant mirrors the GB10's stock warp layout so that it stays bit-identical.

- **Expected:** about +1.5-2 % per token.
- **Status:** not started.

### 5. Speculative decoding: the only path past the 2.46 tok/s ceiling

- **Existing K3 speculators** on Hugging Face: RadixArk/Kimi-K3-DSpark (acceptance 4-5.5 per step on code and math) and lightseekorg/kimi-k3-eagle3.1-mla.
- **Steps:**
  1. Measure their acceptance against our IQ1_S target. DSpark needs K3's aux hidden states, `l_out` of layers 7/23/51/67/83. The 8 sample answers are already generated: scratchpad `spec/k3gen.json`.
  2. Write batch-invariant verify kernels, so a K-token verification computes each token exactly as single-token decode does. Without them, speculation is not lossless.
  3. Cost model with the remote tier absorbing the extra misses that rejected drafts cause.
- **Expected:** about 3-3.5 tok/s if acceptance holds and steps 1-2 land.
- **Status:** scoped; depends on steps 1 and 2.

### Not doing (measured or reasoned out)

| idea | why not |
|---|---|
| Output head on the Spark CPU | < 1 %; the bus is busy then |
| Thunderbolt 40G cable between the NUCs | the Spark is not on the mesh; Linux has no RDMA over Thunderbolt |
| Pipelining whole layers onto NUCs | ~1.6-1.9 tok/s; NUC memory bandwidth is too low for the dense part; not bit-identical |
| Corals | 8 MB SRAM, USB 3; the problem is bytes, not ops |
| Tensor parallelism over 2.5 GbE | ~4 gathers per layer cost more than the NUCs' share saves |

### Hardware options, decide after step 1

- **ConnectX-7 to a NUC with RDMA.** The Spark's two QSFP28 cages are idle. A ConnectX-4/5 Lx in a Thunderbolt enclosure on nuc2 would give RoCE with a few-µs round trip. Worth it only if, after step 1, the network is the largest remaining slice (today ~0.2 ms of ~2.0 ms).
- **More pool boxes.** nuc1 and nuc3 have a single memory channel (~45 GB/s); nuc (Minisforum i7-12650H, DDR4 dual channel ~51 GB/s, UHD iGPU) would mainly be a CPU-kernel box. The iGPU memory cap on 32 GB boxes is still unknown.

### Coming hardware: a fleet of A10s (24 GB each)

Enough cards to hold the whole 594 GB model in VRAM (25+ cards). That makes K3 a multi-GPU, multi-node problem instead of a
disk-streaming one: no SSD wall, and the 45.5 GB spine split across GPUs. The new limits are each card's ~600 GB/s, PCIe 4.0
(no NVLink on the A10) and the network between hosts.

Planning, to do before the cards arrive:
- **Placement:** layers or experts per GPU, and pipeline vs expert-parallel vs tensor-parallel for the spine.
- **Host specs to learn:** CPU memory channels, PCIe topology, NICs (RDMA?).
- **Bit-exactness on sm_86:** whether the GB10/node-B bit-exact discipline carries over to Ampere kernels.

The fork `xerootg/llama.cpp` is a research fork and will not be upstreamed. Its default branch is `kimi-k3`.

## GLM-5.3

As of **2026-10-31 afternoon, after the prefill-bank rollout**. Sources: [experiment ledger](experiments.md#glm-53-the-candidate-windows-third-pass-2026-10-31-night),
[GLM status](GLM-STATUS.md), [NUC decode verdict](remote-tier-2026-10-31.md),
[NUC prefill study](nuc-prefill-offload-2026-10-31.md),
[host-bank GEMV plan](experimental/host-bank-gemv-plan.md) and [THP plan](experimental/thp-bank-plan.md).

**Spark production (2026-10-31): image `g72518b8`, cache 84000 MiB with LFU and prefill bank**
(`LLAMA_EXPERT_STORE_PREFILL_BANK=1`; argo-things `5df13e2`). Public checks gave **5.254 cold / 5.755 warm tok/s**,
gold md5 `9449ae5738`; 2048-token prefill **108.7 / 109.2 tok/s**, versus ~72 previously.
The server tokenised the windows' generator text with `cache_prompt: false`; the next 32 tokens decoded at
2.65 / 3.52 tok/s in cold context, md5 `aa6d55b8e3` both passes. This exact fixture has no prior reference;
x3 on the same binary matched the long-prompt golds. Valve minimum 6.90 GB against 4.29 GB reserve, 0 releases.
Sources: [public decode](evidence/glm-windows-2026-10-30/prodcheck4.txt), [public prefill](evidence/glm-windows-2026-10-30/prefillcheck1.txt), [ledger](experiments.md).
Patches 0009 (split dummy-row skip), 0012 (hook lean) and 0018 v2 (LFU) remain on;
predictor input 3 and prefetch top-8 stay. Combined 0009/0012 measured +13.1 %, LFU +5.49 %,
and the capacity window +2.7 %; these are separate A/Bs, not additive gains.

**Measured candidates and dispositions:**

| candidate | measured result / decision |
|---|---|
| cap: 80000 → 84000 MiB with LFU | CAP80 5.637/5.697, CAP84 5.793/5.858, CAP80b 5.630/5.713 tok/s; observed timed passes gold, +2.7 %. Hit rate 92.9 → 93.6 %; lowest MemAvailable 8.74 GB (CAP84), 8.68 GB (CAP84b), against 4.29 GB reserve. CAP84b timings absent from named evidence. Adopted. |
| x / x3: 0010 prefill bank v3 (production patch 0020) | Clean-tree x3 with LFU, 84000 MiB: 2k prefill 72.15 → 106.21, 8k 70.55 → 104.40 tok/s (+47 % / +48 %), decode and gold bytes unchanged; memory headroom improves as shared landing replaces staging. Adopted 2026-10-31 in g72518b8; public 2k prefill 108.7 / 109.2 tok/s. |
| o2: 0021 prefill order independence | At 16k / ubatch 2048, stock and patched each gave the same md5 `546cda4032` across three cold passes, prefill 68.4–68.7 tok/s. No layout variation reproduced on either clean tree; model-free stock FAIL / patched PASS remains the demonstrated distinction. Candidate for a prefill-testability guarantee, not urgent adoption; runner log lost, per-pass results retained. |
| i2 / i4: NUC decode hedge | i2 −2.8 %, gold: reader-backend override regressed io_uring to pread. Fixed in 0013c; i4 still ~−1 %, gold, at ~1.8 ms RTT. Pending-row wait and posting/collector overhead outweigh wins against the local tail; parked, off for throughput. |
| NUC prefill offload | Not viable with today's kernels. Decode GEMVs do not reuse weights across tokens; exact batched arithmetic and a Spark prefill-MMQ oracle must precede any integration. Conditional study scenarios are not measured gains. |
| af: 0023 affinity | +0.2 %, neutral; FIFO slightly worse; gold throughout. Kept off. |
| pc: 0029 prefetch top-k 6/7 vs 8 | Neutral within noise despite fewer physical bytes; gold. Keep top-8. |
| dp: 0025 demand readers; sh: 0022 shared-expert reorder | Both neutral; kept off. Shared expert already overlaps lookup wait with input 3. |
| 0011 v2 DSA skip; 0019 v2 fast exit; 0005b bounded speculative-read wait | Neutral: 0011 v2 is lossless and stays off (v3 staged); 0019 neutral to small and stays off; 0005b kept without a knob. |
| 0015/0016 long-context attention; 0017 predictor inputs 4/5 | Attention variants neutral, off; inputs 4/5 slower, keep input 3. |
| 0012c wider prediction | −1.5 %, gold, useful predictions ~67 → 41 %; dead for adoption. Wait-split instrumentation retained off by default. |
| hb: 0024 hostalloc bank | Neutral at 72000 MiB (~5.1 tok/s), gold; disables memory valve. Dead for adoption despite standalone bank-read bandwidth; write-combined leg skipped as unsafe. |
| MTP | As-is −11 % and changed bytes despite high acceptance; dead for current adoption. Exact patch did not apply in j; y failed to link, so no new timed exact result. |
| gv / gm / bg: GEMV schedules | 2026-10-31: gm activation proven, neutral to −0.5 %; not adopted. bg −60 % (about 5.36 → 2.14 tok/s), gold; 0028 rejected. Standalone gains did not survive in the engine; scheduling levers closed. |
| dma: device landing/rings | 2026-10-31: single copy engine 58.5 GB/s, 0.207 ms/record; ring 0.233–0.249 ms vs direct registered-bank 0.076 ms at 160 GB/s, all md5 MATCH. Synthetic bench; DMA ring closed, 3x slower. |
| z: late-GEMV ready flags | 2026-10-31: c4 completed, −7 %, gold. GPU spinning costs more than it hides; rejected, idea closed. |
| thp: 0026 bank-only huge pages | 2026-10-31: fixed checker, OFF 5.36850 → ON 5.44175 tok/s (+1.36 %), gold; 100 % huge backing, no record mismatch. Fill-side gain; GPU bank reads remain ~160 GB/s. Next: pending `LLAMA_EXPERT_STORE_THP_BANK=1` production flip, expected +1.3 %. |

**Ranked next-floor levers (2026-10-31 evening):** retain the order and conditional
estimates in [next-floor §5](next-floor-2026-10-31.md#5-owner-ranking-and-deciding-measurement).

| rank / lever | status / next gate |
|---|---|
| 1. node-B GLM-Q2 fully in RAM | Prepare a reversible test; measure GLM with zero expert reads before claiming speed. |
| 2. Smaller routed-expert quant on Spark | IQ2_XXS quality first (~6.54 tok/s model); IQ1_S (~7.44) is more aggressive. |
| 3. Smaller dense spine | Inspect a Q4_K_M header and run paired quality/loss tests (~6.5 tok/s conditional model). |
| 4. Second independent NVMe | Require loaded-latency/engine A/B; ~28 ms exposed wait is a planning target. |
| 5. node-B Q5 | Defer until Q2-in-RAM is measured; actual warm hit rate and miss waits decide. |
| batching / --parallel | **exact at N=2/4/8, +29 % / +46 % / +57 %**. Clean-tree fdq: N=1 5.47–5.58 tok/s, exact flags free; N=2 7.14–7.15, N=4 8.06–8.16, N=8 8.71–8.72 aggregate tok/s. Every tested client matches its reference; production candidate `--parallel 4` (or 2 for per-user latency), pending the owner's go. |

**Exact at N=2/4/8, +29 % / +46 % / +57 % aggregate; flags free at N=1.**
Window fdq (01:43) uses a fresh clean production x3 build with the hot-path patches
and no digest observer on the updated Spark (driver 580.178.04, kernel 7.0).
N=1 without flags gives 5.47 / 5.55 / 5.58 aggregate tok/s; all exact flags give
5.42 / 5.55 / 5.58. N=2 gives **7.14 / 7.14 / 7.15**, N=4 **8.16 / 8.09 / 8.06**,
and N=8 **8.72 / 8.72 / 8.71**. Every tested client matches its single-sequence
reference, including mixed short/long prompts and staggered arrivals (102 PASS
completions). The six warm N=2 FAIL lines compare against the wrong cold gold:
both clients return the standalone warm reference `f675805e`; warm N=2 is exact
too, at 6.653 / 7.145 / 7.168 aggregate tok/s. Per-stream rates are ~3.6 / ~2.0 /
~1.1 tok/s at N=2/4/8. Per-column expert launches flatten gains beyond N=4 (m2);
prefill isolation serialises prompts, and context per slot is 65536/N.
**Exact batching on the production stack: every client bit-identical at N=2/4/8, +29 % / +46 % / +57 % aggregate over single-stream, flags free at N=1. Production candidate: --parallel 4 (or 2 for per-user latency), pending the owner's go.**
See the [ledger](experiments.md), [legs](evidence/glm-windows-2026-10-30/fdq/legs-fdq.txt)
and [runner log](evidence/glm-windows-2026-10-30/fdq/runner59-fdq.txt).

**Decode conclusion (2026-10-31):** bg scheduling (−60 %), dma (single copy engine ~58 GB/s,
ring 3x slower), gm (neutral) and hb allocation (neutral) close the tested host-bank levers.
The corrected nsys buckets remain dense spine ~68 ms/token, host-bank GEMV ~56 ms at ~132 GB/s,
and read waits ~40 ms; these overlap and are not an exact partition of unprofiled wall time.
The old 124 ms / 59 GB/s bank attribution mixed dense and routed MMVQ and is superseded.
The [host-bank plan outcome](experimental/host-bank-gemv-plan.md#outcome-2026-10-31) concludes
Spark GLM-5.3 Q2 decode is near its architectural floor at **~5.8 tok/s warm** for this workload,
with no demonstrated large scheduling win left. A material change needs fewer bytes per expert
(a smaller quant), read parallelism (a second NVMe if misses expose more fill time), or the node-B;
quality and gains require separate measurements. **Next is the huge-page bank env flip, +1.3 % expected**.

Record latency has a **1.1 ms isolated floor**, rising to **1.5–3.5 ms in the engine** under
**~129 records/token** of mostly speculative traffic; about half the early-issued records are incomplete
at the real hook. Top-k reduction measured neutral, so fewer bytes alone has not solved queueing.
The [remote audit](remote-tier-2026-10-31.md) corrects early i4 counter summaries: exposed remote wait
is occupancy while local reads may also be pending, not incremental delay to subtract from wall time.
Joint local/remote critical-path timing is missing; no precise positive selective-hedge expectation is established.
NUC decode stays parked unless RTT/selection economics change; NUC prefill needs new exact batched kernels.

The ctx sweep found no context cliff: decode ~4.2 tok/s from 2k through 32k; the earlier cached-prompt
stall was not reproduced and remains unexplained. Earlier trees showed layout-dependent prefill;
o2's stable clean-tree results do not establish that every dispatch/layout is invariant.
Prefill v3 passed clean-tree x3 and is deployed. THP passed the fixed checker; its production env flip
is pending, with pressure/regrow and the capacity tradeoff still relevant.

**Stack fix (2026-10-31):** node-B-only 0004b (CPU-slot-map guard) entered `patches/` in node-B prep
`aa52f22`, and was included in production image `ge4e4290` and subsequent images and the window trees' stack checks.
It shifted the prefill-bank patch context; `72518b8` moved it to `tools/nodeb/`.
Spark uses GPU slot maps, so the patch changes nothing there and the measurements stand.

The **node-B still serves K3**. The [decision memo](nodeb-decision-2026-10-30.md) options stand:
uninterrupted K3, a reversible K3 byte-stride window, or a GLM UD-Q5_K_XL benchmark.
Byte strides offer **+3.2 % nominal host capacity only**, not measured speed; guard, restore,
pressure and identity gates remain. GLM transfer/capacity/outage budgets and the loss of K3's two 256k
slots still require an owner decision; the memo's GLM speed estimates remain unmeasured.

**Queued windows and the decisions they must settle** (not measured gains):

| window | work | decision / gate |
|---|---|---|
| thp | 0026 bank-only huge pages | Measured +1.3 %, gold; next step is the pending production env flip `LLAMA_EXPERT_STORE_THP_BANK=1`. |
| i5 (later, conditional) | Age-limited NUC hedge | Only if RTT/selection economics change; unstarted/young-read selection is unproved. Require a repeatable positive gold A/B with local fallback intact. |

Source review and standalone benches do not certify engine gains. Use matched frozen snapshots,
standard greedy md5 gates and measured A/Bs before adoption.

## Backlog: for when tokens are free (Haley, 2026-11-05)

Haley asked to park these until token cost does not matter. Reproducibility is a hard requirement for anything served:
the same request must give the same bytes across runs and restarts.

- **Closed 2026-11-10: exact MTP speculation (patch 0070) is byte-exact and slower on both boxes.** Spark window
  mtp2 and node-B window mtp-g1 (docs/experiments.md): every token and logits row equals plain decoding's, alone and
  batched, at temperature 0 and at production sampling; the node-B loses 25-32 % at one and two clients and 9 % at
  three to five, the Spark does not pay either. A decode column costs about 61 % of a solo step on the node-B, so
  verifying drafts costs more than the tokens it saves. 0070 stays in the stack, off by default. Revisit only with a
  verify path that makes extra columns of one sequence much cheaper, or a drafter without its own context. The
  original item, kept for the record:
- **Make MTP reproducible on the Spark (Flash).** MTP measured +15-22 % decode (window fl), but three identical requests
  in one server gave three different outputs (`8e00c9eb75`, `f06371d4c6`, `f2c99a7d44`), and the six exact-columns
  knobs did not fix it (and made it slower than no MTP). Find the nondeterministic step in the verify pass (tensor
  digests per layer between two identical runs, as for 0042/0043), fix it, re-measure. Only then adopt MTP.
- **node-B long-prompt reproducibility across restarts (Flash Q4).** On GLM-5.3 a 100k prompt's output varied across
  server restarts while short requests stayed identical (2026-11-05 ledger). Flash Q4 matched at 24k and 200k between
  two legs with different ubatch sizes, but a restart test (same config, two processes, 100k+) is still owed.
- **Cheap verify kernel for MTP windows (Strata's interleaved small-batch matvec)**: only after MTP is reproducible.
  (2026-11-10: it is reproducible now with 0070; this kernel is the lever that would have to cut the column cost
  before speculation can pay.)

## Stashed 2026-11-05 (pending Haley's answers, resume here)

- **node-B efficiency** (6 h sample, 723 requests): 96 % of 47.6M prompt tokens came from the prompt cache; the GPU was
  busy 43 % (28 min reading, 127 min writing at a median 45.4 tok/s). 20 full re-reads of 57-86k-token prompts cost
  12 min, almost half the reading time: clients rewriting history (OpenClaw compaction, the RE workbench condenser
  still tuned for K3 at 48k tokens / 80 events). Proposed: (1) raise the RE workbench condenser to ~200k (config, no
  downtime); (2) HBM tier 40960 -> ~48000 (+~5 % decode, needs one 1M-context validation with the valve floor at 10).
- **RE workbench model**: its seeded LLM still points at the retired kimi-k3-nodeb Service. Haley to choose: (a) Flash
  as a selectable model in the existing workbench, or (b) a separate node-B-only workbench.
- **Spark kernel work: GO (Haley, 2026-11-07).** Target revised by the roofline entry (245 GB/s practical, ~9.7 GB per token): ~19-21 tok/s byte-identical from 16.5; steps: (A) a cold-cache MMVQ bench at production shapes, (B) MMVQ ~200 -> ~235 GB/s without changing per-row arithmetic, (C) fuse the small-kernel tail (~430 quantize launches, norms, broadcasts per token). Was: go / backlog not decided. State: split-late=1 live (16.5 tok/s); early gate/up
  fusion (0048, LLAMA_EXPERT_STORE_FUSE_VIEWS) works byte-identically but is 1.8 % slower, not adopted; ncu needs root
  plus a memory watchdog (the first root run OOM-killed the test server, dma-latency pod restarted once). **Night of 2026-11-07:** patch 0050 (five `GGML_CUDA_*` fusion switches, byte-identical, logits hashes equal) gives 16.26 -> 16.91 tok/s short and ~+3.5 % after 16k; production needs `GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1` on the image with 0050. Small kernels cost ~1 us each (measured), so the tail left is ~2.5 ms; next levers: MMVQ itself and the expert-cache refill after long prefills (the 16k decode gap).

## NUC distribution (Haley, 2026-11-07)

Haley: "Once we have networking, we can distribute to the nucs." NUC work waits for the faster link (10GbE or ConnectX/RoCE, see the network options above). The roofline entry puts the single-stream Flash-on-Spark ceiling at ~+9 % even at zero latency (NUC DDR5 is ~1/4 of the Spark's 245 GB/s); measure instead where the NUCs can add more once the link exists: aggregate throughput with several streams, and models whose experts do not fit the Spark. Prerequisites that do not need the link: a NUC expert kernel near 40-50 GB/s (today ~20 of 59 GB/s on nuc2).

Haley (same day): "I also suspect we are still fundamentally approaching how to use the nucs efficiently wrong" and "the number of network round trips should probably not be as high as it is". Agreed: the remote tier did one round trip per MoE layer per token (43 a token for Flash), each on the critical path. Designs that cut round trips, to evaluate when the link lands:
1. **Batch across streams:** with N concurrent requests (Juno, the RE workbench and Claude Code run several), one round trip per layer serves all N, and while stream A waits for the NUCs the Spark computes stream B's layer, so latency is hidden rather than paid. The NUCs then add aggregate throughput.
2. **Batch across tokens:** speculative or lookahead decoding verifies k tokens per pass, so one round trip carries k tokens' experts. Needs batch-identical kernels (the exact-columns work, fd4-fd8) to stay reproducible.
3. **Ownership by layer span:** a NUC owns whole consecutive layers, so one hand-off covers a span instead of one per layer; single-stream it is limited by NUC bandwidth (1.6-1.9 tok/s measured for full-layer pipelining), so it only pays together with 1.

State after window nd (2026-11-07 night, on the existing 2.5 GbE; details in docs/experiments.md "NUC distribution, batched across streams"):
- Done: design 1 (batch across streams) as patch 0049 (`LLAMA_EXPERT_STORE_REMOTE_COLS=1`, default off): one request per box per MoE layer per decode step for all N streams, so critical-path round trips per generated token fall from 43 to 43/N (10.75 at N=4, 5.4 at N=8). Both NUCs serve (nuc2 experts 0-103, nuc3 104-149 of each regular layer; `f53s` CPU server, CUDA-exact, 0.42 ms per expert-token pair, 0 page faults in steady state), each computing ~4-5 % of all routed rows (~10 % together). Byte-identical tier on/off at N=2/4/8 with prompt isolation; +1.3-2.5 % at N=4, +4.0-4.2 % at N=8, neutral at N=2, N=1 stays local.
- Production: keep off. Production serves one 1M slot (`--parallel 1`), where the tier does nothing; multi-slot serving first needs elastic KV per slot (`--parallel 4` disables it today, and 1M context then costs the cache 12.8 GB through the valve) and `LLAMA_PREFILL_ISOLATE=1` (without it, multi-stream bytes are not reproducible run to run, tier or not). The two knobs the tier needs (`GGML_CUDA_MMVQ_EXACT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1`) also change the standard short request's md5 (`d8b2a26bf6`); the 16k gold holds.
- Box kernel v2 (window nd9) cut the NUC's time per pair 15-28 % (0.30 ms for one pair) and the boxes took more rows, but throughput did not move: at N>=4 the routed experts are only ~25-30 % of the Spark's step, so offloading ~10 % of the pairs is worth ~2-4 %. Next levers, in order: (a) the Spark's own spine at N>=4 (the larger share, kernel-fusion work); (b) the faster link: ~0.3-0.4 ms of each single-pair round trip is transport, so more pairs fit the window; (c) design 2 (k tokens per pass) once speculative decoding is reproducible, which multiplies N for a single stream; (d) more boxes, if the experts' share grows (bigger models, larger N).
- State after window nuc5 (2026-11-10, five batch-invariant slots, the production configuration; docs/experiments.md "NUC expert tier on five batch-invariant slots"): the tier is byte-exact there with patch 0067 (every client gold at one to five clients, tier on and off) and stays **off**: the boxes add +2.0-3.3 % at four clients and +3.3-3.5 % at five, nothing at one and two, for about 50-60 W of NUC package power and a network hop in every decode step. Most of what earlier tier legs gained was the column split the tier needs, which works without the boxes: `LLAMA_EXPERT_STORE_SPLIT_COLS=1` from three columns (`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`) is +2.9 % at three clients, +9 % at four and five, same bytes, for about +10 W on the Spark's GPU. **Shipped 2026-11-10** (window sc67 on the CI image, argo-things #176, image `547208dca250-g08d176f`; live gold `ee079496a4`). The tier comes back for a faster link or a model whose experts do not fit the Spark; the Thunderbolt link does not help it (NUC-to-NUC only).

## Multi-slot serving and long context (2026-11-08)

Window ek (details in `docs/experiments.md`, patch 0052/0053 in `patches/README.md`):
- **Done:** elastic KV per slot (0052). `--parallel 4 --ctx-size 4194304` gives four 1M slots that map only what
  their conversations use (~440 MiB idle); opt-in refuse-on-full (HTTP 503 for one request, the rest continue) or a
  fixed share per slot.
- **Found:** batched decode across slots is +30 % (N=2) / +49 % (N=4) aggregate but changes each client's bytes
  with the batch, so it is off under the reproducibility rule. The exact-batching knobs fix N=2 only and cost the
  gain. The 0050 switch `GGML_CUDA_FUSE_GDN_STATE` crashes multi-slot servers (guarded in 0052; root cause open).
- **Decided 2026-11-09 (Haley): fixed share per slot.** Live since argo-things #172/#173: the Spark serves five slots of 200k (one kept for Juno, four for the other clients; anything beyond waits its turn), batch-invariant; the node-B serves five slots of 1M (#169, #171). Was the candidate: four resident slots served one request at a time
  (`LLAMA_SLOT_SERIAL=1`), same bytes as today, single-stream speed ~4 % lower, and alternating clients (Juno, the
  workbench, Claude Code) stop evicting each other's KV. Canary script ready (`canary0052.sh`); needs the policy
  choice (shared pool with refuse, or fixed shares) and one reviewed argo-things PR.
- **Past 1M (0053, opt-in):** a 1,086,899-token prompt retrieved facts from its first line and its middle; prefill
  2 h 40 min on the Spark, decode 7-9 tok/s at that depth. Next check: a long real transcript. Before 2.09M:
  64-bit strides in `binbcast.cu`.
- **Done 2026-11-09 (windows bi1-bi5): batch-invariant batched decode (0054) and per-client priority (0055).**
  `GGML_CUDA_BATCH_INVARIANT=1`: every client of a `--parallel 4` server gets its solo bytes at N=1..4, also next to
  a 16k conversation, in two rounds and two processes; N=4 aggregate 23.8 tok/s vs 14.8 one-at-a-time (stock
  non-reproducible batching 24.1), single stream -0.5 %. Root causes: MMVQ's width-1 K partition and MoE kernel,
  the F32 router/indexer matmuls switching to TF32 MMF at 4 columns (the N=3/4 failure of the exact-batching knobs),
  dense vs sparse attention chosen by the batch's longest stream plus stream-K seams, batch-dependent top-k ties,
  row-count-dependent reduction geometry. 0055: API keys map to client classes (`LLAMA_CLIENT_CLASSES`), a reserved
  slot and priority prefill give the top class (Juno) its first token in 0.4-0.6 s while others generate or wait
  (95 s without), 2-3 s while another 16k prompt is read (27.5 s without), bytes unchanged.
- **Done 2026-11-09 (node-B window nodeb-bi): five slots on the node-B.** 0054 holds on sm_90 without a bisect: every
  client its solo bytes at N=1..5 with 16k/64k prompts, two processes. N=5 aggregate 64-66 tok/s vs 44 one at a time
  (stock batching 66-67, not reproducible). Costs: ~4 % single-stream short, ~16 % at 16k depth (BI attention has no
  stream-K), a dip to 49-50 at exactly N=4 (graph-related, open). Priority with the hold rule: Juno's first token
  0.15-0.3 s under load and near-solo decode (40-45 tok/s) while others' prompts are read or arrive. KV in host memory
  memory (0051, needs `LLAMA_KV_HOST_THP=1` on the 64 KiB kernel): every slot 1M, no HBM, no refusals, decode at
  depth +11-20 %, prefill at depth 35-55 % slower. Production PR argo-things #169 (Copilot: approval recommended after a Kubernetes canary; image g64500e2,
  `--parallel 5`, Grace KV, Juno's key in Secret `glm53-client-classes`).
- **Done 2026-11-09 (Spark windows bi2-1/bi2-2, node-B windows nodeb-bi3/bi4): the costs of #169 removed.** 0056:
  decode attention split into fixed 128-cell chunks of each stream's own list (attention at 16k 2.29 -> 0.54 ms per
  token, stock 0.43), exact radix-select top-k (1.72 -> 0.24 ms, stock 0.47), and the bit-equal one-column kernels
  kept in BI mode (fusions, small-K). 0057: prompt attention reads a device copy of the Grace KV (100k prompt 647 ->
  1422 tok/s, HBM 1360; 500k 476 -> 838). 0058: one decode pass for non-contiguous busy slots; the "N=4 dip" was slots
  {0,1,2,4} split into two passes per step with CUDA graphs stopped, stock alike (50 -> 69 tok/s). Acceptance on the
  CI image `ga5fa848`: every client byte-identical alone and batched (N=1..5, 16k/64k mixes, two processes), Service
  gold unchanged, new gold for three short test prompts; one client within ~2-3 % of stock single-slot. Production PR
  in argo-things (image `ga5fa848` + `GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 GGML_CUDA_KV_STAGE=1
  LLAMA_KV_STREAM_HOLES=1`).
- **Spark four slots (2026-11-09, window spark4, argo-things #172):** Kubernetes canary of the production manifest:
  image `ga5fa848`, `--parallel 4` of 256k (fixed share), elastic KV per slot with refuse, 0054 + 0056 (chunk 128,
  fuse) + 0058 + isolate, client classes from the node-B's Secret with reserve and the hold rule. Every client
  byte-identical alone and batched (new Spark gold p0 `ce2fc95752`), one client 16.5-16.8 tok/s, Juno + three others
  23.0, Juno's first token 0.4-0.5 s, her decode 15 tok/s while another prompt is read (5.4 without the hold rule),
  lowest MemAvailable 11.5 GB at 255k + 3 x 65k.
- **Next:** the ~2 % short single-stream gap (attention at short depth +0.17 ms; ops outside the profiler's top 24); a
  multi-block top-k for rows past ~256k pools (250 us per row at 1M on the Spark); 0052's reserve/shrink churn on
  prompts with more than 64k tokens left (~16 % of a 255k prompt's prefill on the Spark); parking idle slots' KV on
  NVMe when the pool is full (instead of refusing); root-cause the GDN fusion crash.
- **Found 2026-11-10 (node-B window nc4), fixed in patch 0071 (window nc5), rollout pending (argo-things #177 and
  #178):** the base code lists
  the pools of every slot's conversation in each ubatch, so a prompt read and every decode step slow down with what
  the other slots hold. On the production image a 16k prompt reads at 1630 tok/s fresh, 1341 next to a 16k and a 64k
  conversation, 966 after a 200k one as well, and a short answer decodes at 44-46 tok/s instead of 53.7. With
  `LLAMA_KPOOL_OWN_SEQS=1` the read stays at 1632-1670 and the decode at 50-53, every md5 unchanged.
- **Prompts in pieces instead of the hold rule (patches 0060-0066, 0069), node-B accepted in window nc5, rollout
  pending:** detector gate and two acceptance processes pass on image `gadd9f81`; at share 0.05 Juno keeps 88-94 % of
  her speed alone in five scenarios (the hold rule: 92-100 % in four and 36 % when other clients are already
  decoding), and other clients' prompts no longer wait for her whole answer. A long prompt of another client gains
  nothing from it. The Spark decision and "guaranteed floor + burst" are measured in window nc-s2.
- **State 2026-11-10 evening: both boxes accepted, neither rolled out.** node-B: image `gb5ee55a` (patches through
  0074) passed acceptance in window nc7; argo-things #177. Spark: image `gfbb8831` (through 0076) passed the gate
  and acceptance in window nc-s5 and the full-scale burst leg in window nc-s6 (a 500k conversation next to four
  190k clients, 39 of 39 answers unchanged, growth to 1M refused with a 503 and the conversation kept);
  argo-things #178, which also restores the `scripts/claude-k3` budget. Both PRs change what clients see (a long
  prompt's first token comes later next to generating clients of its class; a new request waits for the ubatch in
  flight, up to 17.5 s next to a 500k prompt; a burst's memory comes out of the expert cache), so they wait for
  the owner's yes instead of the standing merge approval.
- **Open after that:** (1) node-B acceptance on `gfbb8831` to pick up 0076 (production there allocates and zeroes
  20 MiB per decode step today); (2) 1M does not fit next to four clients near their floors on the Spark (about
  0.9M by the admission's arithmetic): the compute buffers grow by 16.7 KiB per cell past the floor, nearly as much
  as the KV itself (19.2 KiB), so shrinking them is the lever; about 4.4 GB more was in use in leg FB9 than KV and
  compute buffers explain (context checkpoints of 145.6 MiB each among them); (3) no burst deeper than 500k has
  been read, and the class scenarios were not rerun next to a burst; (4) the wait for the ubatch in flight grows
  with depth: cutting a deep ubatch into pieces for a waiting first token as well would bound it.
- **2026-11-13: config A is production on the node-B (argo-things #179, image `gfbb8831`); #177 is blocked by a
  bug found in window nc10.** With prompts in pieces (config B) the first image request fails and the server then
  refuses every request until it restarts: the image path (mtmd) calls `llama_decode` directly, gets the "first
  piece done, call `llama_decode_resume`" return of patch 0061 and treats it as an error, and the pending prompt is
  never cleared. Production (hold rule) answers the poster pipeline's image requests with the same bytes every
  time; reference md5s are in the ledger. Next for #177: fix both halves (image chunks never in pieces; an
  abandoned pending prompt is cleared), build an image, rerun window nc10 in full. #178 (Spark floor and burst) is
  parked as a draft at Haley's word. **Done the same day:** patch 0077 (kimi-k3-spark 8eced6b, image
  `547208dca250-g8eced6b`) and window nc11 (09:07-10:08 UTC): every leg passes, image answers under the pieces are
  byte-identical to production's. #177 was rebuilt on main with that image and config B and goes in once Copilot is
  green (Haley's condition "merge if bytes equal" holds).
- **2026-11-13: the Spark's pure-gains step (config A': production flags plus `LLAMA_KPOOL_OWN_SEQS=1` on
  `gfbb8831`) measured in window nc-s7 and drafted as argo-things #185, not rolled out.** Bytes equal; two and three
  clients 0.8-1.2 % faster; one client 0.5-0.9 % slower on the `gfbb8831` build with the switch and without it (not
  0076, which allocates once; not bisected). **Rolled out 2026-11-14 at Haley's word:** #185 merged (06548a0),
  glm53-spark 1/1 on `gfbb8831` with the switch since 11:03 UTC, gold `ee079496a4` twice. **Bisected the same day
  (Spark window nc-s8, 11:25-13:43 UTC, ledger entry "2026-11-14, Spark window nc-s8"): not a patch.** Native builds of
  every stack point from one tree put 0067 and 0069 at 15.33 / 15.52 tok/s and 0070 through 0076 at 15.43-15.46 /
  15.61-15.67 (+0.6-0.9 %, the opposite sign of the CI pair, which reproduced its -0.5 % in the same window); 0069 plus
  only 0070's two CUDA hunks (only `libggml-cuda.so` differs) sits at the fast level. The 0.5-0.9 % is the one-client
  decode step's sensitivity to the code layout of the CUDA backend's host side, re-rolled by every rebuild; prompt read
  and bytes equal everywhere, two clients +0.3-0.4 % on 0076. Nothing to fix in the series; a one-client difference of
  up to 1 % between builds is layout noise unless a same-tree minimal-recompile variant reproduces it.

## Cluster layout for this work

| node | role |
|---|---|
| nuc2, nuc3 | reserved for Kimi: soft taint `kimi-k3/reserved=true:PreferNoSchedule`, label `kimi-k3/expert-node=true` |
| nuc | monitoring stack (moved off nuc3) |
| nuc1 | Jellyfin (QSV) |

## Decision log

- 2026-10-28: route 1 (remote expert tier) over route 2 (layer pipelining).
- 2026-10-28: Qwen3-Coder retired from nuc2 for good.
- 2026-10-28: nuc2/nuc3 reserved for Kimi.
- 2026-10-28: Spark priority order: aligned store, then CPU misses-as-they-land, then the GB10 Q6_K kernel.
- 2026-10-28: the remote tier stays on although it is speed-neutral (fewer NVMe reads, the pooling demonstration).
- 2026-10-29: hot-path audit done (docs/audit-2026-10-29.md); items 1, 2, 7, 8 go to agent Q, 4 and 10 to the pool agent.
- 2026-10-29: plan review added the power-state/I/O tests (2b), the link options (2c) and a read-only code audit of the engine's hot path for performance left on the table.
- 2026-10-28: the fork's default branch is `kimi-k3` (research fork, not for upstream); patch set e844a2a published as tag `kimi-k3-e844a2a`.
- 2026-10-29: the local pool switches from K3 to GLM-5.3 UD-Q2_K_XL (user: "the smallest version of the largest model", above the 2-bit cliff; Flash rejected as a smaller, shallower model). K3 files stay on disk; the node-B keeps serving K3.
- 2026-10-29: shards live on the NAS (slow but reliable); every pool member gets a full store copy so expert ownership is a table, not a copy.
- 2026-10-29: bounded, testable work goes to GitHub Copilot (coding agent for repo-only tasks, `copilot-agent` CLI for tasks that need the laptop iGPU); Claude reviews and reruns every gate before committing.
- 2026-10-30: adopt 0009 + 0012 together on Spark: image ge0ba4b3, argo-things 07f7100, 4.80 → 5.43 tok/s (+13.1 %), all eight timed passes md5 gold; predictor input 3 stays after inputs 4/5 lost.
- 2026-10-30: keep neutral 0005b; leave neutral 0015/0016 off. LFU v1 crashes, prefill bank v1 costs −8 % decode and changes short-request bytes, and upstream MTP costs −11 % and changes bytes; none is adopted.
- 2026-10-30: LFU 0018 v2 adopted after window l: +5.49 %, eight timed passes gold; production image ge4e4290, argo-things 8a2d14b, live check 5.114 cold / 5.584 warm tok/s, md5 gold. Neutral 0011 v2 and 0019 stay off; 0012c (−1.5 %) is not adopted.
- 2026-10-30: remote tier not adopted at decode: window i −7 % with about 30 % refusals/fallback. The audit corrects the posting account and bounds even ideal I/O hiding at about 6.7 tok/s. Park RAM-only / prepare-protocol redesign behind an unproved prefill/batch > 1 case; decode work moves to rl/cap/hb/gv, with no cheap predictor ensemble win.
- 2026-10-30: set 84000 MiB as the cache-capacity budget ceiling to test against 80000 in window cap; 88000 leaves too little projected reserve margin. Replay's 5.6 % fewer bytes/token is not a measured speedup or load-survival guarantee.
- 2026-10-30: 0021 adoption pending o2 at 16k/ubatch 2048. Window o is order-independent by construction, decode gold and neutral at 2k; confirm the failing shape before re-baselining long-prompt golds or gating prefill changes.
- 2026-10-30: queue o2/cap/rl/dp/hb/gv/sh/af/z/x/y/m; ctx is running. z is rebased, x uses prefill v3 with identity gates, and y follows x. node-B remains K3 pending the owner's choice among uninterrupted service, byte-stride (+3.2 % nominal capacity, unmeasured speed), and a reversible GLM benchmark.
- 2026-10-31: adopt 84000 MiB with LFU after cap's +2.7 %, observed timed passes gold and ~4.4 GB above valve reserve. Production argo-things `60335ee`; live check 5.20 cold / 5.75 warm tok/s, md5 gold, supersedes pending-rollout notes.
- 2026-10-31: accept prefill bank v3 pending clean-tree x3 and image: pb2 measured about +45 % prefill with decode and bytes unchanged; shared landing replaces staging without taking decode cache.
- 2026-10-31: park NUC decode tier: hedge −2.8 % with reader-backend regression, then ~−1 % after the fix. At ~1.8 ms RTT, pending-row wait and overhead outweigh wins against the local tail; exposed-wait counters are not additive delay. Revisit age-limited i5 only if economics change. Today's kernels also make NUC prefill offload unviable.
- 2026-10-31: rank remaining levers dense-spine GEMV (~68 ms/token, gm ~6.9 ms potential), bank GEMV (~56 ms at ~132 GB/s, bg 10–19 ms ceiling), then read waits (~40 ms). Queue gm/bg/thp/z/x3; neutral affinity/top-k/demand readers/shared reorder stay off, 0012c/0024 hostalloc/MTP stay rejected. node-B remains K3; byte-stride is +3.2 % capacity only.
- 2026-10-31: prefill bank adopted after clean-tree x3 (+47 % / +48 %, unchanged decode/golds); deployed g72518b8, production patch 0020 (ledger 0010), argo-things 5df13e2, 84000 MiB LFU. Public decode 5.254 cold / 5.755 warm tok/s, md5 9449ae5738; 2k prefill 108.7 / 109.2 tok/s (previous ~72), following 32-token decode 2.65 / 3.52 tok/s, md5 aa6d55b8e3 both passes (no prior reference for this fixture; x3 matched long-prompt golds). Valve minimum 6.90 GB vs 4.29 GB reserve, 0 releases.
- 2026-10-31: close host-bank levers: bg −60 %, dma single copy engine ~58 GB/s and ring 3x slower than direct bank reads, gm neutral to −0.5 %, hb neutral. Preserve stock scheduling; standalone bandwidth gains are not engine gains.
- 2026-10-31: THP passed the fixed checker, +1.36 % from the fill side with gold output; next step is the pending huge-page bank env flip (`LLAMA_EXPERT_STORE_THP_BANK=1`), +1.3 % expected.
- 2026-10-31: ready flags z c4 measured −7 %, gold; spinning GPU blocks cost more than the host wait they hide. Rejected; idea closed.
- 2026-10-31: fix the stack: node-B-only 0004b CPU-slot-map guard entered patches/ in aa52f22, was included in ge4e4290 and subsequent production images/window stack checks, and shifted prefill-bank context. Move to tools/nodeb/ in 72518b8; Spark GPU slot maps are unaffected, measurements stand.
- 2026-10-31: the host-bank plan outcome supersedes the earlier queued-lever ranking: Spark GLM-5.3 Q2 is near its architectural floor at ~5.8 tok/s warm for this workload. Material changes need a smaller quant per expert, read parallelism, or node-B; none has a quantified gain here.
- 2026-11-05: Spark Flash: SPLIT_LATE=1 adopted (+7 %, same bytes, argo-things #135). MTP (+15-22 %) rejected for now: not reproducible; parked with the node-B restart check in the Backlog section.
- 2026-11-10: Spark Flash: column split from three clients adopted (0067, +2.9 % at three clients, +9 % at four and five, same bytes, argo-things #176); NUC expert tier stays off (+2-3.5 % for 50-60 W).
- 2026-11-10: exact MTP speculation (0070) closed on both boxes: byte-exact at up to 8 columns, but 25-32 % slower at one and two clients and 9 % slower at three to five on the node-B, and no gain on the Spark. Kept in the stack off by default.
- 2026-11-27: Spark Flash single stream: 0079 (late zero-record exit also for swiglu_clamp) adopted, +1.0-1.7 % (17.5 -> 17.75 tok/s), same bytes. 0078 (expert bank in device memory) measured and parked: experts 207 GB/s but every spine kernel 5-10 % slower at the same clocks, net -1.5 %; kept off. The NUC/10GbE path stays parked for Flash (roofline ceiling ~+9 %).
- 2026-11-27: 0080: `GGML_CUDA_FUSE_GDN_STATE_MULTI=1` for the Spark (the ek fault does not reproduce on the stack through 0079; eager lookups' ids/pointers checked), +1.5 % single stream, same bytes; default off, the node-B unchanged until checked there. Shipped 2026-11-29 (argo-things #217): production 17.08 -> 17.49 tok/s.
- 2026-11-30: node-B (Flash Q4): HBM tier 40960 -> 48000 MiB (+4.1 % one client; +4.6 % together with 0080's MULTI, +0.5 %; 1M prompt validated, 52000 no better) shipped (argo-things #223). 0079 and the split-path trace are inert there (split off next to the HBM tier). Next node-B lever needs its own per-token profile (GGML_CUDA_OP_PROFILE, nsys import failed).

**Fork tree (2026-12-01, Mon):** the patch stack is now the commit history of https://github.com/xerootg/llama.cpp
`main` (upstream 547208dc + 55 commits, one per patch, tree hash 5f6a092e identical to the glob-applied stack).
`versions.env` pins the fork commit; Dockerfiles clone it; `patches/` moved to `archive/patches/` and the
patch-stack checker was replaced by `fork-pin.yml` (LLAMA_SHA must descend from LLAMA_UPSTREAM_SHA on the fork).
New kernel work: branch + PR on the fork, then bump LLAMA_SHA here.

**Distributed single stream, measured (2026-12-02, Wed):** bit-exact remote expert rows at N = 1 work (fork PR #1,
window rs), but nuc2 cannot compute a pair inside the Spark's ~0.3 ms per-layer window: CPU 0.29 ms per pair at best
(PR #17), Arc exact 0.7 ms fixed + 0.3 per pair. The NUCs do not raise single-stream tok/s on GLM-5.3-Flash; the
per-token link waits (140 x 82 us) also bound the dense-spine split to a few percent. Next on the Spark itself: the
expert GEMVs (IQ3_XXS 162 GB/s, IQ2_XS 181) and the small-N Q8_0 spine GEMVs (171 GB/s), about 3 ms per token
together, then fusions; a partner box needs a PCIe NIC
under 40 us and 150+ GB/s to pay.

**Spark single stream: launch diet withdrawn, device bank parked (2026-12-02, Wed):** windows contend/order (TLB reach,
fill copies, placement, power ruled out for the tested shapes), q8 (370 fewer launches per token, no change) and dv
(device bank −1.6 % at the bench, traces too noisy for per-kernel claims) leave one fact: the token is GEMV time with
the experts at the host bank's 165 GB/s, and moving them to device memory loses 1.6 % for a reason no kernel duration
shows. Rule from now on: compare builds with bench legs, not single traces. Next candidate levers need a new idea,
not another window on this one.

**Device bank closed (2026-12-02, Wed, windows w1/w2):** its loss was whole-record DMA copies on the real-lookup
path (hook statistics, not traces); pipelined piece uploads (fork PR dev-bank-pipe) cut it from −1.8 % to −0.5 %, and
no gain appears underneath. Expert placement is not a lever on the Spark. The single stream stays at 18.0-18.2 tok/s
on the bench; remaining ideas need either a new quant or a partner box.

**Q4 program (2026-12-03, Thu):** Flash UD-Q4_K_XL for coding use; NUCs as an exact warm compute tier. First number:
the Spark alone 7.0 tok/s at 80 % hit rate (gold `b2e717fc3e`); aggregate hook service time suggests up to ~70 ms
per token of NVMe wait, a conditional figure until the critical-path wait is measured. Order of work:
Q4 placement from the routing trace (Friday), dynamic warm set with
local-M.2 hydration, batched remote path for prefill, then the prefill profile. Vision is live on the Spark.
**Dropped (2026-12-03): pair-group scheduling in f53q.** nuc2 serves pairs at the DDR5 bus limit (63-80 GB/s of 89.6);
4 pairs take ~0.9 ms by physics and fit the Q4 window; grouping would buy 5-20 %. Not worth a change.

**Weight compiler Pass A 2x2 ablation & KT trellis rows (2026-12-13, Sun):** Measured on `node-B` (`docs/WEIGHT_COMPILER.md`):
splitting `4-bit IQ4_KT` on `ffn_down_exps` and `3-bit IQ3_KT` on `gate/up` (`Q8_0`/`F32` `9.16 GiB` spine, unrotated)
gives `UD-IQ3_4_KT-imat` (`130.6 GiB`, `3.58` bpw, WikiText-2 `Mean KLD 0.1499 +- 0.0022`, `Median KLD 0.0360`,
`Top-1 87.2 %`, managed `38.1 / 41.0 tok/s`), beating `148.1 GiB` whole `IQ4_KT` on Median KLD and Top-1 while saving
`17.5 GiB` and cutting Spark `UD-Q2_K_XL`'s Mean KLD by 65 %. Full-row `4096/2048` Walsh-Hadamard hurt at both 3.29 bpw
(`0.1751 -> 0.1917`) and 3.58 bpw (`0.1499 -> 0.1531`) because `2048`-wide FWHT flattened `ffn_down_exps` post-SwiGLU
`28.3x` `imatrix` channel selectivity to `1.5x`. Hadamard is dropped from Pass A and runtime tiers; `tools/glm53/kt_trellis.h`,
`f53q` `154`/`155` support, and `tools/glm53/flash/kt_cuda_harness.cu` pin bit-exact CUDA/x86 KT rows.

- 2026-12-28: evo-1 moves toward HIP (the bit-exact path): fork `#43` enables RDNA sparse attention and a batch-invariant HIP decode launch. Vulkan stays a speed reference only: it exited with device-lost 61 times in ten days, on long prompts where a timing line precedes the exit and the fork's batch-invariance work exists only in ggml-cuda (Vulkan has separate shaders). Whether the served head switches to HIP is an open owner decision. Next HIP kernels in order: GATED_DELTA_NET prefill, MoE mmvq/MMQ on RDNA3.5, TOP_K, sparse tile config.
