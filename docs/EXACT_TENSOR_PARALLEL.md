# Exact tensor parallelism across unlike boxes (discovery, 2026-12-01)

Haley's goal: raise the single-stream decode ceiling of GLM-5.3-Flash above what one box's memory bandwidth
allows, using more than one box, **with bit-identical output** ("math is math, a different answer is wrong"),
and **independent of CUDA / Arc / ROCm** so bespoke hardware can join later. This page is the discovery: what
makes it exact by construction, what the fork already has, what is missing, what it would give, and what to
measure first. It is a plan, not a result.

## 0. The principle: exact by construction, not by luck

Floating-point results differ between devices only where an *order* is left to the implementation: the order in
which products are accumulated, the width of intermediate values, how `exp`/`rcp` are approximated, whether
subnormals are flushed. The fork removed that freedom for expert rows once already: `tools/glm53/g53exact.h`
specifies the GB10's arithmetic (FTZ fp32, binary16 scale boundaries, MUFU `rcp`/`ex2` as emulated tables, the
CUDA virtual-thread reduction order of `mul_mat_vec_q`) and implementations reproduce it: for Kimi-K3's 6144-wide
experts the CPU (`k3cs`) and SYCL (`k3x`) servers were certified; for Flash's 4096-wide IQ2_XS/IQ3_XXS experts the CPU
server `f53s` was: 32,768 rows computed on the NUCs and replayed through the GPU kernels, 0 differ (window nd6).
Not certified for Flash: the IQ4_XS down projections of layers 11, 12 and 44, the MTP layer, and any SYCL path
(`tools/glm53/flash/README.md`). That is the model for everything below: **a written arithmetic specification per op, implemented on each box, verified
by digest.** CUDA is one implementation of the spec, not the reference; a bespoke accelerator is another.

## 1. The partition that needs no cross-box arithmetic

Tensor parallelism in the usual sense splits a matrix along the *reduction* dimension and adds partial sums from
each box. That addition is a new association order, so it is not exact unless the partial sums are combined in
integer arithmetic. The fork does not need it. Every large matrix of the decode step can be split along the
*output* dimension instead, where the pieces are independent:

| op | split | what crosses the link | exact because |
|---|---|---|---|
| attention projections q/k/v | by head | nothing (each box owns whole heads) | a head's rows are complete on one box |
| attention / KDA recurrence | by head | nothing (state of a head lives where the head lives) | same |
| attention output projection | by output row | the full attention output (all heads) is needed as input: all-gather #1 | each output row computed whole on one box |
| dense/shared FFN gate, up | by output row | the layer input (all-gather #2, the residual after attention) | same |
| dense/shared FFN down | by output row | the full activation (all-gather #3) | same |
| routed experts | by expert (the remote tier's split) | the expert input; each expert's rows return whole | the fork does this today, exact |
| expert weighted sum, residual adds, norms, router | not split: the *owner* does them in the fixed order | expert outputs come to the owner | one box, one order |
| output head | by output row (vocab) | the final hidden state | same |

Nothing is ever *added* across boxes. The link carries whole vectors that are concatenated, never summed: the
layer input (16 KiB for 4096 floats), the attention output before its projection (32-64 KiB, the inventory in
`evidence/glm-windows-2026-10-30/flash-roofline/spine-and-rdbw.txt`), the FFN activation before the down
projection (48 KiB), and the partner's output rows back to the owner before each residual add and norm. The owner box (the Spark) runs the small ops that fix the order: residual adds,
norms, the router, the expert weighted sum, sampling. Those ops read a few kilobytes, so their cost is nil; their
inputs are the gathered vectors, bit-identical wherever they were produced.

What this requires of every box: the exact spec for the ops it owns. For Flash's experts that exists on CPU for
IQ2_XS/IQ3_XXS (39 of 42 routed layers); IQ4_XS (layers 11, 12, 44) and SYCL are open. For the dense rows and the
attention heads it does not exist at all: Q5_K / Q6_K / Q8_0 GEMV, the KDA recurrence (`gated_delta_net`), the
short convolution, flash attention for the DSA layers, RMS norm, the lightning indexer; and Q4_K if the output
head (357 MB per token, 154,880 rows) is partitioned too — the first version keeps the head on the owner and
carries its ~1.6 ms. Each needs its spec written from the CUDA kernels the Spark runs (the way `g53exact` was
written from `mul_mat_vec_q`) and a certified portable implementation.

## 2. What is already in the fork

- `g53exact.h`, `g53ref_exact.cpp`, `g53cs`, `g53x`: the exact expert arithmetic and two certified
  implementations (static AVX2 CPU; SYCL on Arc), with `cuda_serve_check.py` as the byte gate.
- The remote tier (patches 0003, 0049, 0067): the Spark posts expert ids and the input vector to boxes over TCP,
  gets rows back, merges them in a fixed order after the late matmul; byte-exact at one to five clients
  (window nuc5). Its transport (`remote_client`, pipelined, busy-polled socket) and its server framing
  are the seed of the row-server protocol. The Flash framing (was `tools/glm53/flash/f53s.cpp`, retired; `f53q.cpp` keeps the framing): request
  `int32[4 + 2*KMAX] { magic|k, ntok, seq, 0, (gid, tok) x k }` followed by `ntok x 4096` f32 inputs, reply `k` rows
  of 4096 f32 in request order, NaN rows for pairs the box does not hold; the magic names the arithmetic mode the
  engine's own kernel uses (`0x4E440000` four-warp `ncols_dst=1`, `0x4E450000` the one-warp-per-token
  batch-invariant kernel) so a box can never answer in the wrong reduction order. A row-server protocol keeps
  that discriminator: every exact spec gets a mode id, and a reply in another mode is refused.
- Batch-invariant decode (0054-0067): a sequence's bytes do not depend on who else is in the batch. Needed so
  the partner's rows for one stream do not depend on the batch either.
- The placement tools (`tools/glm53/place.py`, `PLACEMENT.md`): ownership of experts by box from routing traces;
  the routing trace itself (0081) is being collected now.

## 3. What is missing (the work)

1. **Exact specs and portable implementations for the dense layer ops** (section 1's last paragraph), plus the
   open expert pieces (IQ4_XS layers, SYCL certification) and Q4_K if the head is partitioned. The largest item. Order of value: Q5_K/Q6_K GEMV (the attention projections and shared FFN are most of the dense
   bytes), then Q8_0, then the KDA recurrence and short conv (34 layers), then DSA attention + indexer (11
   layers), then the norms. Each certified like the experts: dumps from the Spark, replay, 0 differ.
2. **Row ownership in the engine.** The fork's graph builder has to build, per layer, only the owner's rows of
   each matrix on the Spark, post the input vector to the partners, receive their rows into the right offsets
   of the output tensor, and continue. Three gather points per layer (section 1). The early/late split and the
   async mailbox are the pattern: post, compute what is local, wait at the point of use.
3. **Head ownership for the recurrent layers.** A head's KDA state must live on the box that owns the head for
   the whole conversation (state size per head per slot is fixed; the partner needs its own state memory, and
   checkpoints/snapshots have to include it).
4. **A low-latency transport.** Section 4.
5. **Recovery with remote state.** Today's remote tier is stateless: a box that misses its deadline is bypassed
   and the rows are computed locally (the breaker drains or reconnects, patch 0003). A partner that owns KDA
   heads cannot be bypassed: a lost reply leaves its heads' state advanced for a token the owner may redo, so
   the heads diverge. This needs a commit/rollback protocol across all head owners (or state checkpoints per
   token with replay) before any such transport replaces the current one. New work, not in the tier today.
6. **Today's gold hashes stay.** The arithmetic is the same and the *assignment* of rows to boxes changes no
   value: with the specs certified, the bytes stay today's bytes. That is the point of the output-dimension
   split: no new association, no new golds.

## 4. The link budget

Per token, a provisional count of 46 layers x 3 dependency points = ~140 waits for a partner's rows (each wait
pairs a post of 16-64 KiB with a return of the partner's rows; the posts overlap with local compute, the waits
do not unless the partner is faster than needed). Section 6's third measurement derives the real count, the
payload sizes and the fan-out from the graph; the budget below uses 140 x one round trip of 16 KiB each way
and must be redone with the real sizes before it is used to accept or reject the engine work.

| link | round trip | per token | note |
|---|---|---|---|
| today: kernel TCP, Spark <-> NUC USB 10GbE, 16 KiB each way | **120 us p50, 90 us min, 150 p90, 230 p99 (measured 2026-12-01, spinning receiver, TCP_NODELAY)** | ~17 ms | the NUC's USB NIC costs 30-35 us per traversal; 64 B rounds are bimodal (43 / 77 us, the xHCI 40 us interrupt quantum) |
| the same adapters, everything tuned (spin, cpu_dma_latency 0, r8152 rx-usecs 0; UDP 12 x 1472 B) | 64 B: 41 us p50; 16 KiB UDP: to be re-measured (the first run's server replied short, see `rtt/results.txt`); TCP 16 KiB is the valid figure | ~17 ms | measured; the Spark's ConnectX coalescing changes nothing (rx-usecs 0: identical); the floor is the USB-NIC end |
| the same adapters with the driver/kernel levers found 2026-12-01 (`rtt/NOTES-nuc-usb-driver.txt`): xHCI interrupt moderation 40 us -> 0 (IR0_IMOD, written live through /dev/mem; xhci_hcd is built in, no module parameter in Ubuntu 6.8), r8152 rx-usecs 5, spinning receiver, TCP or UDP with UDP_SEGMENT+UDP_GRO | **81-86 us p50, ~145 p90, 180-230 p99, 70 min** (3 runs); 64 B 35.5 us p50 | ~11.5 ms | -35 us from knobs alone; driver patches (tx_bottom inline instead of the tasklet, URB early-size flush) worth another 5-10; the remaining ~70 us is wire serialization (2 x 13), USB bulk (2 x 8), device aggregation and four host hops: below ~60 us needs a PCIe/Thunderbolt NIC |
| RoCE, ConnectX on both ends (a PCIe-slot box: ConnectX-5 ~$150 + QSFP28 adapter) | 5-10 us | ~1 ms | the real thing |
| bespoke hardware on a PCIe/CXL link | design parameter | - | the row-server protocol is the interface |

**Measured verdict for the existing boxes (evidence `tp/rtt/`):** the 16 KiB exchange floor on the NUC USB adapters is
~120 us p50 even with user-space spinning, and ~140 waits per token make that ~17 ms: about what the NUCs' whole
share of the reading can save even at their measured 74 GB/s exact-kernel speed (section 6), so the best case is
level with today. On this hardware the link, not the kernels, rules the NUC route out; only a NUC with
a PCIe or Thunderbolt NIC toward the Spark (the Spark has no Thunderbolt) would change that.

The transport is a separate, testable piece: a request/response of 16 KB in, N x 16 KB out, with a sequence
number, no retransmission state (a lost frame is a lost token: abort and resync, like the breaker today).

## 5. What it gives

Decode is bandwidth-bound, but not all of the token is partitionable. Kernel time per token in trace A2 (window
kw; kernel sums over 55 tokens, `kw/tokbreak-A2.txt`; the GPU is covered 52.7 of the 53.8 ms wall, the rest
idle; the deployed server does 17.49 tok/s = ~57 ms with its own overhead), in disjoint categories:

| category | ms/token | partitionable by output rows? |
|---|---|---|
| dense GEMVs Q5_K + Q6_K + Q8_0 (attention projections, shared FFN, hyper-connection) | 29.3 | yes |
| routed experts (IQ2_XS, IQ3_XXS, IQ4_XS) | 17.1 | yes, by expert |
| output head Q4_K | 1.6 | yes, but kept on the owner in a first version |
| router F32 GEMV | 1.0 | no (owner) |
| quantize launches | 1.7 | no (owner; one per GEMV it runs) |
| small kernels (norms, bcasts, state ops, ~2500 launches) | 5.1 | no (owner) |
| kernel sum | 55.8 | (overlaps on two streams; wall 53.8) |

Partitionable: 46.4 ms. Retained on the owner: 9.4 ms. Token time = 9.4 + 46.4 x (1 - share) + link, where the
share follows the partners' certified read speed against the Spark's 220 GB/s; the retained part partly
overlaps the partners' work (not counted), and the owner's quantize launches shrink with its share (not counted).

| partner(s) | partner read speed (GB/s) | share off the Spark | 40 us link | 8 us link | measured 120 us link |
|---|---|---|---|---|---|
| two NUCs, today's exact kernels (~20-23 each) | 45 | 17 % | ~53 ms (19 tok/s: level) | ~49 ms (20) | ~65 ms (15: slower) |
| two NUCs, bandwidth-bound exact kernels (~45 each) | 90 | 29 % | ~48 ms (21) | ~43 ms (23) | ~59 ms (17: slower) |
| two NUCs at the **measured** exact Q5_K speed (74 each, 14 threads) | 148 | 40 % | ~43 ms (23) | ~38 ms (26) | ~54 ms (18.5: level) at 120 us; **~49 ms (20.5) at the tuned 82 us** |
| one Strix/Gorgon Halo box (~220) | 220 | 50 % | ~38 ms (26) | ~34 ms (30) | - |
| Halo + two NUCs | 310 | 58 % | ~35 ms (29) | ~30 ms (33) | - |

Against the deployed 17.5 tok/s: on the existing links as they are (120 us) the NUCs make the token slower; with
the xHCI/r8152 levers of section 4 (82 us) and their measured 74 GB/s exact kernels they reach ~20-21 tok/s
(+10-17 %); with a sub-40 us link at most +20-30 %; a Halo-class partner with
RoCE gives +50-70 %. The owner's fixed ~9.4 ms is why doubling the read bandwidth does not double the speed;
shrinking that tail (the launch-fusion work in the ledger) helps every configuration.

## 6. Measure first (cheap, decides the rest)

1. **NUC exact-kernel read ceiling: done 2026-12-01, yes** (`tools/exacttp/`: `SPEC-q5k.md`, `q5k_exact.h`,
   `q5k_ref.cpp`, `q5k_fast.cpp`, `bw.cpp`, `dump.cpp`, `RESULT.md`; dumps on the Spark under `~/kf/exacttp/`).
   The spec of the production dispatch (`mul_mat_vec_q<Q5_K,1,false,false,false>` under
   `GGML_CUDA_BATCH_INVARIANT=1`: 4 warps, 128 virtual threads per row, dp4a over 8 values, FTZ fp32 with the
   exact FMA/FADD pattern read from the SASS, the ((w0+w1)+w2)+w3 cross-warp sum then the xor butterfly) is
   reproduced bit for bit by a scalar reference on the Spark's Grace cores and on nuc2, and by a fast AVX2/AVX-VNNI
   kernel: 0 differing floats over 376,832 outputs (46 rotated 1 GiB copies), also for 2048x4096 and for the
   8-warp order without batch invariance (checking one order's dump against the other differs in 4,924 of 8,192
   rows by 1-2 ulp: the reduction order is load-bearing). Speed on nuc2: **63.7 GB/s at 8 threads, 73.7 at 14, i.e.
   81-90 % of the box's measured 82 GB/s streaming read** (2 x 32 GB DDR5-5600; the earlier 59 GB/s figure was low),
   against ~20-23 for the compute-bound exact expert kernels. One thread is compute-bound (~50 cycles per
   176-byte block). Q6_K has a scalar spec and reference (0 differ; its SASS fuses the final add into an FFMA
   where Q5_K does not), no fast kernel yet; Q8_0 and the Arc/SYCL path are next.
2. **Round-trip floor on the existing adapters: done 2026-12-01** (`evidence/.../tp/rtt/`: `udppp.c`, `rrlat.c -p`,
   `run.sh`, `results.txt`). 16 KiB each way: TCP with a spinning receiver 120 us p50 / 90 min / 230 p99
   Spark<->nuc2; UDP in 12 datagrams: first run invalid (short replies, tool fixed, re-measure pending); 64 B rounds 41 us p50 only with the NUC kept hot
   (cpu_dma_latency 0, r8152 rx-usecs 0, both runtime-only). NUC<->NUC over two USB adapters: min 62-70 us, so
   each USB NIC end costs ~30-35 us; the Spark and switch share ~10 us; the Spark's ConnectX coalescing is
   irrelevant (rx-usecs 0 changed nothing). MTU 1500 everywhere; Spark bond0 is LACP over the ConnectX and the
   onboard Realtek 10G, so a flow's NIC depends on the port pair. **Verdict: not near 40 us as shipped.** Follow-up the same day (`rtt/NOTES-nuc-usb-driver.txt`, `xhci_imod.py`,
   `udpgso.c`): the xHCI interrupt moderation (40 us) is the quantum; with it at 0 (live MMIO write), r8152
   rx-usecs 5 (0 is worse: a 16 KiB burst splits into many URBs), a spinning receiver and TCP or UDP-GSO/GRO the
   16 KiB round trip is 81-86 us p50 / 70 min; nothing persistent was changed. To keep it: a boot-time oneshot for
   the IMOD write (or an `imod_interval` module parameter in a rebuilt kernel), `ethtool -C rx-usecs 5` in the
   netplan/udev, and the engine's receiver spinning. The NUC route then is marginally positive (section 5), not a
   ceiling lift.**
3. **A paper check of the gather count.** Walk one Flash layer in the fork's graph builder and count the points
   where a partner's rows are needed before the next op can start; three is the estimate above, the real
   number sets the link budget.

## 7. Size and order

The engine work is the same whichever partner exists, so it is not wasted by buying a box later. Order:
(1) the two measurements above (two evenings); (2) the Q5_K/Q6_K/Q8_0 exact spec and portable kernels with the
dump gate (the pattern exists; weeks); (3) the row-ownership graph in the fork, dense layers first with the
NUCs as partners, byte-identical by the standard fixtures; (4) KDA head ownership; (5) the transport. With the
link floor measured, the existing hardware does not reach a gain at all; the engine and spec work (a quarter of
evenings) pays only with a partner on a sub-40 us link: a Halo-class box with RoCE for ~26-30 tok/s, or any
box of that bandwidth on a PCIe NIC.
