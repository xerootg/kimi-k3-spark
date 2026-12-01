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
CUDA virtual-thread reduction order of `mul_mat_vec_q`) and the CPU (`g53cs`) and SYCL (`g53x`) servers reproduce
it: 32,768 expert rows computed on the NUCs and replayed through the GPU kernels, 0 differ (window nd6). That is
the model for everything below: **a written arithmetic specification per op, implemented on each box, verified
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

Nothing is ever *added* across boxes. The link carries whole vectors (16 KB for 4096 floats) that are
concatenated, never summed. The owner box (the Spark) runs the small ops that fix the order: residual adds,
norms, the router, the expert weighted sum, sampling. Those ops read a few kilobytes, so their cost is nil; their
inputs are the gathered vectors, bit-identical wherever they were produced.

What this requires of every box: the exact spec for the ops it owns. For the experts that exists (IQ2_XS,
IQ3_XXS, IQ4_XS on CPU and SYCL). For the dense rows and the attention heads it does not: Q5_K / Q6_K / Q8_0
GEMV, the KDA recurrence (`gated_delta_net`), the short convolution, flash attention for the DSA layers, RMS norm,
the lightning indexer. Each needs its spec written from the CUDA kernels the Spark runs (the way `g53exact` was
written from `mul_mat_vec_q`) and a certified portable implementation.

## 2. What is already in the fork

- `g53exact.h`, `g53ref_exact.cpp`, `g53cs`, `g53x`: the exact expert arithmetic and two certified
  implementations (static AVX2 CPU; SYCL on Arc), with `cuda_serve_check.py` as the byte gate.
- The remote tier (patches 0003, 0049, 0067): the Spark posts expert ids and the input vector to boxes over TCP,
  gets rows back, merges them in a fixed order after the late matmul; byte-exact at one to five clients
  (window nuc5). Its transport (`remote_client`, pipelined, busy-polled socket) and its server framing
  (`int32[17] + f32 input -> f32 rows`) are the seed of the row-server protocol.
- Batch-invariant decode (0054-0067): a sequence's bytes do not depend on who else is in the batch. Needed so
  the partner's rows for one stream do not depend on the batch either.
- The placement tools (`tools/glm53/place.py`, `PLACEMENT.md`): ownership of experts by box from routing traces;
  the routing trace itself (0081) is being collected now.

## 3. What is missing (the work)

1. **Exact specs and portable implementations for the dense layer ops** (section 1's last paragraph). The
   largest item. Order of value: Q5_K/Q6_K GEMV (the attention projections and shared FFN are most of the dense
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
5. **Loss of today's gold hashes.** The arithmetic is the same, but the *assignment* of rows to boxes does not
   change any value: with the specs certified, the bytes stay today's bytes. This is the whole point of the
   output-dimension split: no new association, no new golds.

## 4. The link budget

Per token, 46 layers x 3 gathers = ~140 round trips in which the Spark waits for a partner's rows (the posts
of the input vector overlap with local compute; the waits do not, unless the partner is faster than needed).

| link | round trip | per token | note |
|---|---|---|---|
| today: kernel TCP, Spark ConnectX <-> NUC USB 10GbE | ~100 us (ping 70-110 us measured 2026-11-27) | ~14 ms | wipes out most of the gain |
| user-space polled framing on the same adapters (AF_XDP / raw sockets, no TCP, no interrupts) | 30-40 us (to be measured) | 4-6 ms | "our own RDMA": zero-copy, polled, our framing; no hardware RDMA because the USB adapter has none |
| RoCE, ConnectX on both ends (a PCIe-slot box: ConnectX-5 ~$150 + QSFP28 adapter) | 5-10 us | ~1 ms | the real thing |
| bespoke hardware on a PCIe/CXL link | design parameter | - | the row-server protocol is the interface |

The transport is a separate, testable piece: a request/response of 16 KB in, N x 16 KB out, with a sequence
number, no retransmission state (a lost frame is a lost token: abort and resync, like the breaker today).

## 5. What it gives

Decode is bandwidth-bound: a token is ~9.3 GB of reads (6.6 dense, 2.6 experts) and the Spark reads at ~220
GB/s (53 ms today). With output-row partitioning, shares follow bandwidth, and the token takes the slowest
share plus the link.

| partner(s) | partner read speed | best share off the Spark | per token (zero link) | with 40 us RTT | with 8 us RTT |
|---|---|---|---|---|---|
| two NUCs, exact kernels as today (~20-23 GB/s each) | 45 | 17 % | ~44 ms | ~50 ms (20 tok/s) | ~45 ms (22) |
| two NUCs, bandwidth-optimal exact kernels (~45 GB/s each, section 6) | 90 | 29 % | ~38 ms | ~43 ms (23) | ~39 ms (26) |
| one Strix/Gorgon Halo box (~220 GB/s) | 220 | 50 % | ~27 ms | ~32 ms (31) | ~28 ms (36) |
| Halo + two NUCs | 310 | 58 % | ~22 ms | ~28 ms (36) | ~23 ms (43) |

These assume the partner's exact kernels reach the stated read speed (section 6 is the measurement) and that
the Spark's own share keeps its ~220 GB/s. The NUC-only row is the one the existing hardware can reach: +10 to
+35 % depending on kernels and transport. The Halo row is where the ceiling really moves.

## 6. Measure first (cheap, decides the rest)

1. **NUC exact-kernel read ceiling.** Today's exact expert kernels are compute-bound (20-23 of 59 GB/s). Can an
   exact kernel be bandwidth-bound? The spec fixes the *order* of the arithmetic, not its vectorization: a
   fixed order can still be evaluated with wide integer dot products (AVX2/AVX-VNNI on the cores, `dp4a`-class
   on the Arc) as long as the accumulation tree is the specified one. Build the Q5_K GEMV spec + a fast exact
   CPU and a SYCL implementation; measure GB/s against `g53cs`' bench; gate with the dump replay.
   Also: DIMM speed on the NUCs (the platform takes DDR5-6400; 5600 -> 6400 is +14 % for free).
2. **Round-trip floor on the existing adapters.** `tools/distributed/rrlat.c` with a polled user-space path
   (raw socket / AF_XDP, no TCP): 16 KB request, 16 KB reply, p50/p99 over the Spark ConnectX <-> NUC USB-10GbE
   path, both directions. If it lands near 40 us the NUC plan is +20-30 %; near 100 us it is not worth the
   engine work on the existing boxes.
3. **A paper check of the gather count.** Walk one Flash layer in the fork's graph builder and count the points
   where a partner's rows are needed before the next op can start; three is the estimate above, the real
   number sets the link budget.

## 7. Size and order

The engine work is the same whichever partner exists, so it is not wasted by buying a box later. Order:
(1) the two measurements above (two evenings); (2) the Q5_K/Q6_K/Q8_0 exact spec and portable kernels with the
dump gate (the pattern exists; weeks); (3) the row-ownership graph in the fork, dense layers first with the
NUCs as partners, byte-identical by the standard fixtures; (4) KDA head ownership; (5) the transport. Expect a
quarter of evenings for the existing hardware to reach ~23-26 tok/s; the Halo box then slots into the same
protocol for ~31-36.
