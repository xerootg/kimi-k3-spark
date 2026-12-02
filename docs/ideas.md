# Owner's ideas and their sanity checks

Haley asked (2026-11-08) for every unconventional idea she raises to be written down here and checked for sanity
against measured numbers, not only intuition. Each entry gives the idea in her terms, a verdict, the reason with
numbers, and what happens next. Re-check an entry when the facts under it change (new links, new model, new
patch); the ledger (`docs/experiments.md`) holds the experiments themselves, this file holds the ideas.

Verdicts: **sane** (numbers support it, worth doing), **promising** (numbers point the right way, needs a
measurement), **partly** (right direction, smaller payoff than hoped), **no** (numbers rule it out),
**premise wrong** (rests on something that is not true), **rejected** (owner's call).

| date | idea | verdict | next |
|---|---|---|---|
| 2026-11-06 | NUCs make too many network round trips; we are using them wrong | sane | built (0049 + 0067), measured on five slots 2026-11-10: +2-3.5 % at four and five clients for 50-60 W, stays off; the column split it needs pays alone (+9 %) and is in production since 2026-11-10 (#176) |
| 2026-11-06 | Distribute inference to the NUCs once the faster links exist | partly | re-check when the links land |
| 2026-11-08 | KV cache that resizes per conversation | sane, built (0052) | decided 2026-11-09: fixed share per slot (Spark), three slots |
| 2026-11-08 | Keep each conversation's KV contiguous | sane | part of the per-conversation design |
| 2026-11-08 | SIMD can't help because the KV is not contiguous | premise wrong | none |
| 2026-11-08 | Put the KV on another machine on the network | no (active), sane (idle parking) | parking only |
| 2026-11-08 | Compress the KV (8-bit) | rejected | none |
| 2026-11-08 | Park idle conversations' KV on NVMe, reload on demand | sane | next step after 0052: resident slots now refuse when memory is full instead of parking |
| 2026-11-08 | Several 1M conversations on the node-B; leave KV in HBM and serve as many as fit | sane | follows the per-conversation build |
| 2026-11-08 | Keep the KV in host memory and let the GPU read it over the fast link | partly (measured on the node-B: decode at depth faster, prefill at depth 35-55 % slower) | in the node-B production PR (1M per slot, no refusals); prefill path next |
| 2026-11-08 | The Spark as the general local failover for the node-B | sane | Juno done in argo-things #159; public endpoint and workbench next |
| 2026-11-08 | Crack the 1M-token context ceiling | promising, works at 1.087M (needles found) | long real transcript; binbcast fix before 2.09M |
| 2026-11-09 | The node-B should serve several customers at once, quickly, without losing quality | sane (measured: five slots, bytes identical, 64-66 tok/s for five vs 44) | argo-things #169; BI attention split next |
| 2026-11-09 | RDMA over Thunderbolt between the NUCs and the Spark (Hellas thunderbolt-ibverbs) | premise partly wrong | the Spark has no Thunderbolt or USB device mode; USB gives bandwidth (10GbE adapter), the ConnectX-7 gives latency |

## NUC round trips (2026-11-06)

Idea: the NUC tier makes too many round trips, and cutting them saves time.

Verdict: sane. Patch 0049 batches every stream's NUC rows into one request per layer, so a token costs 43/N round trips
instead of 43 (about 11 at four streams, about 5 at eight). Output is byte-exact with the tier on or off. The gain is
small (+2 % at four streams, +4 % at eight, nothing at one) because the Spark's own dense work, not the network,
limits the step. It needs multi-slot serving to engage at all.

Measured on multi-slot serving (window nuc5, 2026-11-10, five batch-invariant slots): bytes identical with the tier on
and off at one to five clients (after patch 0067), and the boxes add +2.0-3.3 % at four clients, +3.3-3.5 % at five,
nothing at one and two, for about 50-60 W of NUC package power. Not worth two more machines and the network in every
decode step, so the tier stays off. The column split the tier is built on is what pays: without any box it gives
+9 % at four and five clients for about +10 W, and is in production from three clients since 2026-11-10 (acceptance
on the CI image in window sc67, argo-things #176).

## NUCs over faster links (2026-11-06)

Idea: once the links are faster, distribute more inference to the NUCs.

Verdict: partly. Faster links shrink the round-trip time, but each NUC reads memory at about a quarter of the Spark's
rate, so even a zero-latency link caps the single-stream gain at about +9 %. Multi-stream gains are larger because one
round trip then serves several streams. Re-measure when the links are in.

## Per-conversation KV resizing (2026-11-08)

Idea: let each conversation's KV grow and shrink on its own so several conversations can share the memory.

Verdict: sane. Patch 0045 (elastic KV) already does this for one conversation but switches off when `n_stream > 1`;
with it off, `--parallel 4` reserves the full cache up front. Extending it per stream is the prerequisite for
multi-slot serving (about +46 % aggregate at four streams on the Spark, plus the NUC tier). Open decision: can each
conversation reach 1M (shared pool, refuse when full) or does each get a fixed share?

Built 2026-11-08 as patch 0052 (window ek, `docs/experiments.md`): four slots of 1M each map ~440 MiB when idle and
grow per conversation; `LLAMA_ELASTIC_KV_REFUSE=1` (shared pool, a request that does not fit gets HTTP 503 and the
others continue) and `LLAMA_ELASTIC_KV_STREAM_MAX` (fixed share) are both switches, off by default. Catch found on
the way: batched decode across slots (+30 % at two, +49 % at four) changes each client's bytes depending on what else
is in the batch, so it breaks the reproducibility rule; the exact-batching knobs fix two streams but not four and eat
the gain. What holds the rule is serving the resident slots one request at a time (`LLAMA_SLOT_SERIAL=1`): same bytes
as production, and conversations stop evicting each other's KV.

## Contiguous KV per conversation (2026-11-08)

Verdict: sane, and the design already does it. Each conversation gets its own stream starting at cell 0. The virtual
addresses stay contiguous and never move; only the physical 2 MiB chunks behind them come and go. The alternative,
llama.cpp's unified cache, interleaves conversations, leaves holes when one ends, and places cells by arrival time,
which threatens byte reproducibility.

## SIMD with non-contiguous KV (2026-11-08)

Verdict: premise wrong. The KV is contiguous in the address space that kernels see; only the physical backing is in
2 MiB pieces, and aligned vector loads never straddle a piece. The GPU's form of SIMD (warps reading 16-byte
vectors side by side) is already fully used.

## KV on another machine (2026-11-08)

Idea: keep the KV on a different machine on the network.

Verdict: no for conversations that are generating, sane for parking idle ones. Each token's attention needs that
conversation's selected KV rows (about 23 MB at any depth, as 22,000 scattered 1 KiB reads) plus the indexer's scan
(up to about 0.7 GB at 1M). At 1-10 Gb/s, and with a round trip per scattered read, that is far slower than the
token itself. Moving the attention computation to the KV's machine instead adds a round trip per attention layer,
and the NUCs read memory at a quarter of the Spark's rate.

## 8-bit KV (2026-11-08)

Verdict: rejected by the owner. Each entry is rounded once, so the error does not grow inside the cache, but every
token's attention sees slightly different numbers. Sooner or later a near-tie flips, the conversation diverges, and
over a long agentic run that can change tool calls. It also breaks byte-identical comparison with the reference.

## Parking idle KV on NVMe (2026-11-08)

Idea: RAM is finite and M.2 is fast, so move the KV of conversations that are not generating to local storage and
pay the reload when they come back.

Verdict: sane. A 1M conversation on Flash is about 19 GB (11.0 KiB per token of KV plus 8.2 KiB per token of indexer
cache, from the Spark's startup log). Reloading it from NVMe takes seconds; re-reading it from scratch takes the
Spark about an hour at ~320 tok/s or less. A raw copy restores identical bytes, so reproducibility holds. Granularity is a
whole conversation. The catch: the Spark's NVMe also serves expert-cache misses, so reloads should be throttled or
scheduled between tokens. The node-B already parks in host memory (`--cache-ram 98304`, about five 1M conversations).

## Several 1M conversations on the node-B (2026-11-08)

Idea: leave the KV in HBM and serve as many conversations as HBM holds.

Verdict: sane; it is the per-conversation build applied to the node-B (stashed item "0045 make_room for the HBM
domain"). Each live conversation takes only what it uses; a full 1M one costs about 19 GB, taken from the HBM expert
tier, whose size mattered little in the 2026-11-02 context sweep (40 vs 16 GiB, same speed). Each conversation gets
somewhat slower when several generate at once; aggregate throughput rises. Not yet measured with Flash.

## KV in host memory over the CPU-GPU link (2026-11-08)

Idea: the node-B's GPU can read host memory directly, so keep the KV there instead of in HBM.

Verdict: promising. Checked on paper 2026-11-08 (ledger entry of that date):

- Flash attention is already sparse. Of 46 blocks, 11 use attention (one 512-wide latent per token, 1 KiB); the rest
  are linear KDA layers with a fixed-size state. Each attention layer's indexer picks 2048 tokens (512 pools of 4,
  plus the 3-token tail), and the CUDA flash-attention kernel compacts the mask and gathers only those rows once the
  context passes about 4,100 tokens. So the KV read per token is about 23 MB at any depth, not the whole cache.
- The indexer scan does grow with depth: one 128-wide pooled key per 4 tokens per layer, about 0.7 GB per token at
  1M (the code copies the pooled keys before scoring, which may add to that; measure).
- the CPU-GPU link is 450 GB/s each way by specification (not measured here). At 1M that is roughly 2-5 ms per token over
  the link against a ~20 ms token, and much less at shorter depth. The scattered 1 KiB gathers may be latency-bound
  rather than bandwidth-bound; that is the main unknown.
- Payoff: about 19 GB of HBM freed per 1M conversation, and room for tens of 1M conversations in host memory with no
  reload step.

Built and checked on the Spark 2026-11-08 (patch 0051, `LLAMA_KV_HOST=1`; ledger entry "KV in host memory, patch
0051"). Both caches sit in registered, huge-page host memory, and attention and the indexer still run on the GPU.
Output is byte-identical to device placement at 16k, 100k and 200k and on a needle test, and decode speed is the
same. The Spark's host and device memory are the same chips, so this proves correctness and prices the host-access
path, not the link:

- Scattered attention gathers cost the same through the host path.
- The indexer's streaming scan reads ~1.4x slower.
- Huge pages are essential: without them the GPU's scattered reads are 2-6x slower.

On the Spark the KV ops are 2-5 % of a token up to 100k. The indexer's part grows with depth: ~2.4 ms at 100k,
~20 ms at 1M by extrapolation.

node-B estimate: at 500k the indexer reads ~350 MB per token. That is about 1.2 ms over C2C against 0.2 ms from HBM,
plus whatever latency the scattered reads add. So expect a few percent slower decode at 500k-1M, for 9.6-19 GB of
HBM freed per conversation.

Measured on the node-B 2026-11-09 (window nodeb-bi, `docs/experiments.md`), five slots with 0054:

- The link is fast but not free. With 512 MiB huge pages the GPU's scattered KV gathers pay ~55 us of latency per
  token and the indexer scan streams at ~365 GB/s against ~3 TB/s from HBM (+0.8 ms per token at 500k). With the
  kernel's 64 KiB pages (0051's default here) the GPU's TLB thrashes at depth (1M scan 23 ms), so the node-B needs
  `LLAMA_KV_HOST_THP=1`.
- Decode at depth is faster in host memory (100k: 33.8 vs 28.1 tok/s; 500k: 24.0 vs 21.7), because a long
  conversation in HBM makes the valve take slots from the HBM expert tier (after a 500k request the tier served
  8 % of lookups instead of 26 %, and five short streams decoded at 43 instead of 58 tok/s).
- Prefill at depth is 35-55 % slower (100k: 645 vs 1325 tok/s), because prefill attention reads the whole KV over
  the link.
- Memory: five 1M slots = 96.25 GiB of pinned host memory, no HBM, nothing ever refused; in HBM all slots together
  get about 2M cells, at the tier's expense.

Verdict now: partly. It is the only placement that gives every slot 1M without refusals or tier loss, and it goes
into the production PR; the price is prefill speed at depth. Next: a prefill path that stages the active stream's KV
in HBM (or reads it once per ubatch) so prefill stops streaming over the link.

**Staging, 2026-11-09 (patch 0057, windows nodeb-bi3/bi4):** prompt attention now copies the stream's KV of the layer
into a device scratch buffer once per ubatch (~1 ms per layer at 100k cells) and gathers from there. Prefill with the
KV in host memory: 16k 989 -> 1550 tok/s, 100k 649 -> 1418 (HBM 1360), 500k 476 -> 838 (HBM 806); same bytes in all three
placements; decode unchanged; no extra HBM at the peak. Verdict now: sane. host memory gives every slot 1M with no
price left at prompt time; decode still pays the link's latency at depth (+0.8 ms per token per stream at 500k).

## The Spark as the node-B's failover (2026-11-08)

Idea: when the node-B is down, its clients should land on the Spark, which serves the same model, before going to a
hosted model.

Verdict: sane. Both servers run GLM-5.3-Flash (Q4 on the node-B, Q2 on the Spark) with the same API key and a 1M
context. The Spark is slower (decode ~17 against ~50 tok/s, prompts ~320 against ~1,400 tok/s), so a cold 120k-token
session takes minutes to load there, but conversations stay on owned hardware. Output differs between the two
quantizations; each server stays reproducible on its own. Juno's chain (nodeb, then spark, then Sonnet) is argo-things
#159; her utility calls cannot fail over until OpenClaw 2026.11.1. Still to do: the public endpoint
(kimi-nodeb-api) and the RE workbench's LLM profile, and the hef-posters vision calls, which have no fallback.

## Past the 1M-token ceiling (2026-11-08)

Idea: serve conversations longer than the model's 1M-token training context.

Verdict: promising, untested. Nothing in Flash's architecture fixes a maximum length: the 11 attention layers use no
positional encoding at all (`rope.dimension_count = 0`, "nope MLA"), the 35 KDA layers carry a fixed-size state, and
the indexer's only position term (`indexer_kpool_ape`) is a position inside a pool of 4 tokens, not in the sequence.
llama.cpp accepts a larger `--ctx-size` with a warning (`n_ctx_seq > n_ctx_train -- possible training context
overflow`). The DSA top-2048 selection also caps how many tokens each attention step mixes, which may help it hold up
past the trained length. Risks, in order:

- Quality: the model never saw a sequence this long, so retrieval and coherence past 1M must be measured, not
  assumed (needle-in-a-haystack at 1.2M, 1.5M and 2M, plus a long coding transcript).
- Integer overflow: a 2M-cell K tensor per layer is 2 GiB, past signed 32-bit byte offsets; kernels that index with
  `int` would break past about 2.1M cells (this bit the expert store once, fixed in the 32-bit offset entry).
- Memory and time: a 2M conversation is about 38 GB of KV plus indexer cache. Loading 2M tokens takes the Spark about
  two hours at ~320 tok/s or less; on the node-B it does not fit in HBM next to the experts, so it depends on the
  Grace-memory placement idea above.

Next: after the KV-placement prototype releases the Spark, run 1.2M / 1.5M / 2M contexts there with retrieval checks
and an offset audit of the attention, indexer and KV-copy kernels.

Measured 2026-11-08 (window ek, `docs/experiments.md`): a 1,086,899-token prompt on the Spark (patch 0053 lifts the
server's `n_ctx_train` cap) retrieved a fact from line 1 and one from the middle, and described the log correctly
before falling into a greedy repetition loop. Prefill took 2 h 40 min (75 tok/s near 1M), decode at that depth
7-9 tok/s. The offset audit found one hard limit: `binbcast.cu`'s 32-bit strides abort the prefill past ~2.09M cells
at ubatch 2048 (fix known, not applied); everything else is 64-bit.

## Several customers on the node-B at once (2026-11-09)

Idea: the three regular clients (Juno, the RE workbench, Claude Code) should all get fast answers from the node-B at
the same time, with no loss of quality; today the workbench and Juno contend.

Verdict: partly. Two things are mixed together:

- Keeping three conversations warm is easy. The node-B already parks prompt caches in host memory
  (`--cache-ram 98304`), and 0052 plus 0051 would keep three 1M conversations resident with room to spare. Memory is
  not what makes Juno wait.
- Generating for several at the same moment means batching, and batched decode changes each client's bytes depending
  on who else is in the batch (Spark window ek: every client differed at N=2 and N=4). That is not lower quality: each
  answer is computed at the same precision. It breaks the reproducibility rule, which is the owner's call to keep.
  The exact-batching knobs fixed N=2 only and cost the whole gain on the Spark.

So the contention is queueing: one server, one sequence at a time, and a deep workbench queue in front of Juno.

Options, cheapest first:
1. Serial slots with priority: Juno's requests pause the workbench between tokens, run alone, then the workbench
   resumes. Every step is still a batch of one, so bytes stay identical. Total throughput is unchanged; Juno stops
   waiting behind long workbench jobs. Needs a scheduler patch on top of 0052 and a node-B window.
2. Batch-invariant kernels: every matmul, attention and norm reduces in a fixed order whatever the batch size, so a
   client's bytes no longer depend on the batch. Concurrent and reproducible; large kernel work, some single-stream
   cost; not measured.

Owner said 2026-11-09 that crashing Juno mid-run is the thing to avoid, and that the workbench already contends with
her. Next: owner's choice between the options.

**Outcome 2026-11-09 (owner chose option 2 plus priority; Spark windows bi1-bi5):** done on the Spark. Patch 0054
(`GGML_CUDA_BATCH_INVARIANT=1`) makes batched decode byte-identical per client at N=1..4 (with a 16k conversation in
the batch, two rounds, two processes) at 23.8 tok/s aggregate for four clients against 14.8 one at a time, and costs
~0.5 % single-stream, not the "large" cost feared above: only kernel choices and work splits that followed the batch
had to be pinned. Patch 0055 maps API keys to classes: Juno's first token in 0.4-0.6 s while three others generate or a
fourth waits (95 s without), 2-3 s while another client's 16k prompt is read (27.5 s without). Numbers in
`docs/experiments.md`; next is a node-B window and the client keys.

**node-B, 2026-11-09 (window nodeb-bi):** the same holds on node-B with five slots (Juno, workbench x2, Claude Code,
hef-posters): every client its solo bytes at N=1..5 with 16k/64k prompts in two processes; 64-66 tok/s for five
clients against 44 one at a time; Juno's first token 0.15-0.3 s under load, and with the hold rule her decode stays at
40-45 tok/s when others' prompts are read or arrive (4.9-10 tok/s without it), at the cost of the others' new prompts
waiting for her current answer. The price on node-B is larger than on the Spark: ~4 % single-stream short, ~16 % at
16k depth (the invariant attention gives up stream-K, which a 132-SM GPU misses more), and a dip at exactly four
streams. Next: argo-things #169 for the node-B, then an invariant attention with a fixed KV split.

**Costs removed, 2026-11-09 (patches 0056-0058, windows nodeb-bi3/bi4; #169 is production):** the invariant attention
now splits each stream's cells into fixed chunks (parallel and still invariant), the top-k is an exact radix select,
and the fused one-column kernels stay on because they compute the same bits. The "dip at four streams" was not batch
invariance: when the busy slots are not contiguous (0, 1, 2 and 4) llama.cpp ran one pass per run of slots, stock
alike; 0058 runs them in one pass. Against production #169: four clients 50 -> 69 tok/s, one client after 16k ~35 ->
~43 (stock single slot 41.6), a 100k prompt 647 -> 1422 tok/s with the KV in host memory, every client still byte-identical
alone or batched. Verdict now: sane, and close to free (~2 % short single-stream left).

**A cost the tests did not see, 2026-11-10 (node-B window nc4):** reading a prompt gets slower with the context held by
the other slots, about 2 ns per prompt token for every cell they hold: a 16k prompt reads at 1340 tok/s instead of
1640 while another slot holds a 64k conversation. The earlier acceptance runs never had two long conversations in
different slots. The likely cause is in the model's pooled indexer (its pool list covers all slots and masks the
others out), which is base code and in production. If it is linear, four other customers at 100k each would more than
double the time to read a prompt, and four at 1M would make it about fifteen times longer. So "several customers at
once" is close to free only while the others' conversations are short. Next: confirm on the production image, then
build the pool list per conversation and prove the bytes do not change.

**Confirmed and fixed, 2026-11-10 (node-B window nc5, patch 0071):** the production image shows it (a 16k prompt reads
at 1630 tok/s in a fresh server, 1341 next to a 16k and a 64k conversation, 966 after a 200k one as well), and it
slows decoding too (53.7 tok/s down to 44-46). With the pool list built per conversation the read stays at 1632-1670
tok/s and the decode at 50-53, and every answer is byte-identical to before. So several long conversations per box no
longer tax each other's speed through the indexer; what they still share is memory and the batch itself.

**Without the hold rule and with long sessions on the Spark, 2026-11-10 (windows nc5-nc7, nc-s2 to nc-s6; argo-things
#177 and #178, both waiting for the owner):** other clients' prompts can be read in pieces between Juno's decode steps
with every byte unchanged; she keeps 87-99 % of her speed alone on the node-B and 88-95 % on the Spark, and nobody
waits for her whole answer. On the Spark each slot keeps its 204800 guaranteed tokens and may grow to 1M out of
memory that is free at that moment: a 500k conversation was read next to four 190k clients with all bytes unchanged,
and growth to 1M next to them was refused cleanly (about 0.9M fits there by the arithmetic). It is not free: a long
prompt's first token comes later when clients of its class are generating (16k on the Spark: 79 s instead of 46 s),
a new request waits for the ubatch in flight (6 s shallow, 17.5 s next to a 500k prompt, Juno included), and a
burst's memory comes out of the expert cache (a short prompt at 12.7 instead of 15.5 tok/s right after). Verdict:
sane and measured, but a trade and not a free win, so the owner decides.

## RDMA over Thunderbolt between the NUCs and the Spark (2026-11-09)

Idea: Hellas' `thunderbolt-ibverbs` (https://blog.hellas.ai/blog/thunderbolt-ibverbs/, May 2026) exposes USB4/Thunderbolt
ports as ibverbs devices: between two AMD Strix Halo boxes, ~7 us one-way 64-byte latency and ~48 Gb/s per direction
over four rails (IOMMU off), against ~65 us for soft-RoCE over thunderbolt-net. Do the same between the NUCs and the Spark.

Verdict: premise partly wrong, checked 2026-11-09:
- The Spark has no Thunderbolt or USB4: `/sys/bus/thunderbolt/devices` is empty and its USB-C ports are USB 3.2
  (roadmap 2c). A Thunderbolt cable cannot reach it, so this exact approach links NUC to NUC only.
- The NUCs do have Thunderbolt 4 (nuc3 shows two Thunderbolt domains and is already linked to `nas` over one). But the
  remote tier's traffic is Spark-to-NUC; NUC-to-NUC traffic is not on the critical path.
- The Spark's own RDMA path is its ConnectX-7 (RoCE, a few us), with a ConnectX NIC in a Thunderbolt enclosure on a NUC
  (roadmap 2c, "proper" option). No Mellanox PCI device shows today because the Spark powers the ConnectX-7 off while
  nothing is plugged into its cages (Haley, 2026-11-09).
- Payoff, from the ledger: the NUC tier adds +1.3-4 % at four to eight streams, and ~0.3-0.4 ms of each ~2 ms round trip
  is transport. A few-us link removes most of that slice, so more expert rows fit the window; worth a few percent of
  aggregate, more for models whose experts do not fit the Spark.
- The Hellas code is experimental (their words: largely AI-generated, sharp edges), tested on AMD USB4 hosts; the page
  links no repository. Intel Thunderbolt 4 controllers may behave differently.

Follow-up (Haley, 2026-11-09): use USB 3.2/4 directly between hosts. Checked the same day:
- The Spark's twelve USB buses are all xHCI host controllers (six at 20 Gb/s, USB 3.2 Gen 2x2) and it has no USB
  device controller (`/sys/class/udc` empty), so it cannot act as a USB gadget (e.g. an NCM network device) for a NUC.
  Two USB hosts cannot talk over a plain cable; something in between has to be the device.
- USB4/Thunderbolt host-to-host networking (`thunderbolt-net`, already running on nuc3: interfaces thunderbolt0/1)
  needs a USB4/Thunderbolt controller on both ends; the Spark has none.
- What works over the Spark's USB: (a) a host-to-host bridge cable (Prolific PL27A1 class, Linux `plusb`), 5 Gb/s
  signalling, USB bulk latency: no better than today's 2.5 GbE; (b) a USB 10GbE adapter on the Spark (Realtek RTL8159,
  USB 3.2 Gen 2x2, `r8152` driver) cabled directly to a 10GbE port on a NUC (Thunderbolt 10GbE adapter or a second
  RTL8159): ~4x the bandwidth of 2.5 GbE, latency about the same or slightly worse than PCIe Ethernet because of USB.
  Soft-RoCE on top gives the verbs API but not the latency (Hellas measured 28-65 us for RXE).
- So USB buys bandwidth (good for bulk: a NUC RAM byte tier, KV parking, model copies), not round-trip time, which is
  what the expert tier pays per layer. For round trips the ConnectX-7 with a ConnectX NIC on the NUC is the path.

Next: owner's call on hardware (USB 10GbE adapters for bandwidth, or a QSFP cable plus a ConnectX NIC in a Thunderbolt
enclosure for latency).

## The NUC-to-NUC Thunderbolt link, measured (2026-11-09)

Haley: "There should be a nuc to nuc link, test that out." It exists: nuc2 and nuc3 are cabled over Thunderbolt
(`thunderbolt-net`, nuc3 thunderbolt1 10.77.23.2/30 to nuc2 thunderbolt0 10.77.23.1, link 10 Gb/s x 2 lanes, MTU 65000),
and nuc3 is also cabled to nas-large (10.77.38.0/30). An OpenR mesh routes the nodes' LAN addresses over these links
(`ip route`: <nuc2-ip> via 10.77.23.1 dev thunderbolt1 proto openr), so NUC-to-NUC traffic already uses it. nuc2 has a
third link (thunderbolt1 10.77.28.1/30). The Spark is not on the mesh.

Measured with `linktest.py` (Python TCP, TCP_NODELAY; 20000 round trips after 2000 warm-up; 4 streams for 5 s), both
ends busy-polling to take CPU wake-up out (powersave governor on the NUCs):

| path | round trip 64 B p50 / p99 | round trip with a 6 KiB reply | throughput |
|---|---|---|---|
| nuc3 -> nuc2, Thunderbolt | 134 / 147 us | 148 us | 14.6 Gb/s |
| Spark -> nuc2, 2.5 GbE switched | 111 / 122 us | 122 us | 2.1-2.3 Gb/s |

(Blocking receive instead of busy-polling: Thunderbolt 190 us, LAN 110-150 us.) So the Thunderbolt link gives about
6x the bandwidth of the LAN with a slightly longer round trip: thunderbolt-net's own latency is ~130 us.

What it is good for: bulk between the NUCs (a NUC reading the other's RAM-resident expert records at up to ~1.8 GB/s,
model and KV copies, the two NUCs as one 128 GB pool for a model split by layers, where a token crosses the link once
per stage, not once per layer). Not for cutting the Spark's per-layer round trips: the Spark is not on it, and its
latency is no better than the LAN's.

