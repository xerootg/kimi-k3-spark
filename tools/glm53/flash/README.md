# f53s: GLM-5.3-Flash expert server for the NUCs (window nd)

`f53s.cpp` computes GLM-5.3-Flash routed expert rows on a NUC's CPU with the GB10's arithmetic, bit for bit, for
the batched remote expert tier (`LLAMA_EXPERT_STORE_REMOTE_COLS=1`, see docs/experiments.md "NUC distribution,
batched across streams"). It covers Flash's 39 regular expert layers (gate/up IQ2_XS 4096x2048, down IQ3_XXS
2048x4096, SwiGLU clamped at 10); layers 11, 12 and 44 (IQ4_XS down: the GB10 takes its small-K path) and the MTP
layer are not served.

Build (static, AVX2 + AVX-VNNI + GFNI, from the checkout root; `-ffp-contract=off` is part of the exactness, and
`-fno-tree-loop-distribute-patterns` keeps the accumulator zeroing from becoming a `rep stos` per row, which costs
the E-cores about 6 %):

```sh
g++ -O3 -std=c++17 -pthread -static -march=x86-64-v3 -mavxvnni -mgfni -fno-tree-loop-distribute-patterns \
    -ffp-contract=off -fno-fast-math -Itools/bitexact tools/glm53/flash/f53s.cpp -o f53s
```

Check against the GPU: `flashrow.cpp` (docs/evidence/glm-windows-2026-10-30/nuc-batched/) runs the production ggml
CUDA kernels on 8 records and random inputs and writes the rows; `f53s check recs8.bin flashrow.bin` compares every
row bit for bit (`F53_MUFU` names the verified GB10 rcp/ex2p/ex2n tables). `ndclient.py` replays the same cases
over the wire against a running server.

Serve: `f53s serve <records.bin> <records.idx> <port>` with the box's records (gate|up|down, 8,060,928 bytes each)
and an index of `gid offset` lines (gid = layer * 288 + expert); `mkown.py` writes both from the Spark's store, and
the engine's `LLAMA_EXPERT_STORE_REMOTE_SET` file. Env: `F53_MUFU` (required), `F53_CPUS` (the caller takes the
first, workers the rest), `F53_SPIN_US` (idle spin before futex sleep). The tables are read into locked anonymous
memory (a file mapping is page cache, which loading 30 GB of records evicts, and the first requests then take major
faults); the records are read with the page cache dropped behind and locked as far as RLIMIT_MEMLOCK allows. The
request path allocates nothing; the log reports page faults since start and compute time per pair.

Row kernel: `fast_row3` (default, 2026-12-02) keeps `fast_row2`'s float part statement for statement and computes
each block's integer sums another way (integers: the same bits): the signs go onto the activations (no xor 128,
no `128*sum(y)` corrections), the sign masks come from one GFNI `gf2p8affineqb` per 32 values instead of four
`ksigns64` loads, the chunks are transposed so one unaligned load gives four chunks' sign bytes and two `hadd`s
per block replace the six-`hadd` tree, and the grid rows are scalar loads put together with inserts. `F53_ROW=2`
selects `fast_row2` (one transposed `hadd` tree per block instead of sixteen horizontal sums), `F53_ROW=1` the
original `fast_row`. Evidence: `docs/evidence/glm-windows-2026-10-30/nuc-batched/f53s-fast/`.

On nuc2, p50 per pair, deployed `f53s4` (= `fast_row2`) against `fast_row3`, `f53s bench recs8-l5.bin`:

| CPUs | 1 pair | 8 pairs (per pair) |
|---|---|---|
| one P-core (cpu 0) | 1.83 ms -> 1.43 ms | |
| P-cores 0-3 | 485 us -> 375 us | 603 us -> 504 us |
| deployed list (0-2, 5-13) | 340 us -> 291 us | 336 us -> 285 us |

Instructions per pair (one P-core): 34.0 M -> 27.8 M. Per row on one core (`rowbench.cpp`, ns, IQ2_XS / IQ3_XXS):
P-core 254 -> 177 / 203 -> 129, E-core 439 -> 352 / 251 -> 212, LP E-core 1003 -> 817 / 588 -> 485. The float
part alone (the clean/FMA sequence per block plus `reduce_groups`, which must not change) costs 54 / 38 ns on a
P-core and 153 / 99 ns on an E-core, so it is now about a third of a P-core row and over 40 % of an E-core row. The
rest of a pair (MUFU SwiGLU, quantisation, the pool) is about 10 % on one core. AVX2 gathers lose on this CPU (about
one element per cycle on the P-cores, three to four times slower on the E-cores), and a 512 KiB table of signed
IQ2_XS rows lands in L2 and is slower than the GFNI signs.

State (window nuc5, 2026-11-10): on the production configuration (five batch-invariant slots) the tier is byte-exact
with patch 0067 (the engine sends magic `0x4E450000` in batch-invariant mode and the server then sums each row in the
one-warp MoE order) and adds +2.0-3.3 % at four clients and +3.3-3.5 % at five for about 50-60 W of NUC package power. It
stays off in production; see docs/experiments.md "NUC expert tier on five batch-invariant slots". The column split
the tier is built on (`LLAMA_EXPERT_STORE_SPLIT_COLS=1`, from three columns) is in production without the boxes
since 2026-11-10 (argo-things #176). The evidence
directory `docs/evidence/glm-windows-2026-10-30/nuc5/` has the server start script (`nucserve5.sh`) and the legs.

## f53q: the UD-Q4_K_XL expert types (2026-12-03)

`f53q.cpp` is the same server for GLM-5.3-Flash UD-Q4_K_XL, whose expert layers mix three type combinations: gate/up
Q4_K with down Q5_K (layers 3-10, 13-43, 45), gate/up Q5_K with down Q6_K (layer 11), gate/up Q4_K with down Q6_K
(layers 12, 44). All 43 expert layers are covered (0-2 are dense, the GGUF has no MTP layer). Rows follow
`vec_dot_q4_K_q8_1` / `vec_dot_q5_K_q8_1` / `vec_dot_q6_K_q8_1` (16 virtual threads per block) in the four-warp
and the one-warp MoE order, with the float sequence of tools/exacttp/SPEC-q5k.md; `F53_ROW=ref` runs a scalar
reference that writes every CUDA vec_dot call out. The fast rows skip the per-op `clean()` and check afterwards,
from the MXCSR flags and the row values, that every clean would have been the identity, redoing the task with the
cleans otherwise (`F53_ROW=clean` always cleans). Wire protocol, pool, SwiGLU and env are f53s's; records are
gate|up|down with the layer's sizes (15,204,352 / 18,415,616 / 16,318,464 bytes), and the index lines carry the
types: `gid offset gate_type down_type` (ggml numbers 12 Q4_K, 13 Q5_K, 14 Q6_K), written by `mkown_q4.py` from the
K3XS store. Build as f53s (same flags), then:

```sh
f53q check <recs8.bin> <gate_type> <down_type> <flashrow_q4.bin>
f53q bench <recs8.bin> <gate_type> <down_type> <k> <ntok> <reps>
f53q serve <records.bin> <records.idx> <port>
```

Against the GB10 (`flashrow_q4.cpp`, 8 records each of layers 5, 11, 12, T = 4): 0 of 320 rows differ for every
type combination in both orders, fast and scalar rows alike. On nuc2 with the deployed cores, eight pairs take
239-285 us per pair (64-65 GB/s of records, near the box's streaming rate); one P-core 0.87-1.13 ms per pair.
Evidence and the full table: `docs/evidence/glm-windows-2026-10-30/nuc-q4/`.

## f53q prompt batches: one record, many tokens (2026-12-03)

For a prompt, one layer gives each NUC expert tens of tokens (a 2048-token batch, 8 of 288 experts: about 57 per
expert on average). The single-token path re-reads and re-decodes the record for every token. The prompt-batch path
decodes each weight block once per 16 tokens, for 4 rows at a time, and then runs every token's integer dot and float
steps against it. Each token's row is bit-identical to the single-token row: the integer dot is exact, and the float
sequence of each (token, row) is the same statements in the same order. Only independent statements of other tokens and
rows are interleaved. Under batch-invariant decode the Spark computes prompt tokens with the same one-warp MoE kernel
order as decode tokens, so "equal to the single-token row" is the exactness target.

### Wire format: prompt batch (magic 0x4E460000)

Little endian, on the same connection as the old requests (the server reads the first 16 bytes and dispatches on
the magic word).

Request:

| offset | type | field |
|---|---|---|
| 0 | int32 | `0x4E460000` exactly (no count in the low half) |
| 4 | int32 | `npairs`, 1..16384 |
| 8 | int32 | `ntok`, 1..2048 |
| 12 | int32 | `seq` (not interpreted) |
| 16 | int32 | `layer` (informational; the gid carries the layer) |
| 20 | int32 | 0 (reserved) |
| 24 | int32 x 2 x npairs | pairs `(gid, tok)`: gid = layer * 288 + expert, tok = 0..ntok-1 indexes this request's inputs |
| 24 + 8 npairs | f32 x 4096 x ntok | inputs, token-major |

Reply: `npairs` rows of 4096 f32 in pair order, no header (npairs * 16384 bytes). Rows are sent progressively: each
run of consecutive pairs with the same gid is written as soon as it is computed, so the receiver can count arrived
rows. A pair whose gid the box does not hold, or whose tok is out of range, gets a NaN row (sent in its place).

Semantics:

- Row order: the one-warp MoE kernel's (as 0x4E450000). There is no four-warp prompt batch.
- The engine sends pairs grouped by gid (all tokens of an expert consecutive), gids ascending. The server relies on
  that for the decode-once path: each run of consecutive same-gid pairs is one group sequence (16 tokens per decode).
  Pairs that are not grouped still give the right rows, in shorter runs (down to one pair each, which take the
  single-token kernel): slower, not different.
- A gid may appear in several runs and a (gid, tok) more than once; each pair gets its row.
- Every token any pair uses is quantised once per request.
- A header outside the limits, a low half that is not zero, or an unknown magic drops the connection (as for the old
  requests). The old magics 0x4E440000 / 0x4E450000 keep their fixed `int32[4 + 2*32]` header.
- Memory: the server grows its input, pair and reply buffers to the largest request seen (at the limits about 32 MB
  of inputs, 128 KB of pairs, 256 MB of rows, plus 36 MB of per-token state) and keeps them.

### Gates (nuc2, `docs/evidence/glm-windows-2026-10-30/nuc-q4/multitok/`)

- `f53q check` against the GB10 rows: still 0 of 320 rows differ for all three type mixes, both orders, fast and
  scalar rows (`nuc2-mt.log`).
- `f53q checkmt`: random inputs for T tokens, each routed to a random subset of the 8 records, pairs grouped by
  record (half the cases) or shuffled (the other half); the multi-token rows against the single-token rows, every
  byte. T in {2, 7, 16, 57, 64, 150} (150 also crosses the group boundaries), both orders, all three type mixes:
  0 differing bytes in 34,725 rows. Also 0 with the cleans after every op (`F53_ROW=clean`) and with the forced
  redo path (`-DF53_FORCE_REDO`).
- Wire (`nuc2-wire.sh`, `mtclient.py`): `f53q serve` with the 24 records of layers 5, 11 and 12; 200-token prompt
  batches, grouped, shuffled and with a gid the box does not hold; every row equals the old single-pair request's row,
  the NaN rows are NaN, and the first rows arrive well before the last.

### Bench (`f53q benchmt`, deployed cores 0-2, 5-13, MoE order)

8 records (122-147 MB, read from DRAM), each with the same T tokens, one request. Speed-up = T times the
single-token path's time per pair over the multi-token time per record. From `nuc2-benchmt.log` (box idle for 60 s
first; the run in `nuc2-mt.log`, right after the checks, is 0-12 % slower):

| types | single-token, per pair | T = 1 | T = 8 | T = 32 | T = 57 | T = 64 |
|---|---|---|---|---|---|---|
| Q4_K/Q4_K/Q5_K (15.2 MB) | 241 us | 285 us, 0.85x | 875 us, 2.20x | 2.84 ms, 2.71x | 4.75 ms, 2.89x | 5.23 ms, 2.95x |
| Q5_K/Q5_K/Q6_K (18.4 MB) | 278 us | 280 us, 0.99x | 947 us, 2.35x | 3.08 ms, 2.89x | 5.28 ms, 3.00x | 5.94 ms, 2.99x |
| Q4_K/Q4_K/Q6_K (16.3 MB) | 248 us | 267 us, 0.93x | 920 us, 2.15x | 3.04 ms, 2.61x | 5.42 ms, 2.60x | 6.10 ms, 2.60x |

That is about 12,000 tokens per second per Q4_K/Q5_K record at T = 57-64 (against about 4,100 one token at a time),
with records read at only 3 GB/s: the path is now compute-bound, no longer memory-bound. At T = 1 the request
overhead (quantisation and three pool phases per record) costs up to 15 %; the engine's decode traffic keeps the old
magics.

Where the time goes (one P-core, perf): about 30 cycles per (token, block, row). The weight decode is gone from the
token loop, and what is left is the float sequence and the integer dot that must run per token: 2 `vpdpbusd`, the
scale `vpmaddwd` and convert, two FMA chains, and the `d * sd - dmin * sm` and accumulator steps. That is about 34
multiply-port operations per (token, block, row). Two exact reductions are in: `d8 * sum(y)` is precomputed per token
(an 11-bit half times an integer of at most 1016 is exact in float, so `fma(d8, float(sum * min), acc)` equals
`fma(d8 * sum, min, acc)` bit for bit), and SwiGLU's EX2/RCP table lookups are prefetched for the group before they are
used (they were a fifth of a task as serial DRAM misses). The tables and records are now allocated with transparent
huge pages (this also applies to the single-token path, which the GB10 check covers). Q6_K's down rows (3 of 43
layers) keep the simpler token loop. Tile sizes are build options (`-DF53_MT_R=4 -DF53_MT_TQ=16`, the best of R in
{1, 2, 4, 8} x TQ in {8, 16, 32}).
