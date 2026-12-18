# f53s and f53q: GLM-5.3-Flash expert servers for the remote expert tier

**f53s is retired; `f53q` is the expert server.** f53q serves the same UD-Q2_K_XL records (IQ2_XS / IQ3_XXS / IQ4_XS,
all 42 Q2 expert layers, see "f53q UD-Q2_K_XL types" below) bit for bit, and is faster (8 pairs 1.57 ms
against 1.81 ms). `f53s.cpp` is removed; it stays in git history (last on main at bbea38d), and the
f53s sections below are kept as the history of the row kernels f53q builds on, with their evidence directories.

## f53s (window nd, retired)

`f53s.cpp` computes GLM-5.3-Flash routed expert rows on a remote box's CPU with the GB10's arithmetic, bit for bit, for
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
and an index of `gid offset` lines (gid = layer * 288 + expert); `mkown.py` writes both from the GPU host's store, and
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

On one box (box-b), p50 per pair, deployed `f53s4` (= `fast_row2`) against `fast_row3`, `f53s bench recs8-l5.bin`:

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

State (2026-11-10): on the production configuration (five batch-invariant slots) the tier is byte-exact
with patch 0067 (the engine sends magic `0x4E450000` in batch-invariant mode and the server then sums each row in the
one-warp MoE order) and adds +2.0-3.3 % at four clients and +3.3-3.5 % at five for about 50-60 W of box package power. It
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
type combination in both orders, fast and scalar rows alike. On box-b with the deployed cores, eight pairs take
239-285 us per pair (64-65 GB/s of records, near the box's streaming rate); one P-core 0.87-1.13 ms per pair.
Evidence and the full table: `docs/evidence/glm-windows-2026-10-30/nuc-q4/`.

## f53q prompt batches: one record, many tokens (2026-12-03)

For a prompt, one layer gives each remote expert tens of tokens (a 2048-token batch, 8 of 288 experts: about 57 per
expert on average). The single-token path re-reads and re-decodes the record for every token. The prompt-batch path
decodes each weight block once per 16 tokens, for 4 rows at a time, and then runs every token's integer dot and float
steps against it. Each token's row is bit-identical to the single-token row: the integer dot is exact, and the float
sequence of each (token, row) is the same statements in the same order. Only independent statements of other tokens and
rows are interleaved. Under batch-invariant decode the GPU host computes prompt tokens with the same one-warp MoE kernel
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

### Gates (box-b, `docs/evidence/glm-windows-2026-10-30/nuc-q4/multitok/`)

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

## f53q MMQ order: the GPU host's own prefill (2026-12-04)

Above `MMVQ_MAX_BATCH_SIZE` = 8 tokens a `MUL_MAT_ID` on the GB10 runs the MMQ tile kernels (`ggml_cuda_mul_mat_q`),
not the decode kernels whose order the prompt-batch path above reproduces, so a prompt batch the GPU host computes
itself sums each element in another order. The wire magic `0x4E470000` selects that order in `serve`, `F53_ORDER=mmq`
selects it in `benchmt`, and `checkmmq` compares it byte for byte with the GB10 (`check` and `bench` keep the decode
orders). Read from `ggml/src/ggml-cuda/mmq.cu`, `mmq.cuh`, `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `quantize.cu`
at the deployed fork commit, and pinned by the GB10 dumps of `flashrow_mmq.cpp` (below). The CUDA backend does not
fuse gate, up and GLU on this path: three `MUL_MAT_ID`s and the unary `swiglu_clamp` kernel.

**Kernel choice.** sm_121 has the Turing+ int8 MMA (`turing_mma_available`), and `blackwell_mma_available` sends
Q4_K/Q5_K/Q6_K to the Ampere config table (`mmq-config-ampere.cuh`): 256 threads, I = 128 rows per tile, K walked one
256-value superblock per step (`K_vram` = `MMQ_ITER_K`), stream-k on. The Q8_1 activations use the DS4 layout for
Q4_K/Q5_K and D4 for Q6_K.

**Tile width J** depends only on T, the launch's token count (`ne12`), not on any expert's count: the first J of 8,
16, 24, 32, 40, 48, 64, 80, 96, 112, 128 (the widths the table has for these types) that gives the fewest column
tiles `ceil(T / J)`. T = 9 and 16 give J = 16; T = 64 gives 64; T = 300 gives 112; T = 2048 gives 128.

**K split.** Tiles are numbered `((row tile * nch) + channel) * ntx + column tile`, with nch expert channels and ntx =
`ceil(T / J)` column tiles; empty tiles (an expert with fewer tokens) still take their place. If one block per tile
fills at least 90 % of the last wave on 48 SMs (`100 * ntiles / (48 * ceil(ntiles / 48)) >= 90`), every tile is one
block and every element is one piece over the whole K. Otherwise 48 blocks split the `ntiles * K_blocks` superblock
steps evenly (`b * total / 48`), a tile crossed by block boundaries is summed in pieces, the block that holds the
tile's end writes its piece to the output, and `mul_mat_q_stream_k_fixup` adds `fix` = +0 plus the earlier blocks'
pieces, nearest first. With the dumps' 8 channels: T = 9, 16, 64 split (128 gate/up tiles and 256 down tiles are 88 %
of three and six waves), T = 300 and 2048 do not. Evaluating the rule for every nch from 1 to 2^20 and every column
tile count of T <= 2048 (gate/up ntx x 16 x nch tiles, down ntx x 32 x nch): **K is split only for nch <= 16**
(37 shapes); every launch with 17 or more channels is tiled, so production launches (288 channels or thousands) sum
each element as one piece. Which nch and channel the kernel uses depends on the engine path (`ggml_cuda_mul_mat_q` at
the deployed fork commit): the prefill bank (`ids` from `moe_cache.prefill_map-*`) sets nch to the map's length and
numbers tiles by map index, while the landing slot only picks the weights; above 1024 slots without the bank, the
compacted list of used experts (nch = their count, z = position in the list; under CUDA graph capture every slot);
otherwise src0's ne[2]. The engine sends the values its launch used. Which pieces a row gets depends on (T, nch,
channel, row tile, column tile = the token's rank in its expert / J), never on input values; `mmq_plan` computes them.

**Activations** (`quantize_mmq_q8_1`, per 32 values, fast-math division as `x * MUFU.RCP(y)`): `d_inv = 127 *
rcp(amax)`, `q = roundf(x * d_inv)`, `d = rcp(d_inv)`. DS4 stores `half(d)` and `half(sum)`, where sum is lane 0's
view of four-value sums `((x0 + x1) + x2) + x3` and a 4/2/1 butterfly: `((S0 + S4) + (S2 + S6)) + ((S1 + S5) + (S3 +
S7))`. D4 stores d as a float.

**Weights.** Q4_K/Q5_K tile loads compute, per sub-block of 32, the half2 products `dmx = half(d * sc)` and `dmy =
half(-dmin * m)`, each rounded to half. Q6_K keeps the int8 scales and d (half, read as float).

**Per element**, from sum = +0, per superblock of the piece, in order (integer dots are exact; `float()` is RN):

- Q4_K / Q5_K, per sub-block s = 0..7: `sum = fma(dmx_s * d8_s, float(dot32_s), sum); sum = fma(dmy_s, s8_s, sum)`
  (two `vec_dot_q8_1_q8_1_mma` calls per superblock, four MMA k-steps each).
- Q6_K, per half h = 0, 1 (one `vec_dot_q6_K_q8_1_mma` call each): `tmp = +0`; per sub-block s = 4h..4h+3:
  `tmp = fma(float(dot16a * sc_2s + dot16b * sc_2s+1), d_s, tmp)`; then `sum = fma(tmp, d6, sum)`.

**SwiGLU** between gate/up and down is the unary kernel: `g = min(g, 10)`, `u = clamp(u, -10, 10)`, `h = (g *
rcp(1 + ex2(g * -log2 e))) * u` (no fused bias placeholders).

**CPU rows.** Lanes are 8 tokens of one record, so every lane is one element's chain and nothing is reduced across
lanes: per (row, sub-block) the weight's eight 4-byte groups are broadcast and one `vpdpbusd` per group against the
8 tokens' transposed activations gives the 8 exact dots (Q6_K uses the raw 6-bit value and subtracts `32 * sum(q)` per
16 values). Each piece is computed from +0 and combined as the fixup does. Rows run unchecked, then the MXCSR/denormal
check of `row_task` decides; the redo path (and `F53_ROW=ref`, `F53_ROW=clean`) is a scalar reference written per
element as above.

### Wire format: prompt batch in the MMQ order (magic 0x4E470000)

As 0x4E460000 with two more header words and two more words per pair:

| offset | type | field |
|---|---|---|
| 0 | int32 | `0x4E470000` exactly |
| 4 | int32 | `npairs`, 1..16384 |
| 8 | int32 | `ntok`, 1..2048 (inputs in this request) |
| 12 | int32 | `seq` |
| 16 | int32 | `layer` (informational) |
| 20 | int32 | `T`: the token count of the launch the rows must match (`ne12`), 1..2^20 |
| 24 | int32 | `nch`: the launch's expert channel count (the grid's z extent, see above), 1..2^20 |
| 28 | int32 | 0 |
| 32 | int32 x 4 x npairs | `(gid, tok, z, rank)`: z = the expert's channel in that launch, 0..nch-1; rank = the token's 0-based position among the expert's tokens in token order, 0..T-1 (the server takes the column tile rank / J from its own J rule) |
| 32 + 16 npairs | f32 x 4096 x ntok | inputs, token-major |

Reply, grouping and NaN rows as 0x4E460000 (a pair whose z or rank is out of range also gets a NaN row). A header
whose launch the GPU itself could not run (100 x the down matrix's tiles above 2^31 - 1, the kernel's int, or tiles
times K blocks at 2^30 or more, its assert) drops the connection. With 17 or more channels the launch is tiled and z
and rank do not change any row; they are carried so that the small launches are exact too.

### Gates (box-b, `docs/evidence/glm-windows-2026-10-30/nuc-q4/mmq/`)

GB10 reference: `flashrow_mmq.cpp` (8 records each of layers 5, 11, 12, T in {9, 16, 64, 300, 2048}, K in {2, 3, 4, 8},
deterministic run to run), 18 dumps on box-b in `~/f53q/mmq/` (MD5SUMS). `f53q checkmmq <recs8> <gate_type>
<down_type> <dump>` runs each case's sampled tokens through the multi-token path in the MMQ order (T from the dump, 8
channels, z = record index) and compares every byte.

- `checkmmq`, AVX2/VNNI rows: **0 differing bytes in all 18 dumps**, 6,354 rows (per layer: T = 9, 16, 64, which
  split K, 54 + 144 + 384 rows; T = 300 and 2048, tiled, 768 + 256 + 512 rows); also 0 with the scalar reference rows
  (`F53_ROW=ref`, all 18) and with the forced redo build on the T = 64 dumps (`nuc2-mmq.log`).
- The decode orders are untouched: `f53q check` against the decode-width GB10 rows still 0 of 320 rows for all three
  type mixes, both orders, fast and scalar rows; `checkmt` 0 differing bytes in 3 x 5,862 rows.
- Wire (`nuc2-mmq-wire.sh`, `mmqclient.py`): `f53q serve` with the 24 records; every dump replayed as 0x4E470000
  requests (48 requests, 6,354 pairs plus one gid the box does not hold per request): every row equals the GB10's, the
  extra rows are NaN.

### Bench (`F53_ORDER=mmq f53q benchmt`, deployed cores 0-2, 5-13)

8 records, each with the same T tokens, one request, 8 channels (T = 8 to 64 split K, so each split tile is two
pieces); against the one-warp MoE order of the prompt-batch path above, same run (`nuc2-mmq-bench.log`):

| types | T = 8 per record | T = 32 | T = 64 | tokens/s/record at T = 64 |
|---|---|---|---|---|
| Q4_K/Q4_K/Q5_K | 868 -> 604 us | 2.85 -> 1.91 ms | 5.24 -> 3.66 ms | 12,216 -> 17,478 |
| Q5_K/Q5_K/Q6_K | 924 -> 650 us | 3.11 -> 2.06 ms | 5.76 -> 4.00 ms | 11,117 -> 16,000 |
| Q4_K/Q4_K/Q6_K | 902 -> 613 us | 3.18 -> 2.12 ms | 5.81 -> 4.04 ms | 11,015 -> 15,833 |

The MMQ order is the cheaper one to reproduce: each element is one chain of exact sub-block dots, so lanes can be
tokens and no horizontal reduction or butterfly is emulated. At T = 1 it is about twice as slow as the MoE order
(one token fills one of eight lanes); the GB10 never takes MMQ below 9 tokens.

Open on the engine side: the GPU host does not send 0x4E470000 yet. To use it, it sends the ubatch's token count as T,
its launch's channel count as nch, the expert's channel as z and each token's rank, and computes the remote experts' rows
for the same launch it would have run.

## f53q KT trellis types: IQ3_KT and IQ4_KT (2026-12-13)

`f53q.cpp` and `mkown_q4.py` now also serve the `IQ3_KT` (`154`) and `IQ4_KT` (`155`) trellis weight types used by the
Pass A weight compiler (`docs/WEIGHT_COMPILER.md`): `UD-IQ3_KT` (`154/154`, `9,863,168` B/record), `UD-IQ3_4_KT`
(`154/155`, `10,780,672` B/record), and `UD-IQ4_KT` (`155/155`, `12,615,680` B/record).

- **Shared C decoder (`tools/glm53/kt_trellis.h`):** Self-contained plain C99 / C++17 / CUDA header implementing the
  procedural `0xCBAC1FED` 32-bit LCG unpack and exact 32-weight scaled `int32` dot (`I = sumi * ls` for `IQ3_KT` with
  per-row `1.01f` factor; `I = sumi * (ls - 64)` for `IQ4_KT`). Unlike K-quants, each KT row carries a 4-byte `fp32`
  row scale followed by contiguous `256`-weight superblocks (`100` B for `154`, `128` B for `155`).
- **AVX2 & AVX-VNNI row kernels (`f53q.cpp`):** Vectorizes 8 lanes of the `0xCBAC1FED` LCG in parallel (`_mm256_mullo_epi32`)
  across single-token (`4-warp` `0x4E440000` and `1-warp MoE` `0x4E450000`), multi-token decode-once (`0x4E460000`),
  and MMQ (`0x4E470000`) paths, with a pure-AVX2 fallback when `-mavxvnni` is not enabled.
- **CUDA exactness harness (`kt_cuda_harness.cu`):** Compiles `../kt_trellis.h` inside `__device__` kernels under
  `--ftz=true --prec-div=true --prec-sqrt=true`, reproducing the exact 8-virtual-thread MMVQ (`4-warp` and `1-warp`)
  and MMQ stream-k reduction trees.

### Gates & measurements (real `blk.5` `UD-IQ3_4_KT-imat` and `UD-IQ3_KT-imat` slices, 8 experts)

- **CUDA vs x86 (`kt_cuda_harness rowdigest` vs `test_kt rowdigest`, both pure-AVX2 and AVX-VNNI):** exact 64-bit
  output digest match across all `8` experts' `gate`/`up`/`down` rows in `4-warp`, `1-warp MoE`, and `MMQ` (`154/155`
  `0xa57a108700986898`, `154/154` `0x98f066b8a4b2967d`, `0` differing values), plus `0` differing values in
  `kt_cuda_harness selftest`.
- **Offline CI (`tools/glm53/flash/test_kt.sh`, wired into `.github/workflows/g53cs-test.yml`):** strict C99 header
  compile, Gate A invariants, Gate B AVX2/AVX-VNNI/`-DF53_FORCE_REDO` row exactness vs scalar ref (including subnormal
  and NaN redo triggers), and Gate C full 3-matrix `Pool` exactness with `0` steady-state allocations.
- **Real `F53_MUFU` `f53q` checks:** `check` (`4-warp` & `1-warp`, `128` rows each) `0` differing values; `checkmt`
  (`T in {2, 7, 16, 57, 64, 150}`, both orders) `0` differing bytes across `5,862` rows each for `154/155` and `154/154`.
- **`154/155` decode-once speedup (`bench` / `benchmt` on 12 AVX-VNNI threads):** `bench moe k=8 ntok=1` `1,196 us/pair`
  (`9.02 GB/s`); `benchmt` at `T = 64` reaches `4,408 tokens/s/record` (`6.25x` speedup over single-token) in MoE order
  and `5,657 tokens/s/record` (`8.16x` speedup) in MMQ order.

## f53q UD-Q2_K_XL types: IQ2_XS, IQ3_XXS and IQ4_XS (2026-12-18)

`f53q.cpp` now serves every routed-expert layer of GLM-5.3-Flash UD-Q2_K_XL that the engine can send, in one server
with the typed index (the retired f53s covered only the 39 regular layers and has no type column):

| layers | gate / up | down | record |
|---|---|---|---|
| 3-10, 13-43 | IQ2_XS (17) | IQ3_XXS (18) | 8,060,928 B |
| 11 | IQ3_XXS (18) | IQ4_XS (23) | 10,878,976 B |
| 12, 44 | IQ2_XS (17) | IQ4_XS (23) | 9,306,112 B |

Layer 45 is the MTP layer (Q2_K / Q3_K); production runs no MTP and the routing trace never selects it, so it is not
served. `mkown_q4.py` writes Q2 sets (it skips layer 45), and weight-link's `supports_f53q_record` accepts the three
pairs.

- **Rows.** `vec_dot_iq2_xs_q8_1`, `vec_dot_iq3_xxs_q8_1` and `vec_dot_iq4_xs_q8_1` have 8 virtual threads per
  256-value block (slot j = sub-block j), the same thread loop and reduction as the KT types, in both the four-warp and
  the one-warp MoE order. Per block the 8 sub-blocks are unpacked to unsigned bytes `w + 128` (grid rows with the
  ksigns signs, from GFNI `gf2p8affineqb` when built in, else the `ksigns64` table; IQ4_XS through `pshufb` of
  `kvalues_iq4nl`), one `vpdpbusd` per sub-block meets the activations as they are, and `128 * sum(y)` comes off per
  16-value half: the integer half sums are the vec_dot's, so the activation value `-128` needs no special path. The
  scale formulas are the vec_dot's in integers (C truncating division); the float part is `d = half(d) * d8`,
  `tmp = fma(d, sumi, tmp)`. The scalar reference is `g53exact::dot` per CUDA vec_dot call. The decode-once
  multi-token rows (`0x4E460000` prompt batches) unpack each block once per 16 tokens and 4 rows. There is no MMQ
  order for these types: an MMQ-order prompt batch (`0x4E470000`) gets NaN rows for IQ pairs, and the engine sends
  that order only for K-quant experts.
- **GPU reference.** `flashrow.cpp` (this directory) is `flashrow_q4.cpp` for any type pair, plus a `synth` mode:
  synthetic records and activations whose quantisation is exact (each 32-value block's amax is `127 * 2^k`, so
  `quantize_q8_1` gives `d = 2^k` without a MUFU table), each matrix its own MUL_MAT_ID, FNV-1a digests of every
  gate, up and down row. `test_kt` Gate E recomputes those digests offline with the same generator (`synth_rows.h`),
  so CI checks the IQ rows against the GB10 on every push.

### Gates (evidence: `docs/evidence/glm-windows-2026-10-30/f53q-q2/`)

- **CI (`test_kt.sh`, Gate E):** the GB10 digests from fork `189831ec` (one-warp MoE order under
  `GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1`, T = 1 and 4; four-warp order T = 1 and 4) for all three type
  pairs, fast and cleaned rows, in three builds: AVX2 (the `ksigns64` table), AVX2 + GFNI (the `gf2p8affineqb` sign
  masks; runs on any runner with GFNI) and AVX-VNNI + GFNI (the production build); Gate B scalar reference against the SIMD rows (single-token and
  multi-token, `-128` activations included) and Gate C pool exactness with 0 allocations, for the IQ types too.
- **Real records (8 experts of layers 5, 11, 12 and 44 from the production store, GB10 `flashrow` dumps; `check.log`):**
  `f53q check`, 0 of 320 rows differ in every file: one-warp MoE order T = 1 (40 cases) and T = 4, four-warp order
  T = 4, scalar reference rows and always-cleaned rows. `checkmt` (multi-token against single-token, both orders):
  0 differing bytes of 5,862 rows per type pair.
- **Over the wire (`wire_q2.py` against `f53q serve`, `wire.log`):** 2,560 single-token rows (magic `0x4E450000`) and
  2,560 prompt-batch rows (`0x4E460000`) of the four layers' dumps, 0 differ from the GB10; 160 MMQ-order rows all NaN.

### Bench (one box, 12 cpus `F53_CPUS=0-11`, MoE order, `bench.log`)

| records | single token, k = 8, per pair | k = 1 | T = 8 per record | T = 64 per record | tokens/s/record at T = 64 |
|---|---|---|---|---|---|
| IQ2_XS / IQ3_XXS (8.06 MB) | 197 us (41 GB/s) | 176 us | 811 us | 5.39 ms | 11,878 (2.35x) |
| IQ3_XXS / IQ4_XS (10.88 MB) | 202 us (54 GB/s) | 181 us | 766 us | 5.25 ms | 12,181 (2.45x) |
| IQ2_XS / IQ4_XS (9.31 MB) | 188 us (50 GB/s) | 162 us | 783 us | 5.53 ms | 11,565 (2.15x) |
| Q4_K / Q5_K (15.20 MB), same binary and run | 204 us (74 GB/s) | 138 us | 720 us | 5.06 ms | 12,660 (2.59x) |

A Q2 pair costs about what a Q4 pair does: the Q4 rows stream at the box's memory rate, the IQ rows are compute-bound
(grid lookups and the unpack), at half the bytes. On the regular layers f53q is faster than f53s's `fast_row3`, same
cpus and run (`f53s-vs-f53q.log`): 8 pairs 1.57 ms against 1.81 ms, one pair 176 us against 179-215 us. f53q
therefore replaces f53s for the Q2 model too.

## f53place: ranked placement and bundles for any number of boxes (2026-12-18)

`f53place.py` replaces the hand-run per-layer rank scripts. One TOML config names the model (GGUF shards, or a K3XS
store with its `.json`), one or more routing CSVs (`trace_hist_resync.py --csv`), the host bank size and the boxes,
each with a byte budget, the server it runs (`server = "f53q"`, the default, or `"f53s"`) and the
`(gate/up type, down type)` pairs it takes. A box with no `combos` takes what its server serves today: f53q
`12|13 / 13|14` and `154|155 / 154|155`; f53s `17/18`, Flash's 39 regular UD-Q2_K_XL layers (gate/up IQ2_XS, down
IQ3_XXS, 8,060,928-byte records, see the top of this file). An f53s box only takes `17/18` records of that size, and
its `.idx` is f53s's two-column `gid offset` (f53s reads two columns; given f53q's four it would misparse them).
For UD-Q2_K_XL, then, the f53s boxes cover every layer but 11, 12 and 44:

```toml
[model]
gguf = ["model-00001-of-00004.gguf", "model-00002-of-00004.gguf", "model-00003-of-00004.gguf", "model-00004-of-00004.gguf"]
routing = ["routing.csv"]
rank = "decode"            # or "decode+prompt"

[bank]
mib = 45000                # --moe-cache-mib
align_mib = 2              # THP bank slot alignment
overlap_mib = 22500        # boxes also take the bank's coldest experts, up to this much

[[box]]
name = "box-a"
budget_gib = 49.3
server = "f53s"            # combos default to [[17, 18]]
[[box]]
name = "box-b"
budget_gib = 50.0
server = "f53s"
```

An f53q box may list the Q2 pairs (`combos = [[17, 18], [18, 23], [17, 23]]`) to see a plan for them; `plan` then
says f53q does not serve them, that f53s serves `17/18` today, and that no server takes `18/23` or `17/23` yet.

```sh
f53place.py coverage cfg.toml 78000 45000          # decode share of a bank of each size, no boxes
f53place.py plan     cfg.toml out                  # bank.set, <box>.set, <box>.idx, plan.json
f53place.py bundle   cfg.toml out box-a [--stdout] [--max-mbps 300] [--require-direct]   # <box>.bin + .bin.sha256
```

- **Bank model.** The fork's expert store groups layers by record layout, gives each group the share of the budget its
  expert bytes are of the total (every routed expert layer, so also layers no box takes and layers outside a
  `layers = [...]` subset in `[model]`; coverage is over those layers too), and fits `n` slots with `pad(stride * (n + 1), 2 MiB) <= share`. `f53place` does the
  same sums (a unit test reproduces the logged 8,912 / 421 / 204 slots of a 78,000 MiB UD-Q2_K_XL bank) and predicts
  the decaying-LFU bank as each group's most selected experts.
- **Box sets are disjoint.** Experts outside the predicted bank go first, hottest (decode selections per record byte)
  first, each to the eligible box with room whose selections per budget byte are lowest, so load follows budget; then
  up to `overlap_mib` of the bank's least selected experts. The memory valve releases each group's least recently
  used slots down to a floor share of its slots, so the overlap is split the same way: each group gives up its least
  selected bank experts in proportion to its share of the bank's record bytes. With `overlap_mib` at the valve's
  floor share the count per group matches the valve; which experts it drops follows recency, not counts, so the
  members are an approximation. Experts no box can take stay on the host's NVMe. A box of any size is one more
  `[[box]]`. Layers whose gate and up types differ are not placed, with a message (an `.idx` line has one gate/up
  type), but count in the bank model; a layer of a type this tool cannot size is reported and left out of both.
- **Records** are gate|up|down raw GGUF block bytes, in assignment order (the hottest come first, so they are the ones
  mlock covers if the limit is short); index lines are f53q's `gid offset gate_type down_type` or f53s's
  `gid offset`. `bundle` reads with
  O_DIRECT where the filesystem allows, so building a bundle on the serving host leaves its page cache alone; when it
  cannot (open or read fails) it says so on stderr and reads buffered, or stops with `--require-direct`. `--stdout`
  streams the bundle to the box without a local copy. The whole `.idx` is checked against the model before a byte
  is written. GGUF slices are byte-identical to the K3XS store's records
  (checked on 20 records of every UD-Q2_K_XL layer type).
- **Tests:** `python3 tools/glm53/flash/test_f53place.py` (synthetic GGUF and K3XS models, three boxes, default and
  target combos, f53s boxes and their two-column `.idx`, gate/up mismatch, an unsized type, the bank model over
  layers that are not placed, per-group overlap, bad `.idx`, `--stdout` and `--max-mbps`, the O_DIRECT read path
  and its fallback with a mocked `preadv`).

UD-Q2_K_XL against the production routing trace (3,002,496 decode selections, layers 3-44), two boxes of 49.3 and
50.0 GiB, `overlap_mib = 22500` (the valve floor is half the slots). The figures are in-sample: the same trace ranks
the experts and scores the placement, so traffic that drifts from it will do somewhat worse:

| host bank | bank | box-a | box-b | host NVMe | NVMe if one box is down |
|---|---|---|---|---|---|
| 78,000 MiB, no boxes | 97.76 % | | | 2.24 % | |
| 74,000 MiB, no boxes | 96.73 % | | | 3.27 % | |
| 45,000 MiB, no boxes | 81.57 % | | | 18.43 % | |
| 45,000 MiB, two boxes | 81.57 % | 9.15 % | 9.28 % | 0.00 % | 9.15-9.28 % |

Each box holds 36.2 GiB (about 3,300 experts outside the bank and 1,440 of the bank's coldest). These figures are
for boxes that take all three gate/up/down combinations: `17/17/18` (39 layers), `18/18/23` (layer 11) and
`17/17/23` (layers 12, 44). f53s serves `17/17/18` today, so f53s boxes can serve 39 of the 42 layers now; their
plan leaves layers 11, 12 and 44 with the host (bank or NVMe), and their figures differ slightly from the table.
No server takes the IQ4_XS-down layers yet: they need f53s or f53q kernels for them (the GB10 takes its small-K
path there) with digests proving them bit-identical to CUDA mmvq. f53q serves none of the Q2 pairs.
