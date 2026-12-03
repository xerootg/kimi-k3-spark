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
