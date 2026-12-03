# f53q: exact NUC expert rows for GLM-5.3-Flash UD-Q4_K_XL (2026-12-03)

`tools/glm53/flash/f53q.cpp` computes the routed expert rows of the Q4 model on a NUC CPU with the GB10's
arithmetic, in both row orders. This directory is the evidence: GPU reference rows, the checks against them, and the
benches on nuc2.

## Expert layers of UD-Q4_K_XL (GGUF tensor table, `gguf_local.py`)

| layers | gate | up | down | record (gate\|up\|down) |
|---|---|---|---|---|
| 3-10, 13-43, 45 (40 layers) | Q4_K | Q4_K | Q5_K | 15,204,352 B |
| 11 | Q5_K | Q5_K | Q6_K | 18,415,616 B |
| 12, 44 | Q4_K | Q4_K | Q6_K | 16,318,464 B |

Gate/up are 4096 x 2048, down 2048 x 4096, 288 experts. Layers 0-2 are dense and the GGUF has no MTP layer, so all
43 expert layers are covered. No layer takes the small-K path (16 and 8 blocks per row are not below 8).

## Records

`extract_q4.py` cut experts 7, 19, 33, 64, 101, 150, 222, 287 of layers 5, 11 and 12 out of node-B's Q4 shards (byte
ranges from the GGUF tensor offsets). They are byte-identical to the same records of node-B's K3XS store
(`glm53flash-q4.k3xs`, record = gate|up|down at `base_offset + expert * record_size`):

| file | layer | types | md5 (also of the 8 store records) |
|---|---|---|---|
| recs8-l5.bin | 5 | Q4_K/Q4_K/Q5_K | 9ad02925dabac429709d5fefebf8571f |
| recs8-l11.bin | 11 | Q5_K/Q5_K/Q6_K | 9331a3f79bb0c5a8173e21d3c70ac274 |
| recs8-l12.bin | 12 | Q4_K/Q4_K/Q6_K | fd067ebbd3c6040155d6c113f3f29f34 |

`nuc2-q4.{idx,set,dd}` is `mkown_q4.py` on the store index for experts 0-103 of every layer (the Q2 split): 4,472
records, 68.6 GB. That does not fit nuc2's 64 GB; the Q4 split needs fewer experts per box (it is an example of the
index format here, not a placement).

## GPU reference (the gate)

`flashrow_q4.cpp` runs the production ggml CUDA kernels (the Spark's `~/kf/src` build: its mmvq.cu differs from the
deployed fork pin d7cc191f only in where the q8 buffer comes from, vecdotq.cuh / quantize.cu / unary.cu are
identical) on the 8 records: mul_mat_id gate, mul_mat_id up, swiglu_clamp 10 (fused), mul_mat_id down, 10 cases of
T = 4 random tokens per layer. `spark-ref.sh` ran once per order (logs `spark-ref-4w.log`, `spark-ref-moe.log`,
about two seconds of GPU each, production kept running):

- `4w`: `GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1`, the four-warp ncols_dst=1 kernel per column;
- `moe`: `GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1`, the one-warp MoE kernel production runs.

The GPU files (not committed, 5.9 MB each; md5 in the logs) stay on the Spark under `~/kf/q4ref/`.

## Check (`nuc2-check.sh`, `nuc2-check.log`)

| layer (types) | four-warp: AVX2/VNNI | four-warp: scalar ref | MoE: AVX2/VNNI | MoE: scalar ref |
|---|---|---|---|---|
| 5 (Q4_K/Q4_K/Q5_K) | 0 of 320 rows differ | 0 / 320 | 0 / 320 | 0 / 320 |
| 11 (Q5_K/Q5_K/Q6_K) | 0 / 320 | 0 / 320 | 0 / 320 | 0 / 320 |
| 12 (Q4_K/Q4_K/Q6_K) | 0 / 320 | 0 / 320 | 0 / 320 | 0 / 320 |

Bit for bit, every value of every row (4096 per row). The same 12 checks also pass on the laptop. Control: the MoE
order checked against the four-warp GPU rows differs in 320 / 320 rows for layers 11 and 12 but in only 4 / 320 for
layer 5: for K = 2048 the two orders sum a Q5_K down row's lanes in the same association (each four-warp thread has one
block; the MoE lane's chain `((0 + r0) + r2) + ...` is the same sums), and Q6_K differs because its accumulator is
an FMA. Layer 5's gate/up rows do differ between orders, but quantising h to int8 hides most of it. So layer 5's
down kernel is pinned by the same arithmetic as layer 11's gate/up, not by its own control.

"Row tasks redone with cleans" is 0 everywhere: see the unchecked rows below.

## Unchecked rows

The fast rows skip the `clean()` (FTZ and NaN canonicalisation) after every op and prove afterwards that each one
would have been the identity: the MXCSR flags are cleared before a 32-row task, and no UE (inexact denormal result),
DE (a denormal read as an operand: every intermediate is read again, down to the row's value) or IE (NaN from
non-NaN operands), with no NaN or denormal row value, means no intermediate was denormal or NaN. Otherwise the task
is computed again with the cleans (`f53q-redo` built with `-DF53_FORCE_REDO`, which takes that path for every task,
also checked 0 differing rows). With half-precision scales and integer dots no intermediate can reach 2^-126, so the
redo path is for NaN or infinite scales only. `F53_ROW=clean` keeps the cleans: 1.9-2.5x slower on one core.

## Bench on nuc2 (`nuc2-bench.sh`, `nuc2-bench.log`, p50 per pair, 400 reps, ntok = 1)

| types | one P-core | P-cores 0-3, 1 pair | 0-3, 8 pairs | deployed list (0-2, 5-13), 1 pair | deployed, 8 pairs |
|---|---|---|---|---|---|
| Q4_K/Q4_K/Q5_K | 867 us | 227 us | 371 us | 193 us | 239 us (64 GB/s) |
| Q5_K/Q5_K/Q6_K | 1127 us | 261 us | 425 us | 217 us | 285 us (65 GB/s) |
| Q4_K/Q4_K/Q6_K | 929 us | 219 us | 383 us | 191 us | 254 us (64 GB/s) |

Four-warp and MoE orders are within 2 % of each other (both in the log). One pair reuses one 15-18 MB record and
partly runs from the 18 MB L3 (up to 90 GB/s); eight pairs cycle 8 records (122-147 MB) and are the DRAM number:
64-65 GB/s against the ~78-82 GB/s this box streams, so with the deployed cores a pair is close to memory-bound. With
the cleans after every op (`F53_ROW=clean`), eight pairs take 404-461 us. For comparison, the deployed Q2 server
(`f53s4`) takes 285-336 us per pair for an 8.06 MB record.

## Reproduce

    # node-B: tensor table, then records
    python3 gguf_local.py GLM-5.3-Flash-UD-Q4_K_XL-0000{1..6}-of-00006.gguf > q4.jsonl
    for L in 5 11 12; do python3 extract_q4.py q4.jsonl <gguf dir> $L recs8-l$L.bin 7 19 33 64 101 150 222 287; done
    # Spark (~/kf/q4ref)
    g++ -O2 -std=c++17 -I$HOME/kf/src/ggml/include flashrow_q4.cpp -o flashrow_q4 -L$HOME/kf/src/build/bin \
        -lggml -lggml-base -lggml-cuda -Wl,-rpath,$HOME/kf/src/build/bin
    ./spark-ref.sh 4w; ./spark-ref.sh moe
    # nuc2 (~/f53q), f53q built as in tools/glm53/flash/README.md
    ./nuc2-check.sh; ./nuc2-bench.sh
