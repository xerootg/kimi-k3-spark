# f53q in the GB10 MMQ order on nuc2 (2026-12-04)

Evidence for `F53_ORDER=mmq` / magic `0x4E470000` of `tools/glm53/flash/f53q.cpp`: prompt-batch rows bit-identical to
what the Spark computes itself above 8 tokens (the MMQ tile kernels, with their stream-k split). The order, the wire
format and the summary: `tools/glm53/flash/README.md`, section "f53q MMQ order".

GB10 reference: `tools/glm53/flash/flashrow_mmq.cpp` on the Spark, 8 records each of layers 5 (Q4_K/Q4_K/Q5_K), 11
(Q5_K/Q5_K/Q6_K) and 12 (Q4_K/Q4_K/Q6_K) (the `recs8-l*.bin` of `../`), T in {9, 16, 64, 300, 2048} tokens, K in {2, 3, 4,
8} experts per token; 18 dumps in nuc2's `~/f53q/mmq/`, checksums in `MD5SUMS` here.

Binaries: `f53q-mmq` (md5 `f9a11b41fc0da95664fa32cbc053834c`) and `f53q-mmq-redo` (`-DF53_FORCE_REDO`, md5
`a1b048880657329ed7c5c12bdc0efae2`), built on the laptop from this branch with the flags in the README.

| file | what |
|---|---|
| `nuc2-mmq.sh`, `nuc2-mmq.log` | the gate: `checkmmq` on all 18 dumps (AVX2/VNNI rows, scalar reference rows, forced redo build on T = 64), then the decode-order checks and `checkmt` |
| `nuc2-mmq-wire.sh`, `mmqclient.py`, `nuc2-mmq-wire.log` | `f53q serve` with the 24 records; every dump replayed as MMQ-order prompt batches over TCP |
| `nuc2-mmq-bench.sh`, `nuc2-mmq-bench.log` | `benchmt`, one-warp MoE order against MMQ order, after 60 s idle |

## Results

- `checkmmq`: 0 differing bytes in 6,354 rows (18 dumps), AVX2/VNNI rows and scalar reference rows; 0 on the redo path.
- Decode orders unchanged: `check` 0 of 320 rows (12 checks), `checkmt` 0 differing bytes in 3 x 5,862 rows.
- Wire: 0 of 6,354 rows differ; the one pair per request for a gid the box does not hold is a NaN row.
- `benchmt`, T = 64 per record: 3.66-4.04 ms in the MMQ order against 5.24-5.81 ms in the MoE order (1.43-1.44x).
