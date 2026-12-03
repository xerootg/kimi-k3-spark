# f53q prompt batches on nuc2 (2026-12-03)

Evidence for the multi-token path of `tools/glm53/flash/f53q.cpp`: one expert record serves many tokens of a prompt
batch, with the weights decoded once per 16 tokens, and every token's row is bit-identical to the single-token path.
Format, design and the summary table: `tools/glm53/flash/README.md`, section "f53q prompt batches".

Binary: `f53q-mt`, built from this branch with the flags in `tools/glm53/flash/README.md` (md5
`73d60484cc3a502d29be72328cbe84ee` with the laptop's g++; the committed source rebuilds to the same bytes), and
`f53q-mt-redo` (the same with `-DF53_FORCE_REDO`). Inputs are those of `../`: `recs8-l{5,11,12}.bin` and the GB10 rows
`fr-l*-{4w,moe}-t4.bin`.

| file | what |
|---|---|
| `nuc2-mt.sh`, `nuc2-mt.log` | gates: the single-token GB10 check (12 x 0 / 320), `checkmt` for all type mixes (default, `F53_ROW=clean`, redo build), `benchmt` |
| `nuc2-benchmt.sh`, `nuc2-benchmt.log` | `benchmt` alone after 60 s idle (the table in the README) |
| `nuc2-wire.sh`, `mtclient.py`, `nuc2-wire.log` | `f53q serve` with 24 records; prompt batches (grouped, shuffled, one gid not held) against the old single-pair requests |

## Results

- Single-token path against the GB10: 0 of 320 rows differ, all 12 checks (unchanged from `../nuc2-check.log`).
- `checkmt`: 0 differing bytes in 34,725 rows (three type mixes x two orders x T in {2, 7, 16, 57, 64, 150} x 4
  cases), plus 0 in 3 x 5,862 rows with cleans after every op and 0 in 3 x 5,862 rows on the forced redo path.
- Wire: 0 rows differ in 9 prompt batches (7,623 pairs over three layers); the 6 rows for a gid the box does not hold
  are NaN; in the grouped requests the first rows arrive after 2-50 ms (the first request includes buffer growth) and the
  last after 76-115 ms.
- `benchmt`, T = 64 tokens per record: 2.60-2.99x the single-token path (Q4_K/Q4_K/Q5_K: 5.23 ms per record, 12,200
  tokens/s per record); T = 8: 2.15-2.35x; T = 1: 0.85-0.99x. Records are read at about 3 GB/s at T = 64: the path is
  compute-bound. Run-to-run spread on this box is up to about 12 % (compare the two logs).
