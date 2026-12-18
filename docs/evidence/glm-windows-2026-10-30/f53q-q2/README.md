# f53q on the UD-Q2_K_XL expert types: exactness against the GB10 and bench (2026-12-18)

Fork tree `189831ec` (ggml/src identical to main), f53q from branch `glm53/f53q-q2-types`, one x86 box with 12 cpus
(`F53_CPUS=0-11`, AVX-VNNI + GFNI build), the verified GB10 MUFU tables.

- `extract.py`: 8 records (experts 7, 19, 33, 64, 101, 150, 222, 287) of layers 5 (IQ2_XS/IQ3_XXS), 11
  (IQ3_XXS/IQ4_XS), 12 and 44 (IQ2_XS/IQ4_XS) from the production K3XS store. md5 `recs8-l5.bin`
  `bf9112a14a11eac677b8c7880b39bc45`, `-l11` `d06efc936aa5b929a81870bfd772177c`, `-l12`
  `c4abb3992d01fcd81445734cdf1cc21c`, `-l44` `58245825487d1fa997101495c2df1a37`.
- `gb10-ref.sh`, `gb10-ref.log`: `flashrow` (tools/glm53/flash/flashrow.cpp) on the GB10, one-warp MoE order
  (`GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1`, production) T = 1 (40 cases) and T = 4 (10 cases), four-warp
  order T = 4; md5 of every dump; and the `flashrow synth` digests that test_kt Gate E checks in CI (the four-warp
  T = 1 lines were added to the log by a second run).
- `check.sh`, `check.log`: `f53q check`, final binary: **0 of 320 rows differ in all 20 checks** (4 layers x MoE T = 1,
  MoE T = 4, four-warp T = 4, scalar reference rows, always-cleaned rows), 0 rows redone.
- `mtbench.sh`, `mtbench.log`: first build (ksigns64 table signs): `checkmt` 0 differing bytes of 5,862 rows per type
  pair, and the first bench.
- `bench.sh`, `bench.log`: final build: `bench` k = 8 and k = 1, `benchmt` T = 1..64 for the three Q2 pairs and for
  the Q4_K/Q5_K records of the Q4 window (same binary, same run), then `checkmt` again (0 differing bytes).
- `wire_q2.py`, `wire.log`, `serve-wire.log`: `f53q serve` with the four layers' 32 records; per GB10 case one
  single-token request (`0x4E450000`), the same pairs as one prompt batch (`0x4E460000`), and for the first case of each
  file an MMQ-order batch (`0x4E470000`): 2,560 + 2,560 rows, 0 differ; 160 MMQ-order rows, all NaN as intended.
- `f53s-vs-f53q.log`: f53s (`fast_row3`) and f53q on layer 5, same cpus: f53q 1.57 ms for 8 pairs against 1.81 ms.

| records | k = 8, per pair | k = 1 | tokens/s/record at T = 64 |
|---|---|---|---|
| IQ2_XS / IQ3_XXS | 197 us | 176 us | 11,878 |
| IQ3_XXS / IQ4_XS | 202 us | 181 us | 12,181 |
| IQ2_XS / IQ4_XS | 188 us | 162 us | 11,565 |
| Q4_K / Q5_K | 204 us | 138 us | 12,660 |
