# f53q request latency against pair count on nuc2 (2026-12-03)

How long a NUC warm-tier request for k Q4 expert pairs takes on nuc2, and why spreading the pairs across separate
groups of cores would not make it much faster.

## Measured

`f53q bench recs8-l5.bin 12 13 <k> 1 400` (layer 5, Q4_K/Q4_K/Q5_K, 15.2 MB per pair, MoE order, ntok = 1), on the
deployed core list 0,1,2,5-13. The bench cycles through k different records, so for k = 4 and above the records do
not fit in the 18 MB L3 and are read from DRAM, as they would be in service.

| pairs (k) | p50 | p90 | per pair | record read rate |
|---|---|---|---|---|
| 1 | 190 us | 233 us | 190 us | 80 GB/s (partly served from L3) |
| 2 | 382 us | 417 us | 191 us | 80 GB/s |
| 4 | 896 us | 995 us | 224 us | 68 GB/s |
| 8 | 1924 us | 2060 us | 240 us | 63 GB/s |

## The memory bus sets the floor

- nuc2 has two channels of DDR5-5600 (2 x 32 GB): 89.6 GB/s is the theoretical peak.
- A plain multithreaded streaming read (AVX2 loads over 1 GiB, OpenMP, best of 5) reaches 67-72 GB/s: 67.3 GB/s on
  the deployed list, 68.7 GB/s on P-cores 0-3, 71.7 GB/s on all 14 cores.

The pairs of a request do not wait on each other for compute: they share one memory bus, and from k = 4 up f53q
already reads records at 63-68 GB/s, close to what this box streams. Four pairs are 60.8 MB, which needs at least
~845 us at 72 GB/s; doing them in 0.6 ms would take 101 GB/s, more than the theoretical peak. Scheduling whole pairs
to separate core groups could save about 5 % at k = 4 and 15-20 % at k = 8, so it was not built.

## Against the Spark's window

The Q4 per-layer window is about 1.7-2 ms (~141 ms per token over 43 MoE layers, without the NVMe miss waits). Four
pairs at ~0.9 ms plus the ~82 us trip fit inside it. One pair (190 us) is well inside. The ~0.3 ms window quoted
elsewhere is the Q2 one.
