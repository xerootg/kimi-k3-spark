# Production log audit (2026-12-21): where the glm53-spark tokens are made

Read-only, the morning before window `msab`. 26.5 h of the glm53-spark pod log (image `028082ef8ec5-gf1c047a`,
bank 60000 MiB with the remote tier), 1,047 requests. The raw log holds addresses and is not archived; these are
the figures the ledger paragraph quotes, with how they were derived.

## Traffic

- Context at the request: median 91k tokens (p90 164k, p99 339k, max 350k).
- New tokens to prefill per request: median 289 (p75 597, p90 2,014, p95 5,662, p99 56,535).
- Generated per request: median 183 tokens (p75 416, p90 1,095, p99 6,226); 566k in all; 63 requests (6 %)
  cancelled by the client.
- First token (launch of the task to its first token): median 5.7 s (p75 12 s, p90 27.5 s, p95 64 s, p99 697 s).
- Decode per request (final `eval time` line): median 3.98 tok/s (p25 3.37, p75 5.32, p90 7.87, p95 14.5).
- Wall time, by what the box was doing: idle 34.6 %; one stream decoding 10.4 %; two 10.8 %; three 15.0 %; four
  5.9 %; a prompt being read next to decoders 20.2 %; a prompt alone 3.2 %.
- Tokens by number of streams decoding at the time: one 30 %, two or more about 70 %.

## Passes

- Split passes: the `split GEMV: N early lookups` counter rose by 7.33M over the log, 159,295 passes at 46 layers
  each, against 566k generated tokens: the single-token passes.
- Pass time from the per-stream 3 s rates (`tg_3s`, median) when no prompt was in flight, by the number of streams
  decoding: 1 stream 13.2 tok/s (76 ms), 2 streams 5.41 (185 ms), 3 streams 3.93 (254 ms), 4 streams 3.31 (302 ms).
  One stream alone decodes at 12.9-14.8 tok/s from 16k to 350k of context.
- Remote tier over the log: rows placed 3.0M (nuc1), 3.5M (nuc2), 4.3M (evo-1), reply p50 0.57 / 0.59 / 0.42 ms;
  wait at the real lookup 0.25 ms per layer with candidates.
- Bank: 6.4 of 8 experts complete at the early lookup; the memory valve had released 5.8-12 GB of the bank during
  the day (48-54 GB effective).

## How

The pod log was copied off the node and parsed with a per-task state machine (task launched, first token,
released): per-request tables, a decode matrix by streams decoding / streams prefilling / context bucket, and time
accounting on 1 s ticks. Store counters were read as differences between the periodic `fill_decode` lines.
