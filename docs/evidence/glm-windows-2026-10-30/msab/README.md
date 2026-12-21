# Window msab (2026-12-21): multi-stream decode, same prompt versus distinct prompts

Read-only audit of 26.5 h of the glm53-spark production log the same morning: about 70 % of the generated
tokens come from passes with two or more streams, and those run on a different path from the one the canaries
measure. `get_split_map()` (fork `028082ef8`, `src/llama-moe-cache.cpp`) returns nullptr for a 2..8-token pass
while the remote tier is on without `LLAMA_EXPERT_STORE_REMOTE_COLS=1`, and a 2-token pass is below
`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3`. The C4 canary sends one prompt to all four streams, so its union of
experts is a single stream's.

This window measures the same server with distinct prompts.

## Setup

- Image `ghcr.io/xerootg/llamacpp-spark:028082ef8ec5-gf1c047a` in docker on the Spark (production binary), the
  glm53-spark env and args of argo-things (one 1M slot, four 200k slots, ubatch 2048, `--cache-ram 0`), port
  18100, seccomp unconfined as in the pod, `IPC_LOCK`, a memory watchdog at 3 GB, glm53-spark at 0 replicas.
- Legs, each a fresh server from the same seed snapshot and one shared disk prompt cache:
  - **P**: bank 60000 MiB + the remote tier (nuc1, nuc2, evo-1 at weight 2): the production configuration.
  - **N78**: bank 78000 MiB, no remote tier.
  - **R**: P + `LLAMA_EXPERT_STORE_REMOTE_COLS=1`.
  - **P2L**, **P2**: P again (drift control).
- Prompts (`msab.py`): the standard quicksort prompt on every stream (S1, S4, 256 tokens, the ledger's C1/C4);
  six distinct short coding prompts (d0-d5); four ~19k-token prompts cut from four source files of a llama.cpp
  tree and ending in the same question (l0-l3); the 16k log prompt of `bench.py` (D16).
- D1 / D2 / D3 / D4 and L1 / L2 / L3 / L4: 1, 2, 3, 4 streams on distinct prompts, 96 tokens each,
  `cache_prompt` on after a warm pass, temperature 0, `ignore_eos`. Pass time = 1000 x streams / sum of the
  streams' decode tok/s (the streams decode in lockstep).
- md5 gate: every stream's answer against the answer the same prompt gave alone in its first run
  (`ref-md5.json`), the standard and 16k prompts against the golds. PASS in all five legs.
- Order P, N78, R, P2L, P2; 49.5 min; the pod was Ready again 51 min after the scale to 0; `goldcheck.txt`:
  `ce2fc95752` three times, 15.4-15.9 tok/s through the new pod.

## Pass time, ms (median of the measured rounds)

| streams | P | N78 | R | P2L | P2 |
|---|---|---|---|---|---|
| same prompt, 4 | 92 | 129 | 143 | 92 | 92 |
| distinct, 1 | 63 | 67 | 79 | 63 | 63 |
| distinct, 2 | 146 | 102 | 139 | 144 | 144 |
| distinct, 3 | 182 | 114 | 137 | 182 | 181 |
| distinct, 4 | 213 | 134 | 160 | 213 | 213 |
| 19k context, 1 | 67 | 75 | 89 | 68 | |
| 19k context, 2 | 133 | 104 | 128 | 137 | |
| 19k context, 3 | 157 | 113 | 136 | 158 | |
| 19k context, 4 | 193 | 137 | 160 | 193 | |

Aggregate decode tok/s with distinct prompts: 2 streams 13.0 (P) / 19.0 (N78) / 13.9 (R); 3 streams
15.8 / 24.9 / 20.6; 4 streams 17.8 / 28.4 / 23.5. Same prompt, 4 streams: 41.7 / 30.3 / 27.4.

## What the server logs say

- P: `split GEMV: 112098 early lookups` over the leg = 2,437 split passes, the single-stream tokens; the
  multi-column tokens never reach the split or the remote tier. `6.2 of 8 experts complete at the early lookup`.
- N78: hit rate 96.2 %, `11.6-12.3 of 8 experts complete at the early lookup` (the union of the columns), wait
  0.19 ms per layer; the valve released 582 slots (4.88 GB) of the bank during the leg, lowest MemAvailable 6.0 GB.
- R: the 3..8-column passes are served (146,370 early lookups = 3,182 passes, `12.1 of 8` complete locally), the
  single-token passes are not. Posts carry 6.6 rows (7.3 on evo-1) and take 2.0 ms on the NUCs, 1.45 ms on
  evo-1 (7.3 rows per post); wait 1.44 ms per layer with candidates; 1,123 and 843 requests short on the
  NUCs (rows read locally, 0 late-matmul slots lost), 24 on evo-1.
- Prefill: the four 19k prompts read at 230-239 tok/s in P (80 s each); later legs restored them from the disk
  prompt cache.

## Reading

- In the production configuration a pass with four distinct streams costs 2.3x the same-prompt pass.
- The cost is the misses of the multi-column pass waiting on the store, not the context: a bank that holds
  96 % of the lookups brings the same passes to 102 / 114 / 134 ms with the single stream where it was.
- `REMOTE_COLS=1` is exact and covers 3..8 columns, but leaves single-token passes local (63 -> 70 ms, distinct
  alone 63 -> 79 ms) and 2-token passes uncovered, and its posts are slow.
- The same prompt on four streams fits the layouts of the three paths: 92 ms on the plain path production
  uses for multi-column passes (63 ms plus one stream's misses: a record is shared by its columns), 129 ms on
  split-columns and 143 ms on the batched remote tier (one launch per column).
- The 19k pairs end in the same question and answer alike, so they overlap more than real conversations; the
  short distinct prompts are the cleaner measure.

## Files

`msab.py` (driver), `leg.sh` (one leg), `run.sh` (the chain and its deadlines), `restore-waiter.sh` (laptop
side: scales glm53-spark back to 1), `goldcheck.py` (gold through the pod), `steps.txt`, `run.out`,
`ref-md5.json`, `goldcheck.txt`, and per leg `result.txt` (health, the SUMMARY and MD5GATE lines),
`results.jsonl` (one line per round), `driver.out`, `stats.txt` (last 80 matching server log lines),
`lowmem.txt`. Addresses and local paths are placeholders.
