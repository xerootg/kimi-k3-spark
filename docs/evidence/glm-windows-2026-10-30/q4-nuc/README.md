# Q4 NUC windows and the state-ids rollout checks (2026-12-05/06)

| file | what |
|---|---|
| `spark-ship-canary.txt` | Spark container canary of image d7fdbf247bd4-gd18f99c with the deployment env plus MULTI=1: cold 21,851-token crash prompt, then the gold bench |
| `nodeb-canary-and-ab.txt` | node-B canary of the same image (crash prompt, 256-token and 16k fixtures), then the interleaved A/B: abold / abnew / abold2 / abnew2 (old image e0b61186f2f5-ga1d49a9 with MULTI off, new image with MULTI on, ten rounds each, same snapshot) |
| `warm-recheck.txt` | the warm recheck through both production Services |
| `q4-legs-results.jsonl` | per-round results of the Q4 legs N0, N1, N2, S4, S4N, S8N (`q4-leg.sh` bench mode: warm round + 3 x 256 tokens + 16k depth) |
| `q4-legs-server-lines.txt` | each leg's server summary lines: split GEMV (plan and real-lookup wait per layer), per-layer fill, remote box counters, host bank hooks, hit rates |

Legs: fork build 22cce6a (main through #6) on the Spark, Q4 store, production env, cold start. N0 Spark alone; N1 + both
NUCs serving trace-ranked warm sets (`LLAMA_EXPERT_STORE_REMOTE`, `_REMOTE_SET`, `_REMOTE_SINGLE=1`); N2 = N1 +
`_REMOTE_PREFILL=16`; S4 = `SPLIT_LATE=4` alone; S4N = S4 + NUCs + `_REMOTE_ROWS=8`; S8N = `SPLIT_LATE=8` + NUCs +
`_REMOTE_ROWS=8`. The S4N and S8N answers are not gold (the multi-row fallback bug fixed in xerootg/llama.cpp#7, whose
PR carries the post-fix legs). Box addresses are replaced by `<nuc>`.
