# Predictor and shared-expert windows (2026-12-07)

Extracts of the leg runs (fork branch of xerootg/llama.cpp#9 on the Spark, Q4 store unless noted, production env,
cold start, `q4-leg.sh`): the leg headers, the per-round JSON (tok/s and answer md5), and the server's split-GEMV,
hit-rate, remote and predictor summary lines. Box addresses are `<nuc>`, store paths `<store>`.

| file | legs |
|---|---|
| `ev-pf-acc.out` | ACC0, ACC2, ACC3, ACC4: measure-only (`LLAMA_EXPERT_STORE_PREFETCH_EVAL=1`) with prediction inputs 0, 2, 3, 4 |
| `ev-pf-ab.out` .. `ev-pf-ab4.out` | B* baseline (Q4 + both NUCs, SPLIT_LATE=8, REMOTE_ROWS=8), P* prefetch at 1/2/3 records per layer, PE* prefetch with the early post, SE* `LLAMA_EXPERT_STORE_SHARED_EARLY=1`, interleaved |
| `ev-pf-fin.out` | SAB / SAS: Spark alone without / with SHARED_EARLY; FSE, FACC3: final accuracy and shared-early legs on the merged commit |
| `ev-q2-results.jsonl` | QB, QD: Q2 production config on main and on the branch with defaults; QS: Q2 with SHARED_EARLY |
