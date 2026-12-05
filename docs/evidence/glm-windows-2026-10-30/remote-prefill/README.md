# Remote prefill windows (2026-12-03 to 12-04)

Legs run with `pf-leg.sh` (archived here: fork build at `~/kf/fork/build`, production env plus
`LLAMA_EXPERT_STORE_PREFILL_TIMING=1`, a deterministic 12,790- or 3,205-token prompt, two runs of 32 tokens, md5 of
the answer). `pf-<leg>.out` is the leg's stdout where it was captured, `pf-<leg>.server.log` the server log lines
that matter (prefill pass, remote prefill pass, timings, errors). Addresses replaced by placeholders.

| leg | build | box | knobs | result |
|---|---|---|---|---|
| base | fork 156e115 | none | | 12,790 tok at 224-236 tok/s, md5 `ac764a84a9` (gold) |
| rem24 | 156e115 | f53q-mt (MoE order) | REMOTE_PREFILL=8 | illegal address in the first ubatch (zero-record slot pile-up) |
| remA | 156e115 | f53q-mt | REMOTE_COLS=1, REMOTE_PREFILL=0 | decode tier only, 3,205 tok, md5 `ac764a84a9`; no crash |
| remB | 156e115 | f53q-mt | REMOTE_COLS=1, REMOTE_PREFILL=8 | one full pass merged (7 experts, 260 rows), then the same illegal address |
| remM | ac1ff67 | f53q-mmq (MMQ order, 0x4E47) | REMOTE_COLS=1, REMOTE_PREFILL=8 | 12,790 tok, 335-360 rows per pass, 0 late, md5 `ac764a84a9` |
| remF | 5d5ff7e (review fixes) | f53q-mmq | same | 3,205 tok, 262-393 rows per pass, 0 late, md5 `ac764a84a9` |

Every leg's server segfaulted at shutdown (SIGINT), with or without remote prefill: a fork-build issue that predates
this work, not yet investigated.
