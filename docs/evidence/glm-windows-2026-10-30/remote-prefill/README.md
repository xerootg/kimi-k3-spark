# Remote prefill windows (2026-12-03 to 12-04)

Legs run with `pf-leg.sh` (archived here in its final form, which exits nonzero when a request, the answer's parse or the server fails; fork build at `~/kf/fork/build`, production env plus
`LLAMA_EXPERT_STORE_PREFILL_TIMING=1`, a deterministic 12,790- or 3,205-token prompt, two runs of 32 tokens, md5 of
the answer). `pf-<leg>.out` is the leg's stdout where it was captured, `pf-<leg>.server.log` the server log lines
that matter (prefill pass, remote prefill pass, timings, errors). Addresses replaced by placeholders. The script's NTOK argument (16384 or 4096) sizes the generated text in words; the
model tokenizes it to 12,790 or 3,205 tokens, which is the count the table and the ledger use. Of the two legs that
died, rem24 hit the illegal address in its first 2048-token ubatch and remB after a complete first ubatch pass (its
remote prefill pass line is in the server log), on the same build; both failures are the zero-record slot pile-up.

| leg | build (fork remote-prefill) | box | knobs | prompt | result |
|---|---|---|---|---|---|
| base | 156e115 | none | | 12,790 tok | 224-236 tok/s, answer md5 `ac764a84a9` |
| rem24 | 156e115 | f53q-mt (MoE order) | REMOTE_PREFILL=8 | 12,790 | illegal address in the first ubatch (zero-record slot pile-up) |
| remA | 156e115 | f53q-mt | REMOTE_COLS=1, REMOTE_PREFILL=0 | 3,205 | decode tier only, md5 `ac764a84a9`; no crash |
| remB | 156e115 | f53q-mt | REMOTE_COLS=1, REMOTE_PREFILL=8 | 12,790 | one full pass merged (7 experts, 260 rows), then the same illegal address |
| remM | ac1ff67 | f53q-mmq (MMQ order, 0x4E47) | REMOTE_COLS=1, REMOTE_PREFILL=8 | 12,790 | 221-235 tok/s, md5 `ac764a84a9` (stdout not captured; server log only) |
| remF | 5d5ff7e | f53q-mmq | same | 3,205 | md5 `ac764a84a9` (stdout not captured; server log only) |
| **base2** | **1b63ee8** | none | | 12,790 | 221.8 / 236.0 tok/s, md5 `ac764a84a9`; `base2.r1.json`, `base2.r2.json` |
| **remG** | **1b63ee8** | f53q-mmq | REMOTE_COLS=1, REMOTE_PREFILL=8 | 12,790 | 223.1 / 236.0 tok/s, md5 `ac764a84a9`; 6-7 experts and 262-477 rows merged per full ubatch pass (67-69 on the tail ubatch), summed over the box's three layers, 0 late, 0 NaN; `remG.r1.json`, `remG.r2.json` |

The equality claim rests on **base2 against remG**: the same build, the same prompt bytes (`pf-leg.sh` generates them
from a fixed seed), the box serving 24 Q4 records of layers 5, 11 and 12, two runs each; the answers' md5 and the
completion responses (content and timings) are archived, with `pf-md5.txt` listing the file and answer hashes. The
earlier remote legs (remM, remF) ran on older commits of the branch and against the first baseline; they are kept as the
history of the window, not as the evidence. The 12,790-token prompt and the 3,205-token one give the same 32-token
answer, so one md5 serves both; `prompt_n` in the responses tells them apart.

Every leg's server segfaulted at shutdown (SIGINT), with or without remote prefill: a fork-build issue that predates
this work, not yet investigated.
