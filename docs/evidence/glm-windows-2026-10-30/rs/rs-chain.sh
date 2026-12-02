#!/bin/bash
# single-token remote offload window: baseline, then LLAMA_EXPERT_STORE_REMOTE_SINGLE=1,2,3 against nuc2 f53s on 19700
set -u
cd /srv/glm-5.3-flash; exec 9>window.lock; flock 9
R="LLAMA_EXPERT_STORE_REMOTE=${NUC2_IP:?}:19700 LLAMA_EXPERT_STORE_REMOTE_SET=$HOME/nd/nuc2.set LLAMA_EXPERT_STORE_REMOTE_DEADLINE_US=${DEADLINE:-1500} LLAMA_EXPERT_STORE_REMOTE_ROWS=8 LLAMA_EXPERT_STORE_REMOTE_SPIN_US=5000 GGML_CUDA_FUSE_GDN_STATE_MULTI=1"
for leg in "B0 GGML_CUDA_FUSE_GDN_STATE_MULTI=1" "S1 $R LLAMA_EXPERT_STORE_REMOTE_SINGLE=1" "S2 $R LLAMA_EXPERT_STORE_REMOTE_SINGLE=2" "S3 $R LLAMA_EXPERT_STORE_REMOTE_SINGLE=3" "B1 GGML_CUDA_FUSE_GDN_STATE_MULTI=1"; do
  set -- $leg; tag=$1; shift
  set -o pipefail
  bash ~/kf/win/rs-leg.sh $tag bench "$*" 2>&1 | tail -14 || { echo "LEG $tag FAILED, stopping the chain"; exit 1; }
  set +o pipefail
  sleep 8   # the leg stops its own server (PID-scoped); nothing else is killed here
done
echo "=== RESULTS"; python3 - <<"PY"
import json
for l in open("/srv/glm-5.3-flash/legs-rs/results.jsonl"):
    if not l.startswith("{"): continue
    d=json.loads(l); print(d.get("tag"), d.get("round"), {k:v for k,v in d.items() if "tok" in k or k=="md5"})
PY
