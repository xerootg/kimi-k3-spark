#!/bin/bash
# Remote-prefill window on the Spark: one llama-server leg (fork build), a 16k prompt, prompt tok/s and the md5 of
# the 32-token answer, with LLAMA_EXPERT_STORE_PREFILL_TIMING=1 so the server log carries the pass lines.
# Usage: pf-leg.sh TAG "EXTRA_ENV" [NTOK]   (glm53-spark at 0 replicas; NUC2_IP in the environment for remote legs)
set -u -o pipefail
cd /srv/glm-5.3-flash; OUT=legs-pf; mkdir -p $OUT
BD=${BD:-$HOME/kf/fork/build}; BIN=$BD/bin/llama-server; export LD_LIBRARY_PATH="$BD/bin"; export PATH=/usr/local/cuda/bin:$PATH
for v in ${!LLAMA_EXPERT_STORE_@} ${!GGML_CUDA_@} ${!LLAMA_EXACT_@} ${!LLAMA_ELASTIC_@} ${!LLAMA_KV_@} ${!LLAMA_PREFILL_@} ${!LLAMA_BI_@} ${!LLAMA_SLOT_@} ${!LLAMA_CLIENT_@} ${!LLAMA_PRIORITY_@} ${!LLAMA_KPOOL_@}; do unset "$v"; done
M=q4/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf
PROD_ENV="LLAMA_LOG_COLORS=0 LLAMA_EXPERT_STORE=$PWD/store/glm53flash-q4.k3xs LLAMA_EXPERT_STORE_THREADS=16 LLAMA_EXPERT_STORE_SELF_PREFETCH=1 LLAMA_EXPERT_STORE_SPLIT=1 LLAMA_EXPERT_STORE_SECOND_CHANCE=3 LLAMA_EXPERT_STORE_RESERVE_MIB=6144 LLAMA_ELASTIC_KV=1 LLAMA_ELASTIC_KV_REFUSE=1 LLAMA_EXPERT_STORE_BYTE_STRIDE=1 LLAMA_EXPERT_STORE_PREFETCH=0 LLAMA_EXPERT_STORE_PREFETCH_INPUT=3 LLAMA_EXPERT_STORE_SPLIT_LATE=1 LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO=1 LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3 LLAMA_EXPERT_STORE_HOOK_LEAN=1 LLAMA_EXPERT_STORE_POLICY=lfu LLAMA_EXPERT_STORE_LFU_HALF_LIFE=262144 LLAMA_EXPERT_STORE_PREFILL_BANK=1 LLAMA_EXPERT_STORE_THP_BANK=1 GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1 GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 LLAMA_KV_STREAM_HOLES=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_KPOOL_OWN_SEQS=1 LLAMA_EXPERT_STORE_HOOK_STATS=1 LLAMA_EXPERT_STORE_PREFILL_TIMING=1"
ARGS="-m $M --alias glm-5.3-flash --host 127.0.0.1 --port 18080 --ctx-size 1024000 --parallel 5 --batch-size 2048 --ubatch-size 2048 --n-gpu-layers 999 --n-cpu-moe 999 --moe-cache-mib 78000 --cache-ram 0 --threads 8 --threads-batch 20 --flash-attn on --jinja --metrics --no-warmup --fit off --load-mode mmap -lv 4"
TAG=$1; EXTRA=${2:-}; NTOK=${3:-16384}; fail=0
pgrep -f "[l]lama-server -m " >/dev/null && { echo "ABORT $TAG: a llama-server is running"; exit 1; }
echo "=== LEG $TAG extra=[$EXTRA] ntok=$NTOK $(date -u +%T)"
env $PROD_ENV $EXTRA $BIN $ARGS > $OUT/server-$TAG.log 2>&1 & pid=$!
( low=999999; while kill -0 $pid 2>/dev/null; do a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo); [ "$a" -lt "$low" ] && low=$a && echo "$low" > $OUT/lowmem-$TAG.txt
    if [ "$a" -lt 3072 ]; then echo "WATCHDOG kill $TAG ${a} MiB" | tee -a $OUT/watchdog.txt; pkill -KILL -P $pid; kill -KILL $pid; break; fi; sleep 1; done ) & WD=$!
ok=0; for i in $(seq 1 150); do curl -fsS -m 2 127.0.0.1:18080/health 2>/dev/null | grep -q ok && { echo "READY $TAG after $((i*2))s"; ok=1; break; }
  kill -0 $pid 2>/dev/null || { echo "LEG-FAIL $TAG died"; grep -a -i -E "error|abort|assert|fail" $OUT/server-$TAG.log | tail -5 | cut -c1-300; break; }; sleep 2; done
[ $ok = 1 ] || fail=1
if [ $ok = 1 ]; then
  # a deterministic long prompt (the same bytes every leg), one warm-up of 64 tokens first so the bank is not cold
  python3 - "$NTOK" > $OUT/prompt-$TAG.json <<"PY"
import json,sys,random
r=random.Random(7); words="the kernel reads one record per expert and the merge replaces exactly those rows while the drive streams the rest of the layer into the landing slots of the bank".split()
n=int(sys.argv[1]); txt=" ".join(r.choice(words) for _ in range(int(n*0.78)))
print(json.dumps({"prompt":"Summarize the following text in one sentence.\n\n"+txt,"temperature":0,"seed":1,"n_predict":32,"cache_prompt":False}))
PY
  curl -s -m 900 127.0.0.1:18080/completion -H "Content-Type: application/json" -d "{\"prompt\":\"Write a Python quicksort function.\",\"temperature\":0,\"n_predict\":64,\"cache_prompt\":false}" > /dev/null
  for r in 1 2; do
    curl -fsS -m 1800 127.0.0.1:18080/completion -H "Content-Type: application/json" -d @$OUT/prompt-$TAG.json > $OUT/$TAG.r$r.json || { echo "RUN $r FAILED (request)"; fail=1; continue; }
    python3 -c "import json,hashlib;d=json.load(open(\"$OUT/$TAG.r$r.json\"));t=d[\"timings\"];print(\"RUN $r prompt\",t[\"prompt_n\"],\"tok\",round(t[\"prompt_per_second\"],1),\"tok/s prompt_ms\",round(t[\"prompt_ms\"]),\"decode\",round(t[\"predicted_per_second\"],2),\"tok/s md5\",hashlib.md5(d[\"content\"].encode()).hexdigest()[:10])" || { echo "RUN $r FAILED (answer)"; fail=1; }
  done
  grep -a -E "remote prefill|prefill pass|remote box|remote experts" $OUT/server-$TAG.log | tail -12 | cut -c1-240
fi
kill -INT $pid 2>/dev/null; pkill -INT -P $pid 2>/dev/null; for i in $(seq 1 90); do kill -0 $pid 2>/dev/null || break; sleep 1; done; pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null; kill $WD 2>/dev/null
grep -a "hit rate\|host bank hooks" $OUT/server-$TAG.log | tail -2 | cut -c1-200
# a server that dies or aborts during the runs fails the leg as well (its exit status is lost to the kill above)
grep -a -q -E "CUDA error|GGML_ASSERT|Aborted" $OUT/server-$TAG.log && { echo "LEG-FAIL $TAG: the server log carries an error"; fail=1; }
echo "lowest MemAvailable $(cat $OUT/lowmem-$TAG.txt 2>/dev/null) MiB; PF-LEG-DONE $TAG $(date -u +%T) status $fail"
exit $fail
