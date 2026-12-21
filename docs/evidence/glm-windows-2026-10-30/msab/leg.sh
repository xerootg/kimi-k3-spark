#!/usr/bin/env bash
# One canary leg of window msab-2026-12-21: the production image (fork 028082ef8) with the production env and args
# of argo-things glm53-spark, one bank size and one remote-tier setting, port 18100, memory watchdog.
# glm53-spark must be at 0 replicas.
# Usage: leg.sh LEG BANK 'RCFG|none' 'EXTRA_ENV (K=V ...)' PHASES NPREDICT
set -uo pipefail
D=/srv/glm-5.3-flash/kt/msab-2026-12-21
IMG=ghcr.io/xerootg/llamacpp-spark:028082ef8ec5-gf1c047a
LEG=${1:?leg}; BANK=${2:?bank}; RCFG=${3:-none}; EXTRA=${4:-}; PHASES=${5:-S,DS,LS}; NP=${6:-96}
OUT=$D/$LEG; NAME=glm-msab
mkdir -p "$OUT/snap" "$D/rc" "$D/pc"
echo "$(date -u '+%F %T') leg $LEG start bank=$BANK remote=$RCFG extra='$EXTRA' phases=$PHASES" >> "$D/steps.txt"
if pgrep -x llama-server >/dev/null; then
  echo "$(date -u +%T) ERROR: a llama-server is already running, leg $LEG not started" >> "$D/steps.txt"; exit 1
fi
cp "$D/seed.k3sn" "$OUT/snap/glm53flash-q2.k3sn"
E=""
for kv in LLAMA_LOG_COLORS=0 \
  LLAMA_EXPERT_STORE=/store/glm53flash-q2.k3xs LLAMA_EXPERT_STORE_SNAPSHOT=/snapshot/glm53flash-q2.k3sn \
  LLAMA_EXPERT_STORE_THREADS=16 \
  LLAMA_PROMPT_CACHE_DISK=/prompt-cache LLAMA_PROMPT_CACHE_DISK_MIB=409600 \
  LLAMA_PROMPT_CACHE_DISK_MIN_FREE_PCT=20 LLAMA_PROMPT_CACHE_DISK_QUEUE=1 \
  LLAMA_EXPERT_STORE_SELF_PREFETCH=1 LLAMA_EXPERT_STORE_SPLIT=1 LLAMA_EXPERT_STORE_SECOND_CHANCE=3 \
  LLAMA_EXPERT_STORE_RESERVE_MIB=6144 LLAMA_ELASTIC_KV=1 LLAMA_ELASTIC_KV_REFUSE=1 \
  LLAMA_EXPERT_STORE_BYTE_STRIDE=1 LLAMA_EXPERT_STORE_PREFETCH=0 LLAMA_EXPERT_STORE_PREFETCH_INPUT=3 \
  LLAMA_EXPERT_STORE_SPLIT_LATE=8 LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO=1 \
  LLAMA_EXPERT_STORE_SPLIT_COLS=1 LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=3 LLAMA_EXPERT_STORE_HOOK_LEAN=1 \
  LLAMA_EXPERT_STORE_POLICY=lfu LLAMA_EXPERT_STORE_LFU_HALF_LIFE=262144 \
  LLAMA_EXPERT_STORE_PREFILL_BANK=1 LLAMA_EXPERT_STORE_THP_BANK=1 \
  GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_GDN_STATE_MULTI=1 \
  LLAMA_EXPERT_STORE_SHARED_EARLY=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1 \
  GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 \
  LLAMA_KV_STREAM_HOLES=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_KPOOL_OWN_SEQS=1 \
  LLAMA_SLOT_RESERVE=1 LLAMA_PRIORITY_HOLD_PROMPTS=0 \
  LLAMA_PREFILL_SLICE_LAYERS=2 LLAMA_PREFILL_SLICE_SHARE=0.05 LLAMA_PREFILL_SLICE_DECODE_SHARE=1 \
  LLAMA_PREFILL_SLICE_SHARE_SAME=0.5 LLAMA_PREFILL_TURNS=1 LLAMA_PREFILL_SHORT_FIRST=1 LLAMA_PREFILL_SLICE_SAME_FREE=512; do
  E="$E -e $kv"
done
# not carried over from the pod: LLAMA_API_KEY (no auth on 127.0.0.1), LLAMA_CLIENT_CLASSES (secret)
if [ "$RCFG" != none ]; then
  sed 's#/srv/glm-5.3-flash/placement/q2place-v3/#/placement/#' "$RCFG" > "$D/rc/remote.conf"
  E="$E -e LLAMA_EXPERT_STORE_REMOTE_CONFIG=/remote/remote.conf"
else
  rm -f "$D/rc/remote.conf"
fi
for kv in $EXTRA; do E="$E -e $kv"; done
T0=$(date +%s.%N)
sudo -n docker rm -f $NAME >/dev/null 2>&1
# seccomp unconfined as in the pod (the production server holds io_uring descriptors, docker's default profile blocks them)
sudo -n docker run -d --name $NAME --gpus all --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit core=0 \
  --security-opt seccomp=unconfined -p 127.0.0.1:18100:8080 $E \
  -v /srv/glm-5.3-flash/q2:/models:ro -v /srv/glm-5.3-flash/store:/store:ro -v "$OUT/snap":/snapshot -v "$D/pc":/prompt-cache \
  -v /srv/glm-5.3-flash/placement/q2place-v3:/placement:ro -v "$D/rc":/remote:ro \
  $IMG -m /models/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf --mmproj /models/mmproj-BF16.gguf --alias glm-5.3-flash \
  --host 0.0.0.0 --port 8080 --ctx-per-slot 1048576,204800,204800,204800,204800 --parallel 5 \
  --batch-size 2048 --ubatch-size 2048 --n-gpu-layers 999 --n-cpu-moe 999 --moe-cache-mib "$BANK" --cache-ram 0 \
  --threads 8 --threads-batch 20 --flash-attn on --jinja --metrics --no-warmup --fit off --load-mode mmap -lv 4 \
  > "$OUT/run.txt" 2>&1 || { echo "$(date -u +%T) docker run failed" >> "$D/steps.txt"; cat "$OUT/run.txt" >> "$D/steps.txt"; exit 1; }
( low=999999
  while sudo -n docker inspect -f "{{.State.Running}}" $NAME 2>/dev/null | grep -q true; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$a" -lt "$low" ] && low=$a && echo "$low $(date +%T)" > "$OUT/lowmem.txt"
    if [ "$a" -lt 3072 ]; then echo "WATCHDOG KILL at $a MiB $(date +%T)" >> "$OUT/lowmem.txt"; sudo -n docker kill $NAME; fi
    sleep 1
  done ) &
WD=$!
healthy=0
for i in $(seq 1 300); do
  if curl -sf -m 2 http://127.0.0.1:18100/health >/dev/null 2>&1; then healthy=1; break; fi
  sudo -n docker inspect -f "{{.State.Running}}" $NAME 2>/dev/null | grep -q true || break
  sleep 2
done
echo "health_after_s=$(echo "$(date +%s.%N) - $T0" | bc) healthy=$healthy memavail_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) bank=$BANK remote=$RCFG extra='$EXTRA'" | tee -a "$OUT/result.txt"
RC=9
if [ $healthy = 1 ]; then
  # io_uring parity with the pod: the server log says how the store reads
  python3 "$D/msab.py" --url http://127.0.0.1:18100 --leg "$LEG" --out "$OUT/results.jsonl" --ref "$D/ref-md5.json" \
    --phases "$PHASES" --n-predict "$NP" > "$OUT/driver.out" 2>&1
  RC=$?
fi
echo "driver rc=$RC" >> "$OUT/result.txt"
sudo -n docker logs $NAME > "$OUT/server.log" 2>&1
sudo -n docker rm -f $NAME >/dev/null 2>&1
wait $WD 2>/dev/null
grep -E 'io_uring|I/O threads|remote box|late-matmul|split GEMV|per layer fill|hit rate|lookups, hit|memory valve|out of KV|refus|GGML_ASSERT|CUDA error|not reachable|connection lost|reconnect|deadline misses|NaN rows [1-9]|illegal|abort|watchdog|KILL' "$OUT/server.log" \
  | grep -v 'log_server_r' | tail -n 80 > "$OUT/stats.txt"
grep -E '^(SUMMARY|MD5GATE|driver_seconds)' "$OUT/driver.out" >> "$OUT/result.txt"
echo "$(date -u +%T) leg $LEG done rc=$RC; memavail_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" >> "$D/steps.txt"
exit $RC
