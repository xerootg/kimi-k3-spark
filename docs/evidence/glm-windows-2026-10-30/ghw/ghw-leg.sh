#!/bin/bash
# node-B window (2026-11-30): one llama-server leg with glm53-nodeb's production env and args (five slots, 1M each,
# single client measured), binary $BD/bin/llama-server (default ~/kf/src/build = stack through 0081, sm_90).
# glm53-nodeb must be at 0 replicas. Usage: ghw-leg.sh TAG bench|nsys "EXTRA_ENV"
set -u
cd /srv/glm-5.3-flash; OUT=legs-ghw; mkdir -p $OUT nsys
BD=${BD:-$HOME/kf/src/build}; BIN=$BD/bin/llama-server; export LD_LIBRARY_PATH="$BD/bin:/usr/lib/aarch64-linux-gnu/nsight-systems/target-linux-sbsa-armv8"; export PATH=/usr/local/cuda/bin:$PATH
for v in ${!LLAMA_EXPERT_STORE_@} ${!GGML_CUDA_@} ${!LLAMA_EXACT_@} ${!LLAMA_ELASTIC_@} ${!LLAMA_KV_@} ${!LLAMA_PREFILL_@} ${!LLAMA_BI_@} ${!LLAMA_SLOT_@} ${!LLAMA_CLIENT_@} ${!LLAMA_PRIORITY_@} ${!LLAMA_KPOOL_@}; do unset "$v"; done
M=q4/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf
PROD_ENV="LLAMA_LOG_COLORS=0 LLAMA_EXPERT_STORE=$PWD/store/glm53flash-q4.k3xs LLAMA_EXPERT_STORE_THREADS=32 LLAMA_EXPERT_STORE_URING=0 LLAMA_EXPERT_STORE_GPU_SLOTS=1 LLAMA_EXPERT_STORE_BYTE_STRIDE=1 LLAMA_EXPERT_STORE_SPLIT=1 LLAMA_EXPERT_STORE_SPLIT_SKIP_ZERO=1 LLAMA_EXPERT_STORE_HOOK_LEAN=1 GGML_CUDA_MMQ_ID_TILING=1 LLAMA_EXPERT_STORE_POLICY=lfu LLAMA_EXPERT_STORE_LFU_HALF_LIFE=262144 LLAMA_EXPERT_STORE_HBM_MIB=40960 LLAMA_EXPERT_STORE_VALVE_FLOOR=10 LLAMA_EXPERT_STORE_HBM_DECAY=512 LLAMA_EXPERT_STORE_RESERVE_MIB=8192 LLAMA_EXPERT_STORE_HBM_RESERVE_MIB=8192 LLAMA_ELASTIC_KV=1 LLAMA_EXPERT_STORE_HBM_SPARE=1 LLAMA_EXPERT_STORE_MAX_BATCH=4096 LLAMA_EXPERT_STORE_PREFILL_BANK=0 LLAMA_EXPERT_STORE_PREFETCH=0 LLAMA_EXPERT_STORE_SELF_PREFETCH=0 LLAMA_EXPERT_STORE_PREFILL_LOOKAHEAD=0 LLAMA_EXPERT_STORE_THP_BANK=0 GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_ATTN_CHUNK=128 GGML_CUDA_BI_FUSE=1 GGML_CUDA_Q8_REUSE=1 GGML_CUDA_FUSE_HC=1 GGML_CUDA_FUSE_GDN_STATE=1 GGML_CUDA_FUSE_KDA=1 GGML_CUDA_FUSE_CONV_STATE=1 LLAMA_KV_STREAM_HOLES=1 LLAMA_PREFILL_ISOLATE=1 LLAMA_KV_HOST=1 LLAMA_KV_HOST_THP=1 GGML_CUDA_KV_STAGE=1 LLAMA_KPOOL_OWN_SEQS=1 LLAMA_PREFILL_SLICE_LAYERS=4 LLAMA_PREFILL_SLICE_SHARE=0.05 LLAMA_PREFILL_SLICE_DECODE_SHARE=1 LLAMA_PREFILL_SLICE_SHARE_SAME=0.5 LLAMA_PREFILL_TURNS=1 LLAMA_PREFILL_SHORT_FIRST=1 LLAMA_PREFILL_SLICE_SAME_FREE=512 LLAMA_EXPERT_STORE_HOOK_STATS=1"
ARGS="-m $M --mmproj mmproj/mmproj-BF16.gguf --alias glm-5.3-flash --host 127.0.0.1 --port 18104 --ctx-size 5242880 --parallel 5 --batch-size 4096 --ubatch-size 4096 --n-gpu-layers 999 --n-cpu-moe 999 --moe-cache-mib 189360 --cache-ram 65536 --temp 1.0 --top-p 0.95 --threads 16 --threads-batch 32 --flash-attn on --jinja --metrics --no-warmup --fit off --load-mode mmap -lv 4"
P64='{"prompt":"Write a Python quicksort function and explain it.","temperature":0,"seed":1,"n_predict":64,"cache_prompt":false}'
TAG=$1; MODE=$2; EXTRA=${3:-}
pgrep -f "[l]lama-server -m " >/dev/null && { echo "ABORT $TAG: a llama-server is running"; exit 1; }
cp snapshot/glm53flash-q4-full.k3sn snapshot/ghw-$TAG.k3sn
echo "=== LEG $TAG mode=$MODE extra=[$EXTRA] $(date -u +%T)"
if [ $MODE = nsys ]; then
  nsys sessions list 2>/dev/null | grep -q ghw$TAG && nsys stop --session=ghw$TAG >/dev/null 2>&1
  env $PROD_ENV LLAMA_EXPERT_STORE_SNAPSHOT=$PWD/snapshot/ghw-$TAG.k3sn $EXTRA nsys launch --session-new=ghw$TAG --trace=cuda,nvtx --cuda-graph-trace=node $BIN $ARGS > $OUT/server-$TAG.log 2>&1 & pid=$!
else
  env $PROD_ENV LLAMA_EXPERT_STORE_SNAPSHOT=$PWD/snapshot/ghw-$TAG.k3sn $EXTRA $BIN $ARGS > $OUT/server-$TAG.log 2>&1 & pid=$!
fi
( while kill -0 $pid 2>/dev/null; do a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo); if [ "$a" -lt 6144 ]; then echo "WATCHDOG kill $TAG ${a} MiB" | tee -a $OUT/watchdog.txt; pkill -KILL -P $pid; kill -KILL $pid; break; fi; sleep 1; done ) & WD=$!
(while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done) > $OUT/gpumem-$TAG.txt 2>&1 & GM=$!
ok=0; for i in $(seq 1 300); do curl -fsS -m 2 127.0.0.1:18104/health 2>/dev/null | grep -q ok && { echo "READY $TAG after $((i*2))s"; ok=1; break; }; kill -0 $pid 2>/dev/null || { echo "LEG-FAIL $TAG died"; grep -a -i -E "error|abort|assert|fail" $OUT/server-$TAG.log | tail -5 | cut -c1-300; break; }; sleep 2; done
if [ $ok = 1 ]; then
  grep -a "snapshot restored\|HBM\|hbm" $OUT/server-$TAG.log | head -3 | cut -c1-200
  if [ $MODE = nsys ]; then
    curl -s -m 900 127.0.0.1:18104/completion -H "Content-Type: application/json" -d "$P64" > /dev/null
    nsys start --session=ghw$TAG -o $PWD/nsys/ghw-$TAG --force-overwrite=true > $OUT/$TAG.nsys.out 2>&1; sleep 2
    curl -s -m 900 127.0.0.1:18104/completion -H "Content-Type: application/json" -d "$P64" > $OUT/$TAG.r1.json
    nsys stop --session=ghw$TAG >> $OUT/$TAG.nsys.out 2>&1
    python3 -c "import json,hashlib;d=json.load(open(\"$OUT/$TAG.r1.json\"));print(\"traced\",round(d[\"timings\"][\"predicted_per_second\"],2),\"tok/s md5\",hashlib.md5(d[\"content\"].encode()).hexdigest()[:10])"
  elif [ $MODE = long ]; then
    # the ~1M-token validation of longwin3 (2026-11-05): a cold 1.035M-token prompt, then a standard request
    (while sleep 2; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; done) > $OUT/mem-$TAG.txt & LM=$!
    python3 -I - <<"PY" | tee -a $OUT/results.jsonl | cut -c1-220
import hashlib,json,random,time,urllib.request
W=("kubernetes pod node volume longhorn garage traefik ingress service deployment replica secret configmap helm chart argocd sync health probe container image registry runner pipeline postgres backup barman wal archive snapshot etcd raft leader follower kubelet cgroup memory cpu throttle oom eviction taint toleration affinity scheduler controller operator webhook certificate issuer acme dns").split()
def text(n,seed): r=random.Random(seed); return " ".join(r.choice(W) for _ in range(int(n/1.29)))
def go(label,p,n=32,cache=False):
    t0=time.time(); d=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18104/completion",data=json.dumps({"prompt":p,"temperature":0,"seed":1,"n_predict":n,"cache_prompt":cache,"ignore_eos":True}).encode(),headers={"Content-Type":"application/json"}),timeout=7200).read()); t=d["timings"]
    print(json.dumps({"kind":"long","req":label,"prompt_n":t["prompt_n"],"prefill_tps":round(t["prompt_per_second"],1),"prefill_s":round(t["prompt_ms"]/1e3,1),"decode_tps":round(t["predicted_per_second"],2),"md5":hashlib.md5(d["content"].encode()).hexdigest()[:10],"wall_s":round(time.time()-t0,1)}),flush=True)
go("1M-cold","Summarize this huge log:\n"+text(1035000,321),n=64)
go("after-1M-std","Write a Python quicksort function and explain it.",n=128)
PY
    kill $LM 2>/dev/null
    echo "mem during long: gpu max $(awk "{print \$2}" $OUT/mem-$TAG.txt | sort -n | tail -1) MiB, host MemAvailable min $(awk "{print \$3}" $OUT/mem-$TAG.txt | sort -n | head -1) MiB"
    grep -a -E "memory valve: .*released|elastic|abort|refus" $OUT/server-$TAG.log | tail -4 | cut -c1-200
  else
    python3 -I nc/bench.py conc --url http://127.0.0.1:18104 --tag $TAG --n 1 --rounds 3 --n-predict 256 | tee -a $OUT/results.jsonl | cut -c1-200
    python3 -I nc/bench.py depth --url http://127.0.0.1:18104 --tag $TAG-d16k --lens ${LENS:-16384} --n-predict 128 | tee -a $OUT/results.jsonl | cut -c1-200
  fi
fi
kill -INT $pid 2>/dev/null; pkill -INT -P $pid 2>/dev/null; for i in $(seq 1 120); do kill -0 $pid 2>/dev/null || break; sleep 1; done; pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null; wait $pid 2>/dev/null; kill $WD $GM 2>/dev/null
grep -a "hit rate\|host bank hooks" $OUT/server-$TAG.log | tail -2 | cut -c1-200
echo "gpu mem max $(sort -n $OUT/gpumem-$TAG.txt | tail -1) MiB"
if [ $MODE = nsys ]; then for r in cuda_gpu_kern_sum cuda_gpu_trace; do nice -n 19 nsys stats --report $r --format csv -o nsys/ghw-$TAG nsys/ghw-$TAG.nsys-rep > /dev/null 2>&1; done; fi
rm -f snapshot/ghw-$TAG.k3sn snapshot/ghw-$TAG.k3sn.tmp
echo "GHW-LEG-DONE $TAG $(date -u +%T)"
