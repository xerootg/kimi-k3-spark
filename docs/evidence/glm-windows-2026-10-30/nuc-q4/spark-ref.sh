#!/bin/bash
# GPU reference rows for f53q on the Spark: flashrow_q4 over the three UD-Q4_K_XL expert layer types, in one row order.
# usage: spark-ref.sh 4w|moe     (run from the directory holding flashrow_q4 and recs8-l{5,11,12}.bin)
# 4w:  the four-warp ncols_dst=1 kernel per column (GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1)
# moe: the one-warp MoE kernel, production's (GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1)
set -euo pipefail
order=$1
case $order in
  4w)  envs="GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1" ;;
  moe) envs="GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1" ;;
  *) echo "order 4w|moe"; exit 1 ;;
esac
date -u
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  env $envs ./flashrow_q4 recs8-l$1.bin $2 $3 fr-l$1-$order-t4.bin 4 10
done
md5sum fr-l*-$order-t4.bin
date -u
