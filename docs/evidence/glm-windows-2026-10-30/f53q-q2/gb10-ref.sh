#!/bin/bash
# GB10 reference rows for the UD-Q2_K_XL expert types (run under nice on the serving box; about 350 MB RSS, seconds).
# flashrow = tools/glm53/flash/flashrow.cpp built against the fork tree (189831ec ggml/src); recs8-l<L>.bin from
# extract.py (experts 7,19,33,64,101,150,222,287 of layers 5, 11, 12, 44 of the production K3XS store).
set -euo pipefail
BI="GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1"; FW="GGML_CUDA_MMVQ_EXACT_COLS=1 GGML_CUDA_EXACT_COLS=1"
date -u
for spec in "5 17 18" "11 18 23" "12 17 23" "44 17 23"; do
  set -- $spec
  env $BI nice -n 19 ./flashrow recs8-l$1.bin $2 $3 fr-l$1-moe-t1.bin 1 40
  env $BI nice -n 19 ./flashrow recs8-l$1.bin $2 $3 fr-l$1-moe-t4.bin 4 10
  env $FW nice -n 19 ./flashrow recs8-l$1.bin $2 $3 fr-l$1-4w-t4.bin 4 10
done
for p in "17 18" "18 23" "17 23"; do
  for T in 1 4; do env $BI nice -n 19 ./flashrow synth $p $T 6; done
  env $FW nice -n 19 ./flashrow synth $p 4 6 | sed "s/^/4w: /"
  env $FW nice -n 19 ./flashrow synth $p 1 6 | sed "s/^/4w: /"
done
md5sum fr-*.bin
date -u
