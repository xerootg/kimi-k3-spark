#!/bin/bash
# multi-token rows against single-token rows (real records), then the benches: single token k=8 / k=1, and T=1..64 per record
cd ~/nd/q2/types
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0-11
date -u
for spec in "5 17 18" "11 18 23" "12 17 23"; do set -- $spec; ./f53q checkmt recs8-l$1.bin $2 $3 2 | tail -1; done
for spec in "5 17 18" "11 18 23" "12 17 23"; do
  set -- $spec
  F53_ORDER=moe ./f53q bench recs8-l$1.bin $2 $3 8 1 400
  F53_ORDER=moe ./f53q bench recs8-l$1.bin $2 $3 1 1 400
  F53_ORDER=moe ./f53q benchmt recs8-l$1.bin $2 $3 30
done
date -u
