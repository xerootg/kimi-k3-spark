#!/bin/bash
# benchmt alone on nuc2 (run in ~/f53q), after 60 s idle: deployed cores, MoE order, all type mixes
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13 F53_ORDER=moe
sleep 60
date -u
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  ./f53q-mt benchmt recs8-l$1.bin $2 $3 50 2>&1 | grep -v mlock
done
date -u
