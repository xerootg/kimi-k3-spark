#!/bin/bash
# f53q check of the UD-Q2_K_XL types against GB10 flashrow dumps (fork 189831ec tree), both row orders, fast and scalar rows
cd ~/nd/q2/types
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0-11
date -u
for spec in "5 17 18" "11 18 23" "12 17 23" "44 17 23"; do
  set -- $spec
  F53_ORDER=moe ./f53q check recs8-l$1.bin $2 $3 fr-l$1-moe-t1.bin
  F53_ORDER=moe ./f53q check recs8-l$1.bin $2 $3 fr-l$1-moe-t4.bin
  ./f53q check recs8-l$1.bin $2 $3 fr-l$1-4w-t4.bin
  F53_ORDER=moe F53_ROW=ref ./f53q check recs8-l$1.bin $2 $3 fr-l$1-moe-t4.bin
  F53_ROW=clean F53_ORDER=moe ./f53q check recs8-l$1.bin $2 $3 fr-l$1-moe-t1.bin
done
date -u
