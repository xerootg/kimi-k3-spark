#!/bin/bash
# f53q bench on nuc2 per type combination: one P-core, P-cores 0-3, deployed list; 1 and 8 pairs; both orders.
export F53_MUFU=$HOME/glm53-mufu
date -u
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  for cpus in 0 0-3 0,1,2,5,6,7,8,9,10,11,12,13; do
    for o in "" moe; do
      for k in 1 8; do
        [ $cpus = 0 ] && [ $k = 8 ] && continue
        echo -n "cpus=$cpus "; F53_ORDER=$o F53_CPUS=$cpus ./f53q bench recs8-l$1.bin $2 $3 $k 1 400 2>&1 | grep bench
      done
    done
  done
  echo -n "cpus=0 F53_ROW=clean "; F53_ROW=clean F53_CPUS=0 ./f53q bench recs8-l$1.bin $2 $3 1 1 200 2>&1 | grep bench
  echo -n "cpus=deployed F53_ROW=clean "; F53_ORDER=moe F53_ROW=clean F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13 ./f53q bench recs8-l$1.bin $2 $3 8 1 400 2>&1 | grep bench
done
date -u
