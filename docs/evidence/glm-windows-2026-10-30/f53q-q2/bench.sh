#!/bin/bash
# benches on 12 cpus (0-11): Q2 types (UD-Q2_K_XL records) and, same binary and session, the Q4_K reference records
cd ~/nd/q2/types
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0-11 F53_ORDER=moe
date -u; sleep 30
for spec in "recs8-l5.bin 17 18" "recs8-l11.bin 18 23" "recs8-l12.bin 17 23" "$HOME/f53q/recs8-l5.bin 12 13"; do
  set -- $spec
  ./f53q bench $1 $2 $3 8 1 500
  ./f53q bench $1 $2 $3 1 1 500
  ./f53q benchmt $1 $2 $3 40
done
for spec in "5 17 18" "11 18 23" "12 17 23"; do set -- $spec; ./f53q checkmt recs8-l$1.bin $2 $3 2 | tail -1; done
date -u
