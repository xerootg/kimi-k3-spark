#!/bin/bash
# f53q multi-token gates and bench on nuc2, run in ~/f53q (the recs8 files and GPU rows of ../nuc2-check.sh).
#   f53q-mt      this branch's f53q (build flags in tools/glm53/flash/README.md)
#   f53q-mt-redo the same with -DF53_FORCE_REDO (every row task takes the cleaned redo path)
# 1. the single-token path against the GB10 rows (both orders, fast and scalar rows), as ../nuc2-check.sh
# 2. checkmt: multi-token against single-token, all type mixes, both orders, default / F53_ROW=clean / redo build
# 3. benchmt on the deployed cores, MoE order (production's), all type mixes; layer 5 also four-warp
set -o pipefail
fail=0
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13
date -u
echo "# 1. single-token path against the GB10"
for o in 4w moe; do
  E=; [ $o = moe ] && E=moe
  for spec in "5 12 13" "11 13 14" "12 12 14"; do
    set -- $spec
    F53_ORDER=$E ./f53q-mt check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
    F53_ORDER=$E F53_ROW=ref ./f53q-mt check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
  done
done
echo "# 2. checkmt (4 cases per T: two grouped by record, two shuffled)"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  ./f53q-mt checkmt recs8-l$1.bin $2 $3 4 2>&1 | grep -v mlock || fail=1
  F53_ROW=clean ./f53q-mt checkmt recs8-l$1.bin $2 $3 2 2>&1 | grep "^checkmt [pF]" || fail=1
  ./f53q-mt-redo checkmt recs8-l$1.bin $2 $3 2 2>&1 | grep "^checkmt [pF]" || fail=1
done
echo "# 3. benchmt, deployed cores"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  F53_ORDER=moe ./f53q-mt benchmt recs8-l$1.bin $2 $3 30 2>&1 | grep -v mlock
done
./f53q-mt benchmt recs8-l5.bin 12 13 30 2>&1 | grep -v mlock
date -u
[ $fail = 0 ] && echo "all gates passed" || echo "A GATE FAILED"
exit $fail
