#!/bin/bash
# f53q against the GB10 rows (flashrow_q4, both orders) on nuc2, plus a wrong-order control. Run in ~/f53q.
set -o pipefail   # a matching-order check that fails (f53q exits non-zero) fails the script
fail=0
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13
date -u; ./f53q 2>&1 | head -1 >/dev/null
for o in 4w moe; do
  E=; [ $o = moe ] && E=moe
  for spec in "5 12 13" "11 13 14" "12 12 14"; do
    set -- $spec
    F53_ORDER=$E ./f53q check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
    F53_ORDER=$E F53_ROW=ref ./f53q check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
  done
done
echo "# control: rows in the other order (expected to differ; layer 5 differs only where gate/up survive quantisation)"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  F53_ORDER=moe ./f53q check recs8-l$1.bin $2 $3 fr-l$1-4w-t4.bin 2>&1 | grep check || true   # allowed to differ
done
date -u
[ $fail = 0 ] && echo "all matching-order checks passed" || echo "MATCHING-ORDER CHECK FAILED"
exit $fail
