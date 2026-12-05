#!/bin/bash
# f53q MMQ-order gates on nuc2, run in ~/f53q (recs8-l{5,11,12}.bin, the decode-width GB10 rows fr-l*-{4w,moe}-t4.bin,
# and the prompt-batch GB10 rows mmq/fr-l*-t*-k*.bin from flashrow_mmq.cpp).
#   f53q-mmq       this branch's f53q (build flags in tools/glm53/flash/README.md)
#   f53q-mmq-redo  the same with -DF53_FORCE_REDO (every MMQ row task takes the scalar redo path)
# 1. checkmmq: the MMQ order against the GB10, all 18 dumps, AVX2/VNNI rows (the gate), then the scalar reference
#    rows (F53_ROW=ref), then the forced redo build on the T = 64 dumps
# 2. the decode orders are untouched: check against the decode-width GB10 rows (both orders, fast and scalar rows) and
#    checkmt (multi-token against single-token)
set -o pipefail
fail=0
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13
date -u
md5sum -c --quiet mmq/MD5SUMS && echo "dumps: md5 ok" || fail=1
dumps() { for t in t9-k2 t16-k3 t64-k2 t300-k4 t2048-k2 t2048-k8; do echo "mmq/fr-l$1-$t.bin"; done; }
echo "# 1a. checkmmq, AVX2/VNNI rows"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  for d in $(dumps $1); do ./f53q-mmq checkmmq recs8-l$1.bin $2 $3 $d 2>&1 | grep -v mlock || fail=1; done
done
echo "# 1b. checkmmq, scalar reference rows"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  for d in $(dumps $1); do F53_ROW=ref ./f53q-mmq checkmmq recs8-l$1.bin $2 $3 $d 2>&1 | grep -v mlock || fail=1; done
done
echo "# 1c. checkmmq, forced redo build"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  ./f53q-mmq-redo checkmmq recs8-l$1.bin $2 $3 mmq/fr-l$1-t64-k2.bin 2>&1 | grep -v mlock || fail=1
done
echo "# 2a. decode orders against the GB10 (unchanged)"
for o in 4w moe; do
  E=; [ $o = moe ] && E=moe
  for spec in "5 12 13" "11 13 14" "12 12 14"; do
    set -- $spec
    F53_ORDER=$E ./f53q-mmq check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
    F53_ORDER=$E F53_ROW=ref ./f53q-mmq check recs8-l$1.bin $2 $3 fr-l$1-$o-t4.bin 2>&1 | grep -v mlock || fail=1
  done
done
echo "# 2b. checkmt (2 cases per T)"
for spec in "5 12 13" "11 13 14" "12 12 14"; do
  set -- $spec
  ./f53q-mmq checkmt recs8-l$1.bin $2 $3 2 2>&1 | grep "^checkmt [pF]" || fail=1
done
date -u
[ $fail = 0 ] && echo "all gates passed" || echo "A GATE FAILED"
exit $fail
