#!/bin/bash
# MMQ-order prompt batches over the wire on nuc2 (run in ~/f53q): serve the 24 records of layers 5, 11 and 12
# (recs-wire.bin / recs-wire.idx from ../multitok/nuc2-wire.sh: record i of recs8-l<L>.bin is expert ex[i] of layer L)
# on a spare port, replay every flashrow_mmq dump through mmqclient.py, compare each row with the GB10's.
set -o pipefail
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13
date -u
./f53q-mmq serve recs-wire.bin recs-wire.idx 47392 2> serve-mmq.log &
srv=$!
for i in $(seq 100); do ss -Hltn "sport = :47392" | grep -q . && break; sleep 0.2; done   # the port listens
fail=0
for L in 5 11 12; do
  for t in t9-k2 t16-k3 t64-k2 t300-k4 t2048-k2 t2048-k8; do
    python3 mmqclient.py 47392 $L 7,19,33,64,101,150,222,287 mmq/fr-l$L-$t.bin || fail=1
  done
done
kill $srv   # only this test server (another f53q-mmq may be serving)
wait $srv 2>/dev/null
sleep 0.5
grep -E "prompt batches|client gone" serve-mmq.log | tail -2
date -u
[ $fail = 0 ] && echo "wire: all rows equal" || echo "wire: A ROW DIFFERS"
exit $fail
