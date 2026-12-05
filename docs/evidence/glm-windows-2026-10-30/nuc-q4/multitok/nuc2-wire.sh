#!/bin/bash
# prompt-batch wire test on nuc2 (run in ~/f53q): serve the 24 records of layers 5, 11 and 12, then mtclient.py
# compares every prompt-batch row with the old single-pair request's row, per layer.
set -o pipefail
export F53_MUFU=$HOME/glm53-mufu F53_CPUS=0,1,2,5,6,7,8,9,10,11,12,13
date -u
cat recs8-l5.bin recs8-l11.bin recs8-l12.bin > recs-wire.bin
ex=(7 19 33 64 101 150 222 287); off=0; : > recs-wire.idx
for spec in "5 12 13 15204352" "11 13 14 18415616" "12 12 14 16318464"; do
  set -- $spec
  for e in "${ex[@]}"; do echo "$(($1 * 288 + e)) $off $2 $3" >> recs-wire.idx; off=$((off + $4)); done
done
./f53q-mt serve recs-wire.bin recs-wire.idx 47391 2> serve-wire.log &
srv=$!
for i in $(seq 100); do ss -Hltn "sport = :47391" | grep -q . && break; sleep 0.2; done   # the port listens
fail=0
for L in 5 11 12; do python3 mtclient.py 47391 $L 7,19,33,64,101,150,222,287 200 $L || fail=1; done
kill $srv   # only this test server
wait $srv 2>/dev/null
sleep 0.5
grep -E "prompt batches|client gone" serve-wire.log | tail -2
date -u
exit $fail
