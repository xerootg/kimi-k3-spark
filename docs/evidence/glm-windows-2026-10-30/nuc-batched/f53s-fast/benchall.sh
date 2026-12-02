#!/bin/bash
# before/after bench of f53s row kernels on this NUC; usage: benchall.sh <old-binary> <new-binary> <outdir>
set -u
OLD=$(readlink -f "$1") NEW=$(readlink -f "$2")
mkdir -p "$3"; OUT=$(readlink -f "$3")   # absolute before the cd, so the evidence lands where the caller asked
cd ~/nd
export F53_MUFU=$HOME/glm53-mufu
P=0,1,2,3
DEP=0,1,2,5,6,7,8,9,10,11,12,13
{
echo "# $(date -u +%FT%TZ) $(uname -n) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
for cpus in $P $DEP; do
  for args in "1 1 200" "8 1 50"; do
    for run in old row2 new; do
      case $run in old) B=$OLD; R=;; row2) B=$NEW; R=2;; new) B=$NEW; R=;; esac
      for rep in 1 2 3; do
        printf 'cpus=%s bench=%s bin=%s ' "$cpus" "$args" "$run"
        F53_CPUS=$cpus F53_ROW=$R $B bench recs8-l5.bin $args
      done
    done
  done
done
} 2>&1 | tee "$OUT/bench.log"
