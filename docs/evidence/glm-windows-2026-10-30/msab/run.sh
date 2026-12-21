#!/usr/bin/env bash
# Window msab-2026-12-21 on the Spark: legs P -> N78 -> R -> P2L, then a short repeat P2.
# glm53-spark must be at 0 replicas. Full legs only start before FULL_MIN minutes, the short repeat before
# SHORT_MIN minutes. DONE appears on every exit path (the laptop's restore waiter watches it).
set -uo pipefail
D=/srv/glm-5.3-flash/kt/msab-2026-12-21
RCFG=/srv/glm-5.3-flash/kt/evo-pool-2026-12-19/remote-v3-w2.conf
FULL_MIN=${FULL_MIN:-38}; SHORT_MIN=${SHORT_MIN:-48}
exec 9>/srv/glm-5.3-flash/window.lock
T0=$(date +%s)
trap 'touch "$D/DONE"' EXIT
rm -f "$D/DONE"
if ! flock -n 9; then
  echo "$(date -u +%T) window lock busy: another window holds /srv/glm-5.3-flash/window.lock, not starting" >> "$D/steps.txt"
  exit 1
fi
echo "$(date -u '+%F %T') window start (full legs until +${FULL_MIN} min, short repeat until +${SHORT_MIN} min)" >> "$D/steps.txt"
elapsed() { echo $(( $(date +%s) - T0 )); }
leg() {  # LEG limit_min BANK RCFG EXTRA PHASES
  local name=$1 limit=$2; shift 2
  if [ "$(elapsed)" -gt $((limit * 60)) ]; then
    echo "$(date -u +%T) SKIP $name: past its limit" >> "$D/steps.txt"; return 0
  fi
  "$D/leg.sh" "$name" "$@"
  echo "$(date -u +%T) $name rc=$?" >> "$D/steps.txt"
}
leg P    "$FULL_MIN"  60000 "$RCFG" '' S,D16,DS,WL,LS
leg N78  "$FULL_MIN"  78000 none    '' S,DS,LS
leg R    "$FULL_MIN"  60000 "$RCFG" 'LLAMA_EXPERT_STORE_REMOTE_COLS=1' S,DS,LS
leg P2L  "$FULL_MIN"  60000 "$RCFG" '' S,DS,LS
leg P2   "$SHORT_MIN" 60000 "$RCFG" '' S,DS
sudo -n docker rm -f glm-msab >/dev/null 2>&1
echo "$(date -u '+%F %T') window end after $(elapsed) s" >> "$D/steps.txt"
