#!/usr/bin/env bash
# Window msab2 on the Spark: canary of the multi-column remote tier (bare build of feat/multi-column-remote).
# Legs: P (production env, control) -> M2 (REMOTE_MULTI=1 + SPLIT_COLS_MIN=2) -> M3 (REMOTE_MULTI=1, MIN=3)
# -> P2 (control repeat). glm53-spark must be at 0 replicas. DONE appears on every exit path.
set -uo pipefail
D=/srv/glm-5.3-flash/kt/msab2
RCFG=/srv/glm-5.3-flash/kt/evo-pool-2026-12-19/remote-v3-w2.conf
FULL_MIN=${FULL_MIN:-36}; SHORT_MIN=${SHORT_MIN:-47}
exec 9>/srv/glm-5.3-flash/window.lock
T0=$(date +%s)
trap 'touch "$D/DONE"' EXIT
rm -f "$D/DONE"
if ! flock -n 9; then
  echo "$(date -u +%T) window lock busy: another window holds /srv/glm-5.3-flash/window.lock, not starting" >> "$D/steps.txt"
  exit 1
fi
echo "$(date -u '+%F %T') window msab2 start (full legs until +${FULL_MIN} min, short control until +${SHORT_MIN} min)" >> "$D/steps.txt"
elapsed() { echo $(( $(date +%s) - T0 )); }
leg() {  # LEG limit_min BANK RCFG EXTRA PHASES
  local name=$1 limit=$2; shift 2
  if [ "$(elapsed)" -gt $((limit * 60)) ]; then
    echo "$(date -u +%T) SKIP $name: past its limit" >> "$D/steps.txt"; return 0
  fi
  "$D/leg-bare.sh" "$name" "$@"
  echo "$(date -u +%T) $name rc=$?" >> "$D/steps.txt"
}
leg P   "$FULL_MIN"  60000 "$RCFG" '' S,D16,DS,WL,LS
leg M2  "$FULL_MIN"  60000 "$RCFG" 'LLAMA_EXPERT_STORE_REMOTE_MULTI=1 LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=2' S,D16,DS,WL,LS
leg M3  "$FULL_MIN"  60000 "$RCFG" 'LLAMA_EXPERT_STORE_REMOTE_MULTI=1' S,DS,LS
leg P2  "$SHORT_MIN" 60000 "$RCFG" '' S,DS
sudo -n pkill -x llama-server 2>/dev/null
echo "$(date -u '+%F %T') window msab2 end after $(elapsed) s" >> "$D/steps.txt"
