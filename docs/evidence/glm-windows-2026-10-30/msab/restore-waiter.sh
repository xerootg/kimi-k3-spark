#!/usr/bin/env bash
# Laptop-side restore waiter for the Spark window msab-2026-12-21.
# Waits for the window's DONE marker (or HARD_MIN minutes), removes any canary container, scales glm53-spark
# back to 1 and verifies it. Logs to restore.log; prints RESTORE OK or RESTORE FAILED at the end.
# Usage: restore-waiter.sh HARD_MIN
LOG=${LOG:-/tmp/opencode/msab/restore.log}
HARD_MIN=${1:-56}
SPARK=${SPARK:-<user>@<spark-ip>}
D=/srv/glm-5.3-flash/kt/msab-2026-12-21
DEADLINE=$(( $(date +%s) + HARD_MIN * 60 ))
exec >> "$LOG" 2>&1
echo "$(date -u '+%F %T') waiter armed, hard deadline in $HARD_MIN min"
ssh_spark() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$SPARK" "$@"; }
while :; do
  if ssh_spark "test -f $D/DONE" 2>/dev/null; then echo "$(date -u +%T) DONE marker seen"; break; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "$(date -u +%T) HARD DEADLINE: removing the canary"
    ssh_spark 'sudo -n docker rm -f glm-msab; sudo -n pkill -x llama-server' 2>&1
    break
  fi
  sleep 20
done
sleep 5
echo "$(date -u +%T) cleanup: $(ssh_spark 'sudo -n docker rm -f glm-msab >/dev/null 2>&1; pgrep -x llama-server >/dev/null && echo STILL-RUNNING || echo no-server; tail -n 6 /srv/glm-5.3-flash/kt/msab-2026-12-21/steps.txt' 2>&1 | tr '\n' '|')"
ready() { kubectl -n kimi-k3 get deploy glm53-spark -o jsonpath='{.status.readyReplicas}' 2>/dev/null; }
echo "$(date -u +%T) scaling glm53-spark to 1"
kubectl -n kimi-k3 scale deploy/glm53-spark --replicas=1 2>&1 || echo "$(date -u +%T) kubectl scale returned $?"
R=""
for i in $(seq 1 120); do
  R=$(ready); [ "$R" = "1" ] && break
  if [ "$i" = "30" ] || [ "$i" = "60" ]; then
    # the token exchange can fail mid-chain: make sure the scale command itself went through, else use the control-plane node
    CUR=$(kubectl -n kimi-k3 get deploy glm53-spark -o jsonpath='{.spec.replicas}' 2>/dev/null)
    if [ "$CUR" != "1" ]; then
      echo "$(date -u +%T) spec.replicas=$CUR, rescaling via the fallback path"
      kubectl -n kimi-k3 scale deploy/glm53-spark --replicas=1 2>&1 || ssh -o BatchMode=yes -o ConnectTimeout=15 <user>@<control-plane-ip> 'sudo -n /var/lib/rancher/rke2/bin/kubectl --kubeconfig /etc/rancher/rke2/rke2.yaml -n kimi-k3 scale deploy/glm53-spark --replicas=1' 2>&1
    fi
  fi
  sleep 5
done
R=$(ready)
H=$(ssh_spark 'P=$(pgrep -x llama-server | head -1); [ -n "$P" ] && IP=$(sudo -n nsenter -t $P -n hostname -I | awk "{print \$1}") && curl -sf -m 5 "http://$IP:8080/health" && echo " health-ok ip=$IP"' 2>&1)
echo "$(date -u +%T) readyReplicas=$R pod:$H"
if [ "$R" = "1" ] && echo "$H" | grep -q health-ok; then echo "RESTORE OK"; else echo "RESTORE FAILED"; fi
