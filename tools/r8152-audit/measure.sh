#!/bin/bash
# measure.sh: one measurement set between the Spark (client) and nuc2 (server), run from the laptop over ssh.
#   measure.sh LABEL IFACE [extra server opts] [extra client opts]
# IFACE is the nuc2 slave that carries the flow (enx34c8d6b3077e = USB 10G, enp86s0 = onboard 2.5G); it is only
# used for the ethtool -S counter snapshot. Steering (bond active slave) and knobs are set by the caller.
# Rows: TCP 16 KiB (rrlat), UDP 16 KiB (udppp, 12 x 1472 B chunks), UDP 64 B, iperf3 10 s each way.
# All ping-pongs: spin + cpu_dma_latency 0 on both ends, client source port 40000, server port 5555.
set -u
label=$1 iface=$2 sopt=${3:-} copt=${4:-}
SPARK=${LAN_HOST_IP:?set LAN_HOST_IP}; NUC2=${NUC2_IP:?set NUC2_IP}; SPARK_IP=${SPARK_IP:?set SPARK_IP}
N=${N:-3000}; D=${D:-200}
S() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
ctr() { S $NUC2 "ethtool -S $iface 2>/dev/null | grep -iE 'err|drop|miss|fifo|abort|undersize|fail' | grep -v ': 0\$' | tr -s ' ' | tr '\n' ';'"; }
srv() { S $NUC2 "cd ~/kf/rtt-audit && (sudo nohup ./$1 serve 5555 -S -L 0 $sopt >/dev/null 2>&1 & echo \$! >/tmp/audit.$1.pid)"; sleep 0.5; }
kill_srv() { S $NUC2 "sudo kill \$(cat /tmp/audit.$1.pid) 2>/dev/null; sudo pkill -x $1; rm -f /tmp/audit.$1.pid"; }
# Never leave a spinning -S -L 0 process behind (it burns a core and keeps C-states off): on any exit, including
# Ctrl-C or a failed ssh, stop the nuc2 servers (by pid file, then pkill -x) and any client still spinning on the
# Spark (a client whose server died spins on recv until killed; ssh without a tty does not deliver SIGHUP to it).
# Killing them closes /dev/cpu_dma_latency, which drops the PM QoS request.
cleanup() {
  kill_srv rrlat >/dev/null 2>&1; kill_srv udppp >/dev/null 2>&1
  S $SPARK "sudo pkill -x rrlat; sudo pkill -x udppp" >/dev/null 2>&1
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
irq() { S $NUC2 "awk '/^ *126:/{s=0; for(i=2;i<=NF && \$i ~ /^[0-9]+\$/;i++) s+=\$i; print s}' /proc/interrupts"; }

echo "### $label  iface=$iface  sopt='$sopt' copt='$copt'  $(date -Is)"
echo "counters-before: $(ctr)"
srv rrlat
i0=$(irq)
echo "tcp16k   $(S $SPARK "cd ~/kf/rtt-audit && sudo ./rrlat client $NUC2 5555 16384 16384 $N -p 40000 -S -L 0 $copt" 2>&1 | tail -1)"
i1=$(irq); echo "  xhci-irq-per-rt: $(python3 -c "print(round(($i1-$i0)/$N,1))")"
kill_srv rrlat
srv udppp
echo "udp16k   $(S $SPARK "cd ~/kf/rtt-audit && sudo ./udppp client $NUC2 5555 16384 $N -d $D -p 40000 -S -L 0 $copt" 2>&1 | tail -1)"
echo "udp64    $(S $SPARK "cd ~/kf/rtt-audit && sudo ./udppp client $NUC2 5555 64 $N -d $D -p 40000 -S -L 0 $copt" 2>&1 | tail -1)"
kill_srv udppp
if [ -z "${NOIPERF:-}" ]; then
  echo "iperf nuc2->spark $(S $NUC2 "iperf3 -c $SPARK_IP -t 10 -J" | python3 -c 'import json,sys; j=json.load(sys.stdin); e=j["end"]; print(f"{e["sum_received"]["bits_per_second"]/1e9:.2f} Gb/s retr={e["sum_sent"].get("retransmits")}")')"
  echo "iperf spark->nuc2 $(S $NUC2 "iperf3 -c $SPARK_IP -t 10 -R -J" | python3 -c 'import json,sys; j=json.load(sys.stdin); e=j["end"]; print(f"{e["sum_received"]["bits_per_second"]/1e9:.2f} Gb/s retr={e["sum_sent"].get("retransmits")}")')"
fi
echo "counters-after:  $(ctr)"
