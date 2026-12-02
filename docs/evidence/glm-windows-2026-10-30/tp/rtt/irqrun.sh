#!/bin/bash
# irqrun.sh: run one ping-pong between the Spark (client) and nuc2 (server) and report nuc2 xHCI IRQs per round trip.
#   irqrun.sh TOOL SIZE "client opts" "server opts" [label]      TOOL = udppp | rrlat ; 2000 rounds, dport 5555, sport 40000
SPARK=${LAN_HOST_IP:?set LAN_HOST_IP}; NUC2=${NUC2_IP:?set NUC2_IP}; IRQ=126
tool=$1 size=$2 copt=$3 sopt=$4 label=${5:-}
S() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
S $NUC2 "cd ~/kf/rtt && (sudo nohup ./$tool serve 5555 $sopt >/dev/null 2>&1 & echo \$! >/tmp/$tool.pid)"; sleep 0.5
b=$(S $NUC2 "awk '/^ *$IRQ:/{s=0; for(i=2;i<=NF && \$i ~ /^[0-9]+\$/;i++) s+=\$i; print s}' /proc/interrupts")
if [ $tool != rrlat ]; then out=$(S $SPARK "cd ~/kf/rtt && sudo ./$tool client ${NUC2_IP:?set NUC2_IP} 5555 $size 2000 -p 40000 $copt" | tail -1)
else out=$(S $SPARK "cd ~/kf/rtt && sudo ./rrlat client ${NUC2_IP:?set NUC2_IP} 5555 $size $size 2000 -p 40000 $copt" | tail -1); fi
a=$(S $NUC2 "awk '/^ *$IRQ:/{s=0; for(i=2;i<=NF && \$i ~ /^[0-9]+\$/;i++) s+=\$i; print s}' /proc/interrupts; sudo kill \$(cat /tmp/$tool.pid); sudo pkill -x $tool; true")
irq=$(( ${a%%$'\n'*} - b ))
printf '%-28s %-6s %6s | irq/rt=%.2f | %s\n' "$label" "$tool" "$size" "$(echo "$irq/2000" | bc -l)" "$out"
