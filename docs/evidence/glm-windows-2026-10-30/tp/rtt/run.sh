#!/bin/bash
# run.sh: drive udppp/rrlat ping-pong runs between the Spark and the NUCs from the laptop over ssh.
# One line per run: direction, variant, size, client source port, Spark bond slave that carried the flow, stats.
# Nothing persistent is changed; servers are started with nohup and killed by PID.
set -u
SPARK=${LAN_HOST_IP:?set LAN_HOST_IP}; SPARK_IP=${SPARK_IP:?set SPARK_IP}
NUC1=${NUC1_IP:?set NUC1_IP}; NUC2=${NUC2_IP:?set NUC2_IP}
S() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$@"; }
N=${N:-2000}; D=${D:-200}

# variant -> (client opts) (server opts)
vopts() {
  case $1 in
    blk)    echo "" ;;
    spin)   echo "-S" ;;
    bpoll)  echo "-B 50" ;;
    spinL0) echo "-S -L 0" ;;
    *) echo "bad variant $1" >&2; exit 2 ;;
  esac
}

spark_ctr() { S $SPARK 'for i in enP7s7 enp1s0f1np1; do cat /sys/class/net/$i/statistics/tx_packets /sys/class/net/$i/statistics/rx_packets; done' | tr '\n' ' '; }

# run TOOL SERVER_HOST SERVER_IP CLIENT_HOST VARIANT SIZE SPORT
run() {
  local tool=$1 sh=$2 sip=$3 ch=$4 var=$5 size=$6 sport=$7 port=${PORT:-$((5600 + RANDOM % 200))}
  local o; o=$(vopts "$var")
  if [ "$tool" = udppp ]; then
    S "$sh" "cd ~/kf/rtt && (sudo nohup ./udppp serve $port $o >/tmp/udppp.$port.log 2>&1 & echo \$! > /tmp/udppp.$port.pid)"
  else
    S "$sh" "cd ~/kf/rtt && (sudo nohup ./rrlat serve $port $o >/tmp/rrlat.$port.log 2>&1 & echo \$! > /tmp/rrlat.$port.pid)"
  fi
  sleep 0.5
  local before after; before=$(spark_ctr)
  local out
  if [ "$tool" = udppp ]; then
    out=$(S "$ch" "cd ~/kf/rtt && sudo ./udppp client $sip $port $size $N -d $D -p $sport $o" 2>&1 | tail -1)
  else
    out=$(S "$ch" "cd ~/kf/rtt && sudo ./rrlat client $sip $port $size $size $N -p $sport $o" 2>&1 | tail -1)
  fi
  after=$(spark_ctr)
  # slave attribution: which Spark slave moved more than N/2 packets
  local slave; slave=$(python3 -c "
b='$before'.split(); a='$after'.split(); d=[int(a[i])-int(b[i]) for i in range(4)]
# order: r8127 tx, r8127 rx, mlx5 tx, mlx5 rx
tx='r8127' if d[0]>d[2] else 'mlx5'; rx='r8127' if d[1]>d[3] else 'mlx5'
print(f'sparkTX={tx} sparkRX={rx}')")
  # kill the server by PID (the sudo child); kill the whole process group via sudo pkill -x as fallback
  S "$sh" "sudo kill \$(cat /tmp/$tool.$port.pid) 2>/dev/null; sudo pkill -x $tool; rm -f /tmp/$tool.$port.pid"
  printf '%-8s %-14s %-7s %6s sport=%s %s | %s\n' "$tool" "$8" "$var" "$size" "$sport" "$slave" "$out"
}

main() {
  for var in blk spin bpoll spinL0; do
    for size in 64 16384; do
      for sport in 40000 40002; do
        run udppp $NUC1 $NUC1 $SPARK $var $size $sport "spark>nuc1"
        run udppp $NUC2 $NUC2 $SPARK $var $size $sport "spark>nuc2"
        run udppp $SPARK $SPARK_IP $NUC1 $var $size $sport "nuc1>spark"
        run udppp $SPARK $SPARK_IP $NUC2 $var $size $sport "nuc2>spark"
      done
      run udppp $NUC1 $NUC1 $NUC2 $var $size 40000 "nuc2>nuc1"
    done
  done
}

case ${1:-main} in
  main) main ;;
  one) shift; run "$@" ;;
esac
