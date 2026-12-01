#!/bin/bash
# Queue: launch each sweep run on a GPU in 2..7 that has been idle (<1 GB) on two checks 60 s apart. Never GPUs 0/1.
cd /mnt/nvme_stage2/procsweep
Q=("base" "coag11 PROC_SCALE_COAG=1.1" "cond11 PROC_SCALE_COND=1.1" "chem11 PROC_SCALE_CHEM=1.1" "nucl11 PROC_SCALE_NUCL=1.1" \
   "coag09 PROC_SCALE_COAG=0.9" "cond09 PROC_SCALE_COND=0.9" "chem09 PROC_SCALE_CHEM=0.9" "nucl09 PROC_SCALE_NUCL=0.9")
declare -A BUSY
i=0
while [ $i -lt ${#Q[@]} ]; do
  for g in 2 3 4 5 6 7; do
    [ $i -ge ${#Q[@]} ] && break
    pid=${BUSY[$g]:-}; [ -n "$pid" ] && kill -0 $pid 2>/dev/null && continue
    m1=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$m1" -lt 1000 ] || continue
    sleep 60
    m2=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$m2" -lt 1000 ] || continue
    set -- ${Q[$i]}; tag=sw_$1; shift
    echo "$(date +%T) launch $tag on GPU $g $*" >> status.log
    nohup ./launch.sh $tag $g 120 "$@" > /dev/null 2>&1 &
    BUSY[$g]=$!; i=$((i+1)); sleep 90
  done
  sleep 30
done
wait; echo "$(date +%T) SWEEP ALL DONE" >> status.log
