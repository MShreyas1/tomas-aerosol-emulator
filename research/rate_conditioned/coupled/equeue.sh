#!/bin/bash
# equeue.sh NAME CKPT GPUS... : base + 8 rate variants of the 30-day emulated coupled run for student NAME, spread over the given GPUs (sequential per GPU)
cd /mnt/nvme_stage2/procsweep; N=$1; CK=$2; shift 2; G=("$@"); i=0
V=("base" "chem11 PROC_SCALE_CHEM=1.1" "chem09 PROC_SCALE_CHEM=0.9" "coag11 PROC_SCALE_COAG=1.1" "coag09 PROC_SCALE_COAG=0.9" "cond11 PROC_SCALE_COND=1.1" "cond09 PROC_SCALE_COND=0.9" "nucl11 PROC_SCALE_NUCL=1.1" "nucl09 PROC_SCALE_NUCL=0.9")
for gi in "${!G[@]}"; do
  ( for vi in "${!V[@]}"; do [ $((vi % ${#G[@]})) -eq $gi ] || continue; set -- ${V[$vi]}; v=$1; shift; ./launch_e.sh e_${N}_$v ${G[$gi]} 120 $CK "$@"; done ) &
done; wait; echo "$(date +%T) EQUEUE $N DONE" >> status.log
