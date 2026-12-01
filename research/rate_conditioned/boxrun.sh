#!/bin/bash
# boxrun.sh NAME CKPT : base + 8 rate variants of the 5-day box rollout
cd /mnt/nvme_stage2/procsweep/rk
python3 box5d.py $2 box/$1_base.npz 2>&1 | grep wrote
for p in CHEM NUCL COAG COND; do for k in 0.9 1.1; do s=$(echo $p | tr A-Z a-z)$( [ $k = 1.1 ] && echo 11 || echo 09 )
  env PROC_SCALE_$p=$k python3 box5d.py $2 box/$1_$s.npz 2>&1 | grep wrote; done; done
