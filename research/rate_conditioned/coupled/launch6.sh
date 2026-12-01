#!/bin/bash
# launch6.sh NAME GPU NSTEPS [PROC_SCALE_X=v ...]: continue sweep run sw_NAME (state at step 1799, day 30) for NSTEPS more 6-h steps as tag s6_NAME.
set -u
N=$1; G=$2; NS=$3; shift 3; T=s6_$N
R=/mnt/nvme_stage2/procsweep/repo; D=$R/runs/$T; mkdir -p $D; cd $D
[ -f coupled_state_${T}_ckpt.npz ] || cp $R/runs/sw_$N/coupled_state_sw_${N}_ckpt.npz coupled_state_${T}_ckpt.npz
NH=$(( (1799 + 1 + NS) * 6 ))
echo "seed: deterministic physics; args: $T gpu $G nsteps $NS $*" > config_snapshot.txt
env "$@" FRAME3D=0 python3 $R/src/run_prod.py --gpu $G --preset cesm_numerical --out-tag $T --resume 1 --n-hours $NH \
  --inj-so2 6 --inj-lat 30 --inj-lon 180 --inj-hpa 55 --inj-mirror 1 --inj-zonal 0 > run.log 2>&1
echo "$T exit $? $(date +%T)" >> /mnt/nvme_stage2/procsweep/status.log
