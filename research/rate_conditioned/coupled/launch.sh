#!/bin/bash
# launch.sh TAG GPU NSTEPS [PROC_SCALE_X=v ...]: resume the cesm_numerical linking from the day-420 physics state for NSTEPS 6-h steps.
set -u
T=$1; G=$2; NS=$3; shift 3
R=/mnt/nvme_stage2/procsweep/repo; D=$R/runs/$T; mkdir -p $D; cd $D
[ -f coupled_state_${T}_ckpt.npz ] || cp /mnt/nvme_stage2/procsweep/state_d420.npz coupled_state_${T}_ckpt.npz
NH=$(( (1679 + 1 + NS) * 6 ))
env "$@" FRAME3D=0 python3 $R/src/run_prod.py --gpu $G --preset cesm_numerical --out-tag $T --resume 1 --n-hours $NH \
  --inj-so2 6 --inj-lat 30 --inj-lon 180 --inj-hpa 55 --inj-mirror 1 --inj-zonal 0 > run.log 2>&1
echo "$T exit $? $(date +%T)" >> /mnt/nvme_stage2/procsweep/status.log
