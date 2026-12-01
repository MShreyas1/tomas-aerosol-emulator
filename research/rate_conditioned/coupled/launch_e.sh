#!/bin/bash
# launch_e.sh TAG GPU NSTEPS STUDENT [PROC_SCALE_X=v ...]: EMULATED microphysics (1-yr-gate config: cesm_met_emulated, emulator-only routing 0.3 %, nuc gas, radem gen4)
# resumed from the same day-420 numerical state as the sw_* numerical sweep, for NSTEPS 6-h steps. Rates reach the student, the chem projection and the routed physics cells.
set -u
T=$1; G=$2; NS=$3; ST=$4; shift 4
R=/mnt/nvme_stage2/procsweep/repo; D=$R/runs/$T; mkdir -p $D; cd $D
[ -f coupled_state_${T}_ckpt.npz ] || cp /mnt/nvme_stage2/procsweep/state_d420.npz coupled_state_${T}_ckpt.npz
NH=$(( (1679 + 1 + NS) * 6 ))
echo "tag $T gpu $G nsteps $NS student $ST env $* (deterministic; no seed)" > config_snapshot.txt
env "$@" FRAME3D=0 EMU_PHYS_TOP=0.003 EMU_PHYS_NUM=0 EMU_ONLINE_CORR=0 EMU_TRIAGE=0 EMU_CHEM_GAS=nuc EMU_STUDENT=$ST python3 $R/src/run_prod.py --gpu $G --preset cesm_met_emulated --out-tag $T --resume 1 --n-hours $NH \
  --radem-ckpt /mnt/nvme_stage/aide_sai_emulated/radem_gen4_f09 --radem-hr-guard 100 --radem-retry 1 --radem-phys-fallback 20 \
  --inj-so2 6 --inj-lat 30 --inj-lon 180 --inj-hpa 55 --inj-mirror 1 --inj-zonal 0 > run.log 2>&1
echo "$T exit $? $(date +%T)" >> /mnt/nvme_stage2/procsweep/status.log
