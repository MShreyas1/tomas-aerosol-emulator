#!/bin/bash
# gate_e.sh TAG GPU_INJ GPU_CTRL STUDENT NDAYS : the 1-year-gate configuration (fresh start 1996-01-01, benchmark scenario, emulator-only 0.3 % routing, nuc gas, radem gen4)
# run from the patched repo copy for NDAYS, inj + ctrl arms. Output /mnt/nvme_stage2/procsweep/gate/TAG_{inj,ctrl}.
T=$1; GI=$2; GC=$3; ST=$4; ND=$5; R=/mnt/nvme_stage2/procsweep/repo; D=/mnt/nvme_stage2/procsweep/gate
for arm in inj ctrl; do INJ=6; G=$GI; [ $arm = ctrl ] && { INJ=0; G=$GC; }
  mkdir -p $D/${T}_$arm; cd $D/${T}_$arm; echo "student $ST days $ND gpu $G (deterministic, no seed)" > config_snapshot.txt
  ( env FRAME3D=0 EMU_PHYS_TOP=0.003 EMU_PHYS_NUM=0 EMU_ONLINE_CORR=0 EMU_TRIAGE=0 EMU_CHEM_GAS=nuc EMU_STUDENT=$ST python3 $R/src/run_prod.py --gpu $G --preset cesm_met_emulated --out-tag ${T}_$arm --n-hours $((ND*24)) --ckpt-every-frames 60 \
      --radem-ckpt /mnt/nvme_stage/aide_sai_emulated/radem_gen4_f09 --radem-hr-guard 100 --radem-retry 1 --radem-phys-fallback 20 --inj-so2 $INJ --inj-lat 30 --inj-lon 180 --inj-hpa 55 --inj-mirror 1 --inj-zonal 0 > run.log 2>&1
    echo "gate ${T}_$arm exit $? $(date +%T)" >> /mnt/nvme_stage2/procsweep/status.log ) &
done; wait
