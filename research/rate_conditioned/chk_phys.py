"""routed-physics check: tomas_emulator.physics_cells under PROC_SCALE_* (preset knobs EMU_PHYS_EXACT=1, coag_pack) vs my split loop at the same rate (eval_set.npz, plume cells)."""
import os, sys, numpy as np, torch
v = sys.argv[1]
os.environ.update(EMU_STUDENT='/mnt/nvme_stage2/procsweep/rk/ckpt/rk_b/final.pt', EMU_LOSTFIX='1', EMU_SDPA='1', EMU_CHEM_GAS='nuc', EMU_TRIAGE='0', EMU_PHYS_EXACT='1', EMU_PHYS_TOP='0.003', EMU_PHYS_NUM='0',
                  EMU_CKPT='/data/tomas-jax-output/emulator_growth_20261110/main_g03/stage_K24.pt', EMU_NORM='/data/tomas-jax-output/emulator_v1/foundation_mlp180/norm_stats.npz')
R = '/mnt/nvme_stage2/procsweep/repo/src'; sys.path[:0] = [R, R + '/microphysics']
import tomas_emulator as E
Z = np.load('eval_set.npz'); z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz'); t = 'cme_inj_d690/PLUME'
sl = np.sort(np.random.RandomState(2).choice(z['PLUME__idx'].shape[0], 3981, replace=False)); T = lambda k: torch.from_numpy(z[f'PLUME__{k}'][sl].astype(np.float64)).cuda()
r = E.physics_cells(T('Nk'), T('Mk'), T('H'), T('S'), T('T'), T('P'), T('RH'), z['PLUME__OHsub'][sl].T.astype(np.float64)); N = r[0].cpu().numpy()
for ref in ('base', v): print(f'physics_cells vs loop[{ref}]: N sum {N.sum()/Z[f"{t}/{ref}/N"].astype(np.float64).sum()-1:+.3e}  N(10-100nm bins 8..18) {N[:, 8:18].sum()/Z[f"{t}/{ref}/N"][:, 8:18].astype(np.float64).sum()-1:+.3e}')
