"""emu6h.py STUDENT_CKPT OUT : 5-day box rollout (20 x 6 h) of the deployed 6-h student (network + chem projection, emulator-only, no physics routing)
on the same held-out cells as sizedist.py (cme_inj_d690 c0003, RandomState(2) selection). Saves per-bin N, M after 6 h and 5 d."""
import os, sys, time, numpy as np, torch
ck, out = sys.argv[1], sys.argv[2]
os.environ.update(EMU_STUDENT=ck, EMU_LOSTFIX='1', EMU_SDPA='1', EMU_CHEM_GAS='nuc', EMU_TRIAGE='0',
                  EMU_CKPT='/data/tomas-jax-output/emulator_growth_20261110/main_g03/stage_K24.pt',
                  EMU_NORM='/data/tomas-jax-output/emulator_v1/foundation_mlp180/norm_stats.npz')
R = '/home/ubuntu/AIDE-SAI-main/src'; sys.path[:0] = [R, R + '/microphysics']
import tomas_emulator as E
z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz'); Rz = {}
Tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to('cuda').double()
for c, n in (('PLUME', 4000), ('BELT', 10000), ('RAND', 10000)):
    Ncell = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Ncell, min(Ncell, n), replace=False))
    g = lambda k: Tt(z[f'{c}__{k}'][sl])
    N, M, H, S = g('Nk'), g('Mk'), g('H'), g('S'); env = [g(k) for k in ('T', 'P', 'RH', 'OH13')]; OHbar = g('OHbar')
    print(c, 'shapes', tuple(N.shape), tuple(env[3].shape), flush=True)
    for t in range(20):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        N, M, H, S = E.emulate_cells(N, M, H, S, *env, OHbar=OHbar)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        if t == 0: Rz[f'{c}_6h_N'] = N.cpu().numpy(); Rz[f'{c}_6h_M'] = M.cpu().numpy(); Rz[f'{c}_6h_H'] = H.cpu().numpy()
    Rz[f'{c}_5d_N'] = N.cpu().numpy(); Rz[f'{c}_5d_M'] = M.cpu().numpy(); Rz[f'{c}_5d_H'] = H.cpu().numpy()
    print(c, 'finite', bool(torch.isfinite(N).all()), f'last step {dt*1e3:.0f} ms for {N.shape[0]} cells', flush=True)
np.savez(out, **Rz)
