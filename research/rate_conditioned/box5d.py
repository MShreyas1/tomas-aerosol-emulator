"""box5d.py STUDENT_CKPT OUT : 5-day box rollout (20 x 6 h) of the DEPLOYED emulator step (network + chem projection, EMU_CHEM_GAS=nuc, emulator-only) from the
patched repo copy; process rates from PROC_SCALE_* in the environment. Same held-out cells as phys5d.py."""
import os, sys, numpy as np, torch
ck, out = sys.argv[1], sys.argv[2]
if ck.startswith('hybrid:'): os.environ['EMU_RATE_NET'] = ck; ck = '/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt'
if ck.startswith('combo:'): os.environ['EMU_RATE_NET'] = ck[6:]; ck = '/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt'
os.environ.update(EMU_STUDENT=ck, EMU_LOSTFIX='1', EMU_SDPA='1', EMU_CHEM_GAS='nuc', EMU_TRIAGE='0',
                  EMU_CKPT='/data/tomas-jax-output/emulator_growth_20261110/main_g03/stage_K24.pt', EMU_NORM='/data/tomas-jax-output/emulator_v1/foundation_mlp180/norm_stats.npz')
R = '/mnt/nvme_stage2/procsweep/repo/src'; sys.path[:0] = [R, R + '/microphysics']
import tomas_emulator as E
z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz'); Rz = {}
Tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to('cuda').double()
BN = [int(x) for x in os.environ.get('BOX_N', '4000,10000,10000').split(',')]
for c, n in zip(('PLUME', 'BELT', 'RAND'), BN):
    Nc = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Nc, min(Nc, n), replace=False)); g = lambda k: Tt(z[f'{c}__{k}'][sl])
    N, M, H, S = g('Nk'), g('Mk'), g('H'), g('S'); env = [g(k) for k in ('T', 'P', 'RH', 'OH13')]; OHbar = g('OHbar')
    for t in range(20):
        N, M, H, S = E.emulate_cells(N, M, H, S, *env, OHbar=OHbar)
        if t in (0, 19):
            h = '6h' if t == 0 else '5d'; Rz[f'{c}_{h}_N'] = N.cpu().numpy(); Rz[f'{c}_{h}_M'] = M.cpu().numpy(); Rz[f'{c}_{h}_H'] = H.cpu().numpy()
    assert torch.isfinite(N).all() and torch.isfinite(M).all()
np.savez(out, **Rz); print('wrote', out, {k: os.environ[k] for k in os.environ if k.startswith('PROC_SCALE')})
