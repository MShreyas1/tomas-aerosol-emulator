"""build_rk.py : raww/part*.npz -> ds/rk_{train,test}_{s,c,yp,k}.npy. c = the 16 standard cond channels + ln k (chem, nucl, coag, cond).
Split by capture file: the last capture of every label dir (cap_c0007) is test, as in the existing sets. Normalisation = the emulators' stored stats (not refit)."""
import sys, glob, os, numpy as np, torch
sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src')
import spec_common as SC
Z = [np.load(f) for f in sorted(glob.glob('raww/part*.npz'))]; files = Z[0]['files']
A = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k != 'files'}
is_test = np.array([os.path.basename(f) == 'cap_c0007.npz' for f in files])[A['fid']]
g = lambda k, m: torch.from_numpy(A[k][m]).cuda().double()
for split, m in (('train', ~is_test), ('test', is_test)):
    s, cc = SC.make_input(*(g(k, m) for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13')))
    yp = SC.norm.norm_state(SC.state_log(g('Nk2', m), g('Mk2', m), g('H2', m), g('S2', m)))
    c = torch.cat([cc[:, 0, :3], cc[:, :, 3], torch.from_numpy(A['lnk'][m]).cuda()], 1)
    assert torch.isfinite(s).all() and torch.isfinite(c).all() and torch.isfinite(yp).all()
    for k, v in (('s', s), ('c', c), ('yp', yp)): np.save(f'ds/rkw_{split}_{k}.npy', v.float().cpu().numpy())
    np.save(f'ds/rkw_{split}_k.npy', A['cls'][m]); np.save(f'ds/rkw_{split}_lnk.npy', A['lnk'][m])
    print(split, int(m.sum()), 'cells; s', tuple(s.shape), 'c', tuple(c.shape), 'classes', np.bincount(A['cls'][m]).tolist(), 'dirs', len({os.path.dirname(files[i]) for i in np.unique(A['fid'][m])}))
    print('  c sample', np.round(c[0].cpu().numpy(), 3)); print('  target-input rms (normalised) by block N,M,gas:', [round(float((yp - s)[:, a:b].pow(2).mean().sqrt()), 4) for a, b in ((0, 40), (40, 80), (80, 82))])
