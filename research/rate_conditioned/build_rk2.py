"""build_rk2.py : raw2/part*.npz -> ds/rk2_{train,test}_{s,c,yp,yb,k,setid,tstep}.npy (+ rk2b_* = the same states with ln k = 0 and the k=1 label as yp)."""
import sys, glob, numpy as np, torch
sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src'); import spec_common as SC
Z = [np.load(f) for f in sorted(glob.glob('raw2/part*.npz'))]; A = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k != 'sets'}; np.save('ds/rk2_sets.npy', Z[0]['sets'])
g = lambda k, m: torch.from_numpy(A[k][m]).cuda().double()
for split, m in (('train', A['istest'] == 0), ('test', A['istest'] == 1)):
    s, cc = SC.make_input(*(g(k, m) for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13')))
    yp = SC.norm.norm_state(SC.state_log(g('Nk2', m), g('Mk2', m), g('H2', m), g('S2', m))); yb = SC.norm.norm_state(SC.state_log(g('Nk2b', m), g('Mk2b', m), g('H2b', m), g('S2b', m)))
    c = torch.cat([cc[:, 0, :3], cc[:, :, 3], torch.from_numpy(A['lnk'][m]).cuda()], 1); assert all(torch.isfinite(x).all() for x in (s, c, yp, yb))
    c0 = c.clone(); c0[:, 16:] = 0
    for nm, arrs in (('rk2', (('s', s), ('c', c), ('yp', yp), ('yb', yb))), ('rk2b', (('s', s), ('c', c0), ('yp', yb)))):
        for k, v in arrs: np.save(f'ds/{nm}_{split}_{k}.npy', v.float().cpu().numpy())
        np.save(f'ds/{nm}_{split}_k.npy', A['cls'][m])
    np.save(f'ds/rk2_{split}_setid.npy', A['setid'][m]); np.save(f'ds/rk2_{split}_tstep.npy', A['tstep'][m])
    print(split, int(m.sum()), 'rows; per set', np.bincount(A['setid'][m]).tolist())
