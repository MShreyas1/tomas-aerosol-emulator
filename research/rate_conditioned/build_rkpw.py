"""build_rkp.py : rawpw/part*.npz -> ds/rkpw_{train,test}_{s,c,yp,yb,k}.npy (yb = k=1 label of the same cell) + ds/rkpw_resp_rms.npy = per-channel rms of the
normalised response (yp - yb) over occupied bins of the TRAIN split (used only to scale the response loss)."""
import sys, glob, os, numpy as np, torch
sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src')
import spec_common as SC
Z = [np.load(f) for f in sorted(glob.glob('rawpw/part*.npz'))]; files = Z[0]['files']
A = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k != 'files'}
is_test = np.array([os.path.basename(f) == 'cap_c0007.npz' for f in files])[A['fid']]
g = lambda k, m: torch.from_numpy(A[k][m]).cuda().double()
for split, m in (('train', ~is_test), ('test', is_test)):
    s, cc = SC.make_input(*(g(k, m) for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13')))
    yp = SC.norm.norm_state(SC.state_log(g('Nk2', m), g('Mk2', m), g('H2', m), g('S2', m))); yb = SC.norm.norm_state(SC.state_log(g('Nk2b', m), g('Mk2b', m), g('H2b', m), g('S2b', m)))
    c = torch.cat([cc[:, 0, :3], cc[:, :, 3], torch.from_numpy(A['lnk'][m]).cuda()], 1)
    assert all(torch.isfinite(x).all() for x in (s, c, yp, yb))
    for k, v in (('s', s), ('c', c), ('yp', yp), ('yb', yb)): np.save(f'ds/rkpw_{split}_{k}.npy', v.float().cpu().numpy())
    np.save(f'ds/rkpw_{split}_k.npy', A['cls'][m])
    if split == 'train':
        occ = (g('Nk2b', m) > 1e-5) & (g('Nk2', m) > 1e-5); occ2 = torch.cat([occ, occ], 1).float(); d = (yp - yb)[:, :80]
        rms = torch.sqrt((d ** 2 * occ2).sum(0) / occ2.sum(0).clamp(min=1)); np.save('ds/rkpw_resp_rms.npy', rms.float().cpu().numpy())
        print('response rms (normalised log units) N bins 0,5,..:', np.round(rms[0:40:5].cpu().numpy(), 5)); print('                                 M bins 0,5,..:', np.round(rms[40:80:5].cpu().numpy(), 5))
        print('norm std of ln N per bin 0,5,..:', np.round((SC.norm.norm_state(torch.ones(1, 82).cuda()) - SC.norm.norm_state(torch.zeros(1, 82).cuda()))[0, 0:40:5].cpu().numpy() ** -1, 3))
    print(split, int(m.sum()), 'cells')
