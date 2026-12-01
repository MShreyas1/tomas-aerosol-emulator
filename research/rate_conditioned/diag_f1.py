"""diag_f1.py F_CKPT : on numerical TRAJECTORY states (ds/rkt_test + rkt_train single-process chem/cond/nucl groups): does the direct net at k=1 reproduce the k=1 label
of a state that was produced by a k != 1 run, or does it infer the rate from the state? Class-total N<10 nm: ln[F(k)/yk], ln[F(1)/yb], and true vs predicted response."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator'); sys.path.insert(0, '.')
import evalcore as EC, rkmodels
net = rkmodels.load(sys.argv[1]); r7 = rkmodels.load('/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt'); dp = (EC.DP * 1e9).cpu().numpy(); sm = dp < 10
for split in ('test', 'train'):
    g = lambda k: torch.from_numpy(np.load(f'ds/rkt_{split}_{k}.npy')).cuda(); s, c, yk, yb = g('s'), g('c'), g('yp'), g('yb'); key = np.round(c[:, 16:].cpu().numpy(), 4)
    c1 = c.clone(); c1[:, 16:] = 0
    with torch.no_grad():
        f = lambda m, cc: torch.cat([m(s[i:i+16384], cc[i:i+16384]).float() for i in range(0, s.shape[0], 16384)])
        Fk, F1, B = f(net, c), f(net, c1), f(r7, c1)
    N = lambda y: EC.raw(y)[0].exp().double().cpu().numpy()[:, sm].sum(1)
    nk, nb, fk, f1, b = N(yk), N(yb), N(Fk), N(F1), N(B)
    for u in np.unique(key, axis=0):
        if (u != 0).sum() != 1 or abs(u).max() < 0.3: continue
        m = (key == u).all(1); p = 'chem nucl coag cond'.split()[int(np.nonzero(u)[0][0])]
        print(f'{split} {p} x{np.exp(u[u != 0][0]):7.3g} n={m.sum():6d}: true response ln(yk/yb) {np.log(nk[m].sum()/nb[m].sum()):+6.2f} | F(k)/F(1) {np.log(fk[m].sum()/f1[m].sum()):+6.2f} | F(k) err {np.log(fk[m].sum()/nk[m].sum()):+5.2f}  F(1) err {np.log(f1[m].sum()/nb[m].sum()):+5.2f}  r7a err {np.log(b[m].sum()/nb[m].sum()):+5.2f}')
