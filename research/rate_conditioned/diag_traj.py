"""diag_traj.py : on held-out TRAJECTORY states (ds/rkt_test: states reached by numerical runs at perturbed rates), one 6-h step, by regime:
(a) r7a's own k=1 error on those states (r7a(s) vs numerical k=1 label yb), (b) the response net's error (D vs yk - yb), (c) total (r7a + D vs yk).
Metric: class-total ln ratio pred/true for N<10, N10-50, N>50 nm and M>400 nm, rms over the capture groups (chunks of one rate vector)."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator'); sys.path.insert(0, '.')
import evalcore as EC, rkmodels
g = lambda k: torch.from_numpy(np.load(f'ds/rkt_test_{k}.npy')).cuda(); s, c, yk, yb = g('s'), g('c'), g('yp'), g('yb'); lnk = c[:, 16:].cpu().numpy()
m = rkmodels.load(sys.argv[1]); dp = (EC.DP * 1e9).cpu().numpy(); BM = [dp < 10, (dp >= 10) & (dp < 50), dp >= 50]
with torch.no_grad():
    B = torch.cat([m.base(s[i:i+16384], c[i:i+16384, :16]).float() for i in range(0, s.shape[0], 16384)]); D = torch.cat([m.dnet(s[i:i+16384], c[i:i+16384]).float() for i in range(0, s.shape[0], 16384)])
def q(y):
    lN, lM, _ = EC.raw(y); N = lN.exp().double().cpu().numpy(); M = lM.exp().double().cpu().numpy(); return N, M
def agg(y, sel):
    N, M = q(y); return np.array([N[sel][:, b].sum() for b in BM] + [M[sel][:, dp >= 400].sum()])
key = np.round(lnk, 4); uniq = np.unique(key, axis=0); single = [u for u in uniq if (u != 0).sum() == 1]
print('regime (single-process trajectories): n groups | rms ln error  N<10  N10-50  N>50  M>400 | (a) r7a at k=1 on these states | (b) response net | (c) total at k')
for pi, p in enumerate(('chem', 'nucl', 'coag', 'cond')):
    for lo, hi, lab in ((-4.7, -1.5, 'x0.01-0.2'), (-1.5, 0, 'x0.2-1'), (0, 1.5, 'x1-5'), (1.5, 4.7, 'x5-100')):
        us = [u for u in single if u[pi] != 0 and lo <= u[pi] < hi]
        if not us: continue
        Ea, Eb, Ec = [], [], []
        for u in us:
            sel = (key == u).all(1); tb, tk = agg(yb, sel), agg(yk, sel)
            Ea.append(np.log(agg(B, sel) / tb)); Eb.append(np.log(agg(yb + D, sel) / tk)); Ec.append(np.log(agg(B + D, sel) / tk))
        f = lambda E: ' '.join(f'{x:5.2f}' for x in np.sqrt((np.array(E) ** 2).mean(0)))
        print(f'  {p} {lab:10s} {len(us):3d} | (a) {f(Ea)} | (b) {f(Eb)} | (c) {f(Ec)}')
