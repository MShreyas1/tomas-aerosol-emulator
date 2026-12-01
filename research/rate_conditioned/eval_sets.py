"""eval_sets.py MODEL.. : held-out rows of EVERY scenario set (ds/rk2_test: states from <set>_test, numerical labels at k=1 and k), one 6-h step, raw network.
Groups = chunks of one rate vector. Per set and per rate-size bin (max |ln k|): (a) response error: rms over groups and bands of ln[pred(k)/pred(1)] - ln[yk/yb]
divided by the rms true response, bands N<10, N10-100 (b) accuracy AT rate k: rms ln(pred/true) for N>100 nm and M>100 nm class totals. traj = states along k-trajectories."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator'); sys.path.insert(0, '.')
import evalcore as EC, rkmodels
g = lambda k: np.load(f'ds/rk2_test_{k}.npy'); s, c, yk, yb = (torch.from_numpy(g(k)).cuda() for k in ('s', 'c', 'yp', 'yb')); sid, ts = g('setid'), g('tstep'); SETS = np.load('ds/rk2_sets.npy'); lnk = c[:, 16:].cpu().numpy()
dp = (EC.DP * 1e9).cpu().numpy(); B = [dp < 10, (dp >= 10) & (dp < 100), dp >= 100]
def NM(y): lN, lM, _ = EC.raw(y); return lN.exp().double().cpu().numpy(), lM.exp().double().cpu().numpy()
Nk, Mk = NM(yk); Nb, Mb = NM(yb); key = np.round(np.c_[sid, ts, lnk], 4); _, gi = np.unique(key, axis=0, return_inverse=True)
def agg(N, M): return np.array([[N[gi == j][:, b].sum() for b in B] + [M[gi == j][:, B[2]].sum()] for j in range(gi.max() + 1)])
Tk, Tb = agg(Nk, Mk), agg(Nb, Mb); gset = np.array([sid[gi == j][0] for j in range(gi.max() + 1)]); gmax = np.array([np.abs(lnk[gi == j][0]).max() for j in range(gi.max() + 1)]); gtraj = np.array([ts[gi == j][0] > 0 for j in range(gi.max() + 1)])
for ck in sys.argv[1:]:
    net = rkmodels.load(ck); c1 = c.clone(); c1[:, 16:] = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        f = lambda cc: torch.cat([net(s[i:i+16384], cc[i:i+16384]).float() for i in range(0, s.shape[0], 16384)]); Pk, P1 = agg(*NM(f(c))), agg(*NM(f(c1)))
    er = np.log(Pk[:, :2] / P1[:, :2]) - np.log(Tk[:, :2] / Tb[:, :2]); tr = np.log(Tk[:, :2] / Tb[:, :2]); ea = np.log(Pk[:, 2:] / Tk[:, 2:])
    ok = np.isfinite(er).all(1) & np.isfinite(tr).all(1) & np.isfinite(ea).all(1)
    def row(m): m = m & ok; return f'{int(m.sum()):3d} groups | response err frac {np.sqrt((er[m]**2).mean() / max((tr[m]**2).mean(), 1e-30)):.3f} | at rate k: N>100 rms {100*np.sqrt((ea[m, 0]**2).mean()):5.2f}%  M>100 rms {100*np.sqrt((ea[m, 1]**2).mean()):5.2f}%'
    print(f'=== {ck}   ({int(ok.sum())}/{len(ok)} groups finite)')
    for lab, m in (('ALL', np.ones_like(ok)), ('pair states', ~gtraj), ('trajectory states', gtraj), ('|ln k| < ln 2', gmax < np.log(2)), ('ln 2 .. ln 10', (gmax >= np.log(2)) & (gmax < np.log(10))), ('ln 10 .. ln 100', gmax >= np.log(10))): print(f'  {lab:18s} {row(m)}')
    for i, nm in enumerate(SETS): print(f'  {nm:18s} {row(gset == i)}')
