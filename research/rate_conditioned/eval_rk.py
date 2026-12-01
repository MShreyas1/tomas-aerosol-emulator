"""eval_rk.py CKPT [--quiet] : falsifier for the rate-conditioned 6-h emulator on eval_set.npz (held-out benchmark states), RAW network one step.
(a) k=1 accuracy: class-total error per size band vs physics. (b) rate response: ln[X(k)/X(1)] emulator vs physics per band, each process at x0.5/0.9/1.1/2.
Score = rms over (capture, class, process, k, band) of (emu response - phys response) / rms of phys response (1.0 = no response at all, e.g. r7a)."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator'); sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src')
import simple_models as SM, evalcore as EC, spec_common as SC
ck = sys.argv[1]; quiet = '--quiet' in sys.argv; sys.path.insert(0, '/mnt/nvme_stage2/procsweep/rk'); import rkmodels; net = rkmodels.load(ck); nc = 20
Z = np.load('eval_set.npz'); dp = (EC.DP * 1e9).cpu().numpy(); edges = [0, 10, 30, 50, 100, 200, 400, 800, 1e9]; BM = [(dp >= lo) & (dp < hi) for lo, hi in zip(edges[:-1], edges[1:])]
PROCS = ('chem', 'nucl', 'coag', 'cond'); KS = (0.5, 0.9, 1.1, 2.0)
def bands(N, M, H): return np.array([N[:, m].sum() for m in BM] + [M[:, m].sum() for m in BM] + [H.sum()])
def emu(t, lnk):
    g = lambda k: torch.from_numpy(Z[f'{t}/{k}']).cuda().double()
    s, cc = SC.make_input(*(g(k) for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13'))); c = torch.cat([cc[:, 0, :3], cc[:, :, 3]], 1)
    if nc == 20: c = torch.cat([c, torch.tensor(lnk, device='cuda', dtype=torch.float32)[None].expand(c.shape[0], 4)], 1)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): p = net(s, c).float()
    lN, lM, gas = EC.raw(p); return bands(lN.exp().double().cpu().numpy(), lM.exp().double().cpu().numpy(), gas[:, 0].exp().double().cpu().numpy())
num = den = 0.; e1 = []
print(f'=== {ck}  (n_cond {nc})   bands: <10 10-30 30-50 50-100 100-200 200-400 400-800 >800 nm')
for t in sorted({'/'.join(k.split('/')[:2]) for k in Z.files}):
    pb = bands(Z[f'{t}/base/N'].astype(np.float64), Z[f'{t}/base/M'].astype(np.float64), Z[f'{t}/base/H'].astype(np.float64)); eb = emu(t, [0, 0, 0, 0])
    err = 100 * (eb / pb - 1); e1.append(err)
    print(f'{t:24s} k=1 error %  N ' + ' '.join(f'{v:+6.2f}' for v in err[:8]) + ' | M ' + ' '.join(f'{v:+6.2f}' for v in err[8:16]) + f' | H {err[16]:+6.2f}')
    for i, p in enumerate(PROCS):
        for k in KS:
            lnk = [0.] * 4; lnk[i] = np.log(k); pr = np.log(bands(*(Z[f'{t}/{p}_{k}/{q}'].astype(np.float64) for q in 'NMH')) / pb); er = np.log(emu(t, lnk) / eb)
            w = np.r_[np.ones(4), np.zeros(4), np.zeros(8), 1.0]      # score on the bands that respond at 6 h: number < 100 nm and gas H2SO4
            num += (w * (er - pr) ** 2).sum(); den += (w * pr ** 2).sum()
            if not quiet and k in (0.5, 2.0):
                f = lambda x: ' '.join(f'{100*(np.exp(v)-1):+7.1f}' for v in x)
                print(f'   {p} x{k:<3}  N<100nm phys {f(pr[:4])} | emu {f(er[:4])}   H phys {100*(np.exp(pr[16])-1):+7.1f} emu {100*(np.exp(er[16])-1):+7.1f}')
e1 = np.abs(np.array(e1))
print(f'SCORE response error fraction {np.sqrt(num/den):.3f}   | k=1 mean |err| %: N<10 {e1[:,0].mean():.2f}  N 10-100 {e1[:,1:4].mean():.2f}  N>100 {e1[:,4:8].mean():.2f}  M<100 {e1[:,8:12].mean():.2f}  M>100 {e1[:,12:16].mean():.2f}  H {e1[:,16].mean():.2f}')
