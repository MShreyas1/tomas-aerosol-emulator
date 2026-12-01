"""eval_break.py CKPT.. : wide falsifier broken down by process and k: rms ln-response error over (captures, classes) for N bands <10,10-30,30-50,50-100 and gas H, vs rms true response."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator'); sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src'); sys.path.insert(0, '.')
import evalcore as EC, spec_common as SC, rkmodels
Z = np.load('eval_set_wide.npz'); dp = (EC.DP * 1e9).cpu().numpy(); edges = [0, 10, 30, 50, 100]; BM = [(dp >= lo) & (dp < hi) for lo, hi in zip(edges[:-1], edges[1:])]
bands = lambda N, H: np.array([N[:, m].sum() for m in BM] + [H.sum()]); T = sorted({'/'.join(k.split('/')[:2]) for k in Z.files})
for ck in sys.argv[1:]:
    net = rkmodels.load(ck); print('===', ck, ' columns: rms |ln emu - ln phys| of the response for N<10, 10-30, 30-50, 50-100, H   (rms true response in brackets)')
    def emu(t, lnk):
        g = lambda k: torch.from_numpy(Z[f'{t}/{k}']).cuda().double(); s, cc = SC.make_input(*(g(k) for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13')))
        c = torch.cat([cc[:, 0, :3], cc[:, :, 3], torch.tensor(lnk, device='cuda', dtype=torch.float32)[None].expand(s.shape[0], 4)], 1)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): p = net(s, c).float()
        lN, lM, gas = EC.raw(p); return bands(lN.exp().double().cpu().numpy(), gas[:, 0].exp().double().cpu().numpy())
    for i, p in enumerate(('chem', 'nucl', 'coag', 'cond')):
        for k in (0.01, 0.1, 10.0, 100.0):
            E = []; R = []
            for t in T:
                pb = bands(Z[f'{t}/base/N'].astype(np.float64), Z[f'{t}/base/H'].astype(np.float64)); lnk = [0.] * 4; lnk[i] = np.log(k)
                pr = np.log(bands(Z[f'{t}/{p}_{k}/N'].astype(np.float64), Z[f'{t}/{p}_{k}/H'].astype(np.float64)) / pb); er = np.log(emu(t, lnk) / emu(t, [0.] * 4)); E.append(er - pr); R.append(pr)
            E = np.sqrt((np.array(E) ** 2).mean(0)); R = np.sqrt((np.array(R) ** 2).mean(0))
            print(f'  {p} x{k:<5} ' + ' '.join(f'{e:5.2f} ({r:5.2f})' for e, r in zip(E, R)))
