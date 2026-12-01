"""resp_eval.py CKPT.. : response-loss value on the held-out paired TEST split (ds/rkp_test), fp32. A network with no k response scores sum_b w_b * true^2/rms^2 (printed as 'null')."""
import sys, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator')
import simple_models as SM, evalcore as EC
g = lambda k: torch.from_numpy(np.load(f'ds/rkp_test_{k}.npy')).cuda(); s, c, yk, yb = g('s'), g('c'), g('yp'), g('yb'); RMS = torch.from_numpy(np.load('ds/rkp_resp_rms.npy')).cuda().clamp(min=1e-5)
lNb, lMb, _ = EC.raw(yb); lNk, _, _ = EC.raw(yk); occ = ((lNb.exp() > EC.NEPS) & (lNk.exp() > EC.NEPS)).float(); Mb = lMb.exp() * occ
w = 0.5 * Mb / Mb.sum(1, keepdim=True).clamp(min=1e-30) + 0.5 * occ / occ.sum(1, keepdim=True).clamp(min=1); w = torch.cat([w, w], 1); t = (yk - yb)[:, :80] / RMS
big = torch.zeros(80, device='cuda'); big[21:40] = 1; big[61:80] = 1      # bins >= 21 (dry Dp > ~100 nm)
print(f'null (no response): all {float((w * t ** 2).sum(1).mean()):.4f}  bins>=21 {float((w * big * t ** 2).sum(1).mean()):.4f}')
for ck in sys.argv[1:]:
    sd = torch.load(ck, map_location='cuda'); sd = sd.get('model', sd); net = SM.PackTF(256, 4, 4, 4, 2, n_cond=20).cuda(); net.load_state_dict(sd); net.eval(); c1 = c.clone(); c1[:, 16:] = 0; E = []
    with torch.no_grad():
        for i in range(0, s.shape[0], 16384): E.append((net(s[i:i+16384], c[i:i+16384]) - net(s[i:i+16384], c1[i:i+16384]))[:, :80])
    e = torch.cat(E) / RMS - t; print(f'{ck}: all {float((w * e ** 2).sum(1).mean()):.4f}  bins>=21 {float((w * big * e ** 2).sum(1).mean()):.4f}')
