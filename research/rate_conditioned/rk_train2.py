#!/usr/bin/env python3
"""rk_train2.py = rk_train.py + RESPONSE LOSS (--wresp, --respn): every step a batch of PAIRED rows from ds/rkp_train (same cell labelled at k=1 and at k);
loss = mean over cells of sum_b w_b * ((pred(k) - pred(1)) - (y(k) - y(1)))_b^2 / rms_b^2, fp32, bins occupied in both labels, w_b = 0.5 mass share + 0.5 uniform,
rms_b = dataset rms of the true response of that channel (ds/rkp_resp_rms.npy). All r4_train loss terms are unchanged.
rk_train.py (2026-11-29) = r4_train.py + 4 extra cond channels ln k (chem, nucl, coag, cond): PackTF n_cond=20; sets with 16 cond channels are padded with zeros (k=1);
warm start pads the two input layers with zero columns so the network is IDENTICAL to the warm checkpoint at step 0 for any k. Sets also searched in rk/ds.
pl_train.py (plume_fable, 2026-11-25) = train3c.py + (a) sets are also searched in /raid/aide_sai_scratch/plume_fable/ds, (b) --wfine: extra
batch-aggregated signed-bias terms on finer bin groups (10-14, 15-20, 21-26, 27-32), (c) --only-cls: train on listed classes only (overfit tests), (d) --steps cap.
train3c.py = train3.py with CPU-side concatenation of the train sets (peak GPU memory; 2026-11-25), otherwise identical.
train2.py NAME --arch packtf|mlp --data name1,name2.. : train a student on PHYSICS labels with physics-aware losses.
Datasets: <ds>/<name>_{train,test}_{s,c,yp,k}.npy  (old speed ds uses names train/test, k=class, yp=physics).  Test sets are evaluated separately.
usage example: train2.py p4d256 --arch packtf --d 256 --nl 4 --pack 4 --minutes 20"""
import argparse, json, os, sys, time, glob
import numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator')
import simple_models as SM, evalcore as EC
from model_v8 import ConvMLPStep
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--arch', default='packtf'); ap.add_argument('--d', type=int, default=256); ap.add_argument('--nl', type=int, default=4)
ap.add_argument('--pack', type=int, default=4); ap.add_argument('--heads', type=int, default=4); ap.add_argument('--ffm', type=int, default=2); ap.add_argument('--hidden', type=int, default=2048); ap.add_argument('--depth', type=int, default=4)
ap.add_argument('--minutes', type=float, default=20); ap.add_argument('--bs', type=int, default=4096); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--warm', default='')
ap.add_argument('--sets', default='old,capF,capAP,capAE'); ap.add_argument('--srcw', default=''); ap.add_argument('--clsw', default='1,1,1.5,1,1,2')
ap.add_argument('--wbias', type=float, default=0.5); ap.add_argument('--waod', type=float, default=0.5); ap.add_argument('--wedge', type=float, default=0.3); ap.add_argument('--wtot', type=float, default=1.0)
ap.add_argument('--wcs', type=float, default=0.0); ap.add_argument('--lpn', type=int, default=0); ap.add_argument('--lpmax', type=float, default=450.0); ap.add_argument('--wcell', type=float, default=0.1); ap.add_argument('--b0', type=int, default=4); ap.add_argument('--b1', type=int, default=15)
ap.add_argument('--ema', type=float, default=0.0); ap.add_argument('--wlin', type=float, default=0.0); ap.add_argument('--prec', default='bf16'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--maxold', type=int, default=6_000_000); ap.add_argument('--wfine', type=float, default=0.0); ap.add_argument('--only-cls', default=''); ap.add_argument('--steps', type=int, default=10**9); ap.add_argument('--evalsets', default=''); ap.add_argument('--sub', type=int, default=1); ap.add_argument('--wpl', type=float, default=0.0); ap.add_argument('--pln', type=int, default=4096); ap.add_argument('--wxm', type=float, default=0.0); ap.add_argument('--plbin', type=float, default=0.0); ap.add_argument('--mycls', default='', help='if set, own-rollout sets (n_*/r_*) contribute only these classes'); ap.add_argument('--out', default='/mnt/nvme_stage2/aide_sai_micro_ft/ckpt'); ap.add_argument('--wresp', type=float, default=0.0); ap.add_argument('--respn', type=int, default=2048)
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'
R = '/data/AIDE-SAI-link/runs/simple_netonly_20261111'; DS0 = '/mnt/nvme_stage2/aide_sai_micro_ft/ds'; DS1 = '/mnt/nvme_stage2/procsweep/rk/ds'; OLD = '/data/tomas-jax-output/emulator_speed_20261110/ds'
OUT = f'{a.out}/{a.name}'; os.makedirs(OUT, exist_ok=True); json.dump(vars(a), open(OUT + '/config.json', 'w'), indent=1)
def ld(path, pre, n=None, sub=1):      # sub > 1: every sub-th row (replay subsampling, --sub; my own sets and all test sets are never subsampled)
    g = lambda k, dt=None: torch.from_numpy(np.ascontiguousarray(np.load(f'{path}/{pre}_{k}.npy', mmap_mode='r')[:n][::sub]))
    c = g('c')
    if c.shape[1] == 16: c = torch.cat([c, torch.zeros(c.shape[0], 4)], 1)      # existing sets: all rates = 1 -> ln k = 0
    return g('s'), c, g('yp'), g('k').long()
tr = []; te = {}
for i, nm in enumerate(a.sets.split(',')):
    if nm == 'old':
        n = json.load(open(f'{OLD}/train_n.json'))['n']; sel = None
        s, c, y, k = ld(OLD, 'train', min(n, a.maxold), a.sub); tr.append((s, c, y, k, i)); te['old'] = tuple(x.to(dev) for x in ld(OLD, 'test', json.load(open(f'{OLD}/test_n.json'))['n']))
    else:
        DS = DS1 if os.path.exists(f'{DS1}/{nm}_train_s.npy') or os.path.exists(f'{DS1}/{nm}_test_s.npy') else DS0
        for f in sorted(glob.glob(f'{DS}/{nm}_train_s.npy')): tr.append(ld(DS, f'{nm}_train', None, a.sub if DS == DS0 else 1) + (i,))
        if os.path.exists(f'{DS}/{nm}_test_s.npy'): te[nm] = tuple(x.to(dev) for x in ld(DS, f'{nm}_test'))
for nm in [x for x in a.evalsets.split(',') if x]:      # eval-only sets (their TRAIN split is evaluated, never trained on)
    te['E:' + nm] = tuple(x.to(dev) for x in ld(DS1, f'{nm}_train'))
c45 = None
S = torch.cat([t[0] for t in tr]); C = torch.cat([t[1] for t in tr]); Y = torch.cat([t[2] for t in tr]); K = torch.cat([t[3] for t in tr]); SRC = torch.cat([torch.full((t[0].shape[0],), t[4]) for t in tr]); del tr
for _n,_x in (('S',S),('C',C),('Y',Y)): assert torch.isfinite(_x).all(), f'non-finite train {_n}'
S, C, Y, K, SRC = (x.to(dev) for x in (S, C, Y, K, SRC)); nskip = 0
print('train cells', S.shape[0], 'sets', {k: v[0].shape[0] for k, v in te.items()}, flush=True)
nsrc = len(a.sets.split(',')); sw = [float(x) for x in a.srcw.split(',')] if a.srcw else [1.0] * nsrc; cw = [float(x) for x in a.clsw.split(',')]
strata = []; wts = []
for si in range(nsrc):
    for ci in range(6):
        ix = torch.nonzero((SRC == si) & (K == ci)).squeeze(1)
        _nm = a.sets.split(',')[si]
        if a.mycls and (_nm.startswith('n_') or _nm.startswith('r_')) and str(ci) not in a.mycls.split(','): continue
        if ix.numel() > 100 and (not a.only_cls or str(ci) in a.only_cls.split(',')): strata.append(ix); wts.append(cw[ci] * sw[si])
wts = torch.tensor(wts, device=dev); wts = wts / wts.sum(); print('strata', len(strata), flush=True)
if a.arch == 'packtf': net = SM.PackTF(a.d, a.nl, a.pack, a.heads, a.ffm, n_cond=20)
else: net = ConvMLPStep(hidden=a.hidden, depth=a.depth, n_cond=16)
net = net.to(dev)
cm_, cs_ = EC.norm.cond_mean.to(dev), EC.norm.cond_std.to(dev)
def PT(c): return torch.exp(c[:, 0] * cs_[0] + cm_[0]), c[:, 1] * cs_[1] + cm_[1]      # P [Pa], T [K]
LP = None
if a.lpn > 0:
    lp = []; off = 0
    for (s_, c_, y_, k_, i_) in [(S, C, Y, K, 0)]: pass
    PP_ = torch.cat([PT(C[i:i + 4_000_000])[0] for i in range(0, C.shape[0], 4_000_000)]); lpi = torch.nonzero(PP_ < a.lpmax).squeeze(1)
    wl = (torch.tensor(sw, device=dev)[SRC[lpi]] * torch.tensor(cw, device=dev)[K[lpi]]).float()
    if a.mycls:
        _own = torch.tensor([n.startswith('n_') or n.startswith('r_') for n in a.sets.split(',')], device=dev)[SRC[lpi]]
        _ok = torch.zeros(8, dtype=torch.bool, device=dev); _ok[[int(x) for x in a.mycls.split(',')]] = True
        wl = wl * (~_own | _ok[K[lpi]]).float()
    print('low-P cells', lpi.numel(), 'of', S.shape[0], flush=True)
    if lpi.numel() > 16_000_000: sub = torch.randperm(lpi.numel(), device=dev)[:16_000_000]; lpi, wl = lpi[sub], wl[sub]
    LP = (lpi, wl)
def cs_proxy(Nn, Mm, T, P):
    Dp = torch.pow((Mm / Nn.clamp(min=1e-30) / 1500.0 * (6.0 / np.pi)).clamp(min=1e-60), 1.0 / 3.0)
    mfp = 1.0e-7 * (T / 296.0) * (101325.0 / P); Kn = 2.0 * mfp[:, None] / Dp.clamp(min=1e-12)
    return (Dp * Nn * (1 + Kn) / (1 + 1.71 * Kn + 1.333 * Kn * Kn)).sum(1)
def cs_loss(p, y, c):
    lNp, lMp, _ = EC.raw(p); lNt, lMt, _ = EC.raw(y); P, T = PT(c)
    Np, Nt, Mp, Mt = lNp.exp(), lNt.exp(), lMp.exp(), lMt.exp()
    cp, ct = cs_proxy(Np, Mp, T, P), cs_proxy(Nt, Mt, T, P); L = 0.; n = 0
    for lo, hi in ((0, 300), (300, 450), (450, 700), (700, 1200)):
        m = (P >= lo) & (P < hi)
        if m.sum() < 30: continue
        n += 1; L = L + torch.log((cp[m].sum() + 1e-30) / (ct[m].sum() + 1e-30)) ** 2 * 3.0
        sp, st = Np[m][:, a.b0:a.b1].sum(0), Nt[m][:, a.b0:a.b1].sum(0); ok = st > 1e-8 * st.sum()
        L = L + ((torch.log((sp + 1e-30) / (st + 1e-30)) ** 2) * ok).sum() / ok.sum().clamp(min=1)
        sp, st = Mp[m][:, 3:14].sum(), Mt[m][:, 3:14].sum(); L = L + torch.log((sp + 1e-30) / (st + 1e-30)) ** 2
        ok = ct[m] > 1e-30; L = L + a.wcell * ((torch.log((cp[m] + 1e-30) / (ct[m] + 1e-30)) ** 2) * ok).sum() / ok.sum().clamp(min=1)
    return L / max(n, 1)
if a.warm:
    sd = torch.load(a.warm, map_location=dev); sd = dict(sd.get('model', sd))
    if sd['tin.weight'].shape[1] == 2 * a.pack + 18:      # 16-cond checkpoint: tin input = [bins(2p), gas(2), c]; gin input = [gas(2), c, gas(2)]
        w = sd['tin.weight']; sd['tin.weight'] = torch.cat([w, torch.zeros(w.shape[0], 4, device=w.device, dtype=w.dtype)], 1)
        w = sd['gin.weight']; sd['gin.weight'] = torch.cat([w[:, :18], torch.zeros(w.shape[0], 4, device=w.device, dtype=w.dtype), w[:, 18:]], 1)
    print('warm', net.load_state_dict(sd, strict=True))
print('params %.2fM' % (sum(p.numel() for p in net.parameters()) / 1e6), flush=True)
AC = torch.bfloat16 if a.prec == 'bf16' else None
@torch.no_grad()
def predict(s, c):
    net.eval(); P = []
    for i in range(0, s.shape[0], 16384):
        with torch.autocast('cuda', dtype=torch.float16): P.append(net(s[i:i + 16384], c[i:i + 16384]).float())
    net.train(); return torch.cat(P).nan_to_num(0, 50, -50).clamp(-50, 50)
def evaluate(tag):
    for nm, (s, c, y, k) in te.items():
        m = EC.metrics(predict(s, c), y, k); print(f'[{tag}] test={nm} n={s.shape[0]}\n' + EC.fmt(m, ('ALL', 'BELT', 'PLUME', 'DENSE', 'BURST')), flush=True)
FG = [(10, 15), (15, 21), (21, 27), (27, 33)]
def fine_loss(p, y):
    lNp, lMp, _ = EC.raw(p); lNt, lMt, _ = EC.raw(y); L = 0.
    for X, Y_ in ((lNp.exp(), lNt.exp()), (lMp.exp(), lMt.exp())):
        for g0, g1 in FG: L = L + torch.log((X[:, g0:g1].sum() + 1e-30) / (Y_[:, g0:g1].sum() + 1e-30)) ** 2
    return L
# ---- plume batch (--wpl): a dedicated batch of OWN-ROLLOUT plume cells (sets named n_*, classes PLUME/NEAR/CORE) every step;
# loss = smooth-L1 of the batch-aggregated signed log bias of N and M per fine bin group, separately for REST (class 2) and NEAR+CORE (3, 5).
G7 = [(0, 3), (3, 10), (10, 15), (15, 21), (21, 27), (27, 33), (33, 40)]
PL = None
if a.wpl > 0:
    mine = torch.tensor([nm.startswith('n_') for nm in a.sets.split(',')], device=dev)
    pm = mine[SRC] & ((K == 2) | (K == 3) | (K == 5)); PLIX = torch.nonzero(pm).squeeze(1)
    PLW = torch.tensor([0., 0., 1., 3., 0., 6.], device=dev)[K[PLIX]] * torch.tensor(sw, device=dev)[SRC[PLIX]]; PL = (PLIX, PLW.float())
    print('plume-batch pool', PLIX.numel(), {int(c_): int((K[PLIX] == c_).sum()) for c_ in (2, 3, 5)}, flush=True)
def pl_loss(p, y, k):
    lNp, lMp, _ = EC.raw(p); lNt, lMt, _ = EC.raw(y); L = 0.
    for m in (k == 2, k != 2):
        if m.sum() < 64: continue
        for X, Y_ in ((lNp[m].exp(), lNt[m].exp()), (lMp[m].exp(), lMt[m].exp())):
            for g0, g1 in G7:
                st = Y_[:, g0:g1].sum()
                if st > 0: L = L + torch.sqrt(torch.log((X[:, g0:g1].sum() + 1e-30) / (st + 1e-30)) ** 2 + 1e-6)
            if a.plbin:      # per-BIN batch-aggregated signed bias, bins 8..33, weight 0.2 + 0.8 * (truth share / max share)
                sx, sy = X[:, 8:34].sum(0), Y_[:, 8:34].sum(0); wb = (0.2 + 0.8 * sy / sy.max().clamp(min=1e-30)).detach(); ok = (sy > 1e-9 * sy.sum()).float()
                L = L + a.plbin * (wb * ok * torch.sqrt(torch.log((sx + 1e-30) / (sy + 1e-30)) ** 2 + 1e-6)).sum()
    return L
def xm_loss(p, y):
    # --wxm: per-bin log MEAN PARTICLE MASS (lM - lN) error. The within-bin mean mass is a slow variable no other term constrains at the
    # per-cent level; on the network's own rollout it goes jagged in plume cells (d5.py). Weight = 0.5 mass share + 0.5 uniform over occupied bins.
    lNp, lMp, _ = EC.raw(p); lNt, lMt, _ = EC.raw(y); occ = (lNt.exp() > EC.NEPS).float()
    Mt = lMt.exp() * occ; w = 0.5 * Mt / Mt.sum(1, keepdim=True).clamp(min=1e-30) + 0.5 * occ / occ.sum(1, keepdim=True).clamp(min=1)
    return (w.detach() * ((lMp - lNp) - (lMt - lNt)) ** 2).sum(1).mean()
RP = None
if a.wresp > 0:
    _g = lambda k: torch.from_numpy(np.load(f'{DS1}/rkp_train_{k}.npy')).to(dev)
    RP = (_g('s'), _g('c'), _g('yp'), _g('yb')); RMS = torch.from_numpy(np.load(f'{DS1}/rkp_resp_rms.npy')).to(dev).clamp(min=1e-5); print('paired rows', RP[0].shape[0], flush=True)
def resp_loss():
    ix = torch.randint(0, RP[0].shape[0], (a.respn,), device=dev); s, c, yk, yb = (x[ix] for x in RP); c1 = c.clone(); c1[:, 16:] = 0
    pk = net(s, c).float(); p1 = net(s, c1).float()                      # fp32: the response is a small difference of two outputs
    lNb, lMb, _ = EC.raw(yb); lNk, _, _ = EC.raw(yk); occ = ((lNb.exp() > EC.NEPS) & (lNk.exp() > EC.NEPS)).float(); Mb = lMb.exp() * occ
    w = 0.5 * Mb / Mb.sum(1, keepdim=True).clamp(min=1e-30) + 0.5 * occ / occ.sum(1, keepdim=True).clamp(min=1); w = torch.cat([w, w], 1).detach()
    e = ((pk - p1) - (yk - yb))[:, :80] / RMS
    return (w * e ** 2).sum(1).mean()
W = dict(lin=a.wlin, bias=a.wbias, aod=a.waod, edge=a.wedge, tot=a.wtot)
import copy
ema = copy.deepcopy(net) if a.ema > 0 else None
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5); t0 = time.time(); step = 0; last = t0
while time.time() - t0 < a.minutes * 60 and step < a.steps:
    frac = (time.time() - t0) / (a.minutes * 60)
    for g in opt.param_groups: g['lr'] = a.lr * (min(1.0, step / 300) * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.98 + 0.02)
    cnt = torch.multinomial(wts, a.bs, replacement=True).bincount(minlength=len(strata)); ix = torch.cat([strata[i][torch.randint(0, strata[i].numel(), (int(n),), device=dev)] for i, n in enumerate(cnt) if n > 0])
    if LP is not None: ix = torch.cat([ix, LP[0][torch.multinomial(LP[1], a.lpn, replacement=True)]])
    if PL is not None: ix = torch.cat([ix, PL[0][torch.multinomial(PL[1], a.pln, replacement=True)]])
    s, c, y = S[ix], C[ix], Y[ix]
    with torch.autocast('cuda', dtype=AC, enabled=AC is not None): p = net(s, c)
    loss, L = EC.loss_fn(p.float(), y, W)
    if a.wcs > 0:
        L['cs'] = cs_loss(p.float(), y, c); loss = loss + a.wcs * L['cs']
    if PL is not None:
        L['pl'] = pl_loss(p[-a.pln:].float(), y[-a.pln:], K[ix[-a.pln:]]); loss = loss + a.wpl * L['pl']
    if a.wxm > 0:
        L['xm'] = xm_loss(p.float(), y); loss = loss + a.wxm * L['xm']
    if a.wfine > 0:
        L['fine'] = fine_loss(p.float(), y); loss = loss + a.wfine * L['fine']
    if RP is not None:
        L['resp'] = resp_loss(); loss = loss + a.wresp * L['resp']
    if not torch.isfinite(loss):
        nskip += 1; opt.zero_grad(set_to_none=True)
        if nskip > 100: raise SystemExit('too many non-finite losses')
        continue
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    if ema is not None:
        with torch.no_grad():
            d_ = min(a.ema, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(d_).add_(pn.detach(), alpha=1 - d_)
    if step % 300 == 0: print(f'step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} ' + ' '.join(f'{k}={float(v):.4f}' for k, v in L.items()), flush=True)
    if time.time() - last > 600:
        evaluate(f'step {step}'); last = time.time(); torch.save({'model': net.state_dict(), 'args': vars(a), 'step': step}, OUT + '/latest.pt')
if ema is not None:
    torch.save({'model': net.state_dict(), 'args': vars(a), 'step': step}, OUT + '/final_raw.pt'); net.load_state_dict(ema.state_dict())
print(f'FINAL steps {step} skipped_nonfinite {nskip}', flush=True); assert step > 0
evaluate(f'FINAL step {step}'); torch.save({'model': net.state_dict(), 'args': vars(a), 'step': step}, OUT + '/final.pt')
