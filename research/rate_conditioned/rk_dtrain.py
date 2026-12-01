"""rk_dtrain.py NAME [--minutes M --lr LR --warm-trunk CKPT --sets rkp,rkpw --seed S --steps N --overfit] : train the rate-response net DNet (rkmodels.py) on PAIRED labels.
Every row = (state s, cond c20 incl. ln k, numerical label at k=1 yb, numerical label at k yk), both labels from the same 60 x 360 s loop.
Prediction p = yb + DNet(s, c20) (teacher-forced base: the k=1 numerical label), so only the RESPONSE is trained and the base student is untouched.
Loss = the students' physics-aware loss EC.loss_fn(p, yk) (same weights as r7a's recipe) + wr * occupancy-weighted MSE of the response itself.
Val: the *_test split of each set (last capture of every label dir), printed at the end. Saves {base: r7a path, dnet, args}."""
import argparse, json, os, sys, time, copy, numpy as np, torch
sys.path.insert(0, '/mnt/nvme_stage2/aide_sai_micro_ft/train'); sys.path.insert(0, '/data/tomas-emulator')
import evalcore as EC, rkmodels as RM
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--minutes', type=float, default=8); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--warm-trunk', default=''); ap.add_argument('--warm', default='')
ap.add_argument('--sets', default='rkp,rkpw'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=10**9); ap.add_argument('--bs', type=int, default=4096); ap.add_argument('--wr', type=float, default=1.0)
ap.add_argument('--overfit', action='store_true'); ap.add_argument('--canon', type=int, default=1); ap.add_argument('--d', type=int, default=256); ap.add_argument('--nl', type=int, default=4); ap.add_argument('--base', default='/mnt/nvme_stage2/aide_sai_micro_ft/ckpt/r7a/final.pt')
a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'; DS = '/mnt/nvme_stage2/procsweep/rk/ds'; OUT = f'/mnt/nvme_stage2/procsweep/rk/ckpt/{a.name}'; os.makedirs(OUT, exist_ok=True); json.dump(vars(a), open(OUT + '/config.json', 'w'), indent=1)
BUFS = RM.canon_buffers(dev)
def ld(nm, split):
    s_, c_, yk_, yb_, k_ = (torch.from_numpy(np.load(f'{DS}/{nm}_{split}_{k}.npy')).to(dev) for k in ('s', 'c', 'yp', 'yb', 'k'))
    return s_, c_, yk_, (RM.canon(yb_, BUFS) if a.canon else yb_), k_      # --canon 1: empty bins of the k=1 label at the exact floors (see rkmodels.canon_buffers)
TR = [ld(n, 'train') for n in a.sets.split(',')]; TE = {n: ld(n, 'test') for n in a.sets.split(',')}
if a.overfit: TR = [tuple(x[:4096] for x in TR[-1])]
CW = torch.tensor([1., 1., 2.], device=dev); SW = [(CW[t[4].long()]).float() for t in TR]
print('train rows', [t[0].shape[0] for t in TR], 'test', {n: t[0].shape[0] for n, t in TE.items()}, flush=True)
net = RM.DNet(a.d, a.nl).to(dev)
if a.warm: net.load_state_dict(torch.load(a.warm, map_location=dev)['dnet']); print('warm dnet', a.warm)
elif a.warm_trunk:
    sd = torch.load(a.warm_trunk, map_location=dev); sd = sd.get('model', sd); sd = {k: v for k, v in sd.items() if not k.startswith(('hb.', 'hg.'))}; print('warm trunk', net.load_state_dict(sd, strict=False))
W = dict(lin=3.0, bias=1.0, aod=0.5, edge=0.3, tot=1.0)
def resp_mse(D, yk, yb):
    lNk, _, _ = EC.raw(yk); lNb, _, _ = EC.raw(yb); occ = ((lNk.exp() > EC.NEPS) | (lNb.exp() > EC.NEPS)).float(); wb = torch.cat([0.15 + 0.85 * occ, 0.15 + 0.85 * occ, torch.ones_like(occ[:, :2])], 1)
    return (wb * (D - (yk - yb)) ** 2).mean()
def lossf(s, c, yk, yb):
    with torch.autocast('cuda', dtype=torch.bfloat16): D = net(s, c)
    D = D.float(); l, L = EC.loss_fn(yb + D, yk, W); L['resp'] = resp_mse(D, yk, yb); return l + a.wr * L['resp'], L
@torch.no_grad()
def evaluate(m, tag):
    m.eval()
    for n, (s, c, yk, yb, k) in TE.items():
        D = torch.cat([m(s[i:i + 16384], c[i:i + 16384]).float() for i in range(0, s.shape[0], 16384)]); t = yk - yb
        lNk, _, _ = EC.raw(yk); lNb, _, _ = EC.raw(yb); occ = ((lNk.exp() > EC.NEPS) | (lNb.exp() > EC.NEPS)).float(); o2 = torch.cat([occ, occ], 1)
        e = ((D - t)[:, :80] ** 2 * o2).sum() / o2.sum(); z = (t[:, :80] ** 2 * o2).sum() / o2.sum()
        print(f'[{tag}] test={n} n={s.shape[0]} response mse {float(e):.5f} (zero-response {float(z):.5f}) -> unexplained fraction {float(e/z):.4f}', flush=True)
    m.train()
ema = copy.deepcopy(net); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5); t0 = time.time(); step = 0
while time.time() - t0 < a.minutes * 60 and step < a.steps:
    frac = (time.time() - t0) / (a.minutes * 60)
    for g in opt.param_groups: g['lr'] = a.lr * (min(1.0, step / 300) * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.98 + 0.02)
    B = []
    for t, w in zip(TR, SW):
        ix = torch.multinomial(w, a.bs // len(TR), replacement=True); B.append(tuple(x[ix] for x in t[:4]))
    s, c, yk, yb = (torch.cat([b[i] for b in B]) for i in range(4))
    loss, L = lossf(s, c, yk, yb)
    assert torch.isfinite(loss), 'non-finite loss'
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    with torch.no_grad():
        d_ = min(0.999, (1 + step) / (10 + step))
        for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(d_).add_(pn.detach(), alpha=1 - d_)
    if step % 300 == 0: print(f'step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} ' + ' '.join(f'{k}={float(v):.4f}' for k, v in L.items()), flush=True)
print(f'FINAL steps {step}', flush=True); evaluate(ema, 'FINAL ema')
torch.save({'base': a.base, 'dnet': ema.state_dict(), 'args': vars(a), 'step': step, **({'canon': tuple(t.cpu() for t in BUFS)} if a.canon else {})}, OUT + '/final.pt')
