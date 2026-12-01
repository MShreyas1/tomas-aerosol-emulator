"""train.py PROC(coag|cond) OUTDIR [--steps N] [--overfit] [--width W] [--depth D] [--lr LR] [--seed S]
Per-360-s process emulator. x = ln(N+f), m = ln(M+f*xmid), (h = ln(H+fH)); net predicts asinh((x1-x0)/S)."""
import sys, os, time, json, numpy as np, torch, torch.nn as nn
proc, out = sys.argv[1], sys.argv[2]
arg = lambda k, d, t=float: t(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
STEPS, WIDTH, DEPTH, LR, SEED, BS = arg('--steps', 300, int), arg('--width', 512, int), arg('--depth', 4, int), arg('--lr', 1e-3), arg('--seed', 0, int), arg('--bs', 8192, int)
OVERFIT = '--overfit' in sys.argv
torch.manual_seed(SEED); np.random.seed(SEED); os.makedirs(out, exist_ok=True)
json.dump(dict(proc=proc, steps=STEPS, width=WIDTH, depth=DEPTH, lr=LR, seed=SEED, bs=BS, overfit=OVERFIT, argv=sys.argv), open(f'{out}/config.json', 'w'))
F_N, F_H, S = 1e-3, 1e-18, 1e-3
xk = np.load('xk.npy'); xmid = np.sqrt(xk[:-1] * xk[1:])
P = 'cg' if proc == 'coag' else 'cd'
def feats(d, sl=slice(None)):
    N0, M0, N1, M1 = (d[f'{P}{k}'][sl].astype(np.float64) for k in ('N0', 'M0', 'N1', 'M1'))
    x0, x1 = np.log(N0 + F_N), np.log(N1 + F_N); m0, m1 = np.log(M0 + F_N * xmid), np.log(M1 + F_N * xmid)
    X = [x0, m0 - x0 - np.log(xmid), (d['T'][sl, None] - 220.) / 20., np.log(d['P'][sl, None]) / 10., d['RH'][sl, None]]
    Y = [x1 - x0, m1 - m0]
    if proc == 'cond':
        h0, h1 = np.log(d['cdH0'][sl].astype(np.float64) + F_H), np.log(d['cdH1'][sl].astype(np.float64) + F_H)
        X.append((h0[:, None] + 35.) / 5.); Y.append((h1 - h0)[:, None])
    return np.concatenate(X, 1), np.arcsinh(np.concatenate(Y, 1) / S)
CELLS = 59981
def load(names, sub, part=None):
    Xs, Ys, Cs = [], [], []
    for n in names:
        d = np.load(f'ds_{n}.npz'); nall = len(d['T']); ix = np.arange(nall)
        if part is not None:
            isval = (np.random.RandomState(7).rand(CELLS) < 0.05)[ix % CELLS]; ix = ix[isval] if part == 'val' else ix[~isval]
        sl = np.sort(np.random.RandomState(1).choice(ix, min(sub, len(ix)), replace=False))
        X, Y = feats({k: d[k] for k in d.files}, sl); Xs.append(X); Ys.append(Y); Cs.append(d['cls'][sl])
    return np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32), np.concatenate(Cs)
t0 = time.time()
TRN = ['train_a', 'train_b', 'train_c', 'train_d']
Xtr, Ytr, Ctr = load(TRN if not OVERFIT else ['train_a'], 10**9 if not OVERFIT else BS, None if OVERFIT else 'train')
Xva, Yva, _ = load(TRN, 60000, 'val')
Xte, Yte, _ = load(['test_a', 'test_b'], 100000)
PW = arg('--plume-w', 5.0)
samp_w = torch.from_numpy(np.where(Ctr == 0, PW, 1.0)).float()
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; ysd = np.maximum(Ytr.std(0), 0.02)
print(f'data {Xtr.shape} {Ytr.shape} load {time.time()-t0:.0f}s; Y std range {ysd.min():.3f}..{ysd.max():.3f}', flush=True)
dev = 'cuda'
T = lambda a: torch.from_numpy(a).to(dev)
Xtr, Ytr, Xva, Yva, Xte, Yte, mu_t, sd_t, ysd_t = map(T, (Xtr, Ytr, Xva, Yva, Xte, Yte, mu, sd, ysd)); samp_w = samp_w.to(dev)
layers, i = [], Xtr.shape[1]
for _ in range(DEPTH): layers += [nn.Linear(i, WIDTH), nn.GELU()]; i = WIDTH
net = nn.Sequential(*layers, nn.Linear(i, Ytr.shape[1])).to(dev)
nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=arg('--wd', 1e-4))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
def fwd(X): return net((X - mu_t) / sd_t) * ysd_t
def ev(X, Y):
    with torch.no_grad():
        p = torch.cat([fwd(X[i:i + 65536]) for i in range(0, len(X), 65536)])
        return float(((p - Y) / ysd_t).pow(2).mean()), float((Y / ysd_t).pow(2).mean())
t0 = time.time(); log = []; best = (1e9, -1, None)
for s in range(STEPS):
    ix = torch.multinomial(samp_w, BS, replacement=True) if not OVERFIT else torch.arange(BS, device=dev)
    loss = ((fwd(Xtr[ix]) - Ytr[ix]) / ysd_t).pow(2).mean()
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    if s % max(1, STEPS // 15) == 0 or s == STEPS - 1:
        va, base = ev(Xva, Yva); log.append((s, float(loss), va))
        if va < best[0]: best = (va, s, {k: v.detach().clone() for k, v in net.state_dict().items()})
        print(f'step {s:6d} train {float(loss):.5f} val {va:.5f} (zero-pred baseline {base:.3f})  {time.time()-t0:.0f}s', flush=True)
torch.cuda.synchronize(); print(f'{(time.time()-t0)/STEPS*1e3:.1f} ms/step', flush=True)
net.load_state_dict(best[2]); te, base = ev(Xte, Yte)
print(f'BEST val {best[0]:.5f} at step {best[1]}; held-out TEST captures (touched once) {te:.5f} (zero-pred {base:.3f})', flush=True)
W = {f'w{j}': m.weight.detach().cpu().numpy() for j, m in enumerate([m for m in net if isinstance(m, nn.Linear)])}
W.update({f'b{j}': m.bias.detach().cpu().numpy() for j, m in enumerate([m for m in net if isinstance(m, nn.Linear)])})
np.savez(f'{out}/weights.npz', mu=mu, sd=sd, ysd=ysd, F_N=F_N, F_H=F_H, S=S, log=np.array(log), **W)
