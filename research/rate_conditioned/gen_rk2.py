"""gen_rk2.py PART NPARTS [--chk] : EXPANDED rate-response labels: more scenarios and more rate combinations (2026-12-01).
States: rows of EVERY normalised training set the students use (21 sets: the original speed set, the P2-wind rollouts capF/capA*/s0b..s3, and the CESM-met sets
nt2/s6h(direct H2SO4)/dg2/dg3/dg4*), denormalised back to Nk, Mk, H, S, T, P, RH, OH13. Train rows from <set>_train, held-out rows from <set>_test (never mixed).
Per set: 8 'pair' chunks + 3 'traj' chunks from train, 2 + 1 from test; a chunk = 4800 rows drawn with equal weight per class present.
Rates per chunk: number of perturbed processes 1 (35 %), 2 (25 %) or 4 (40 %); each ln k from 50 % U(-ln100, ln100), 35 % N(0, ln2) clipped to +-ln100, 15 % U(-ln10, ln10).
pair: one 6-h numerical step at k=1 (yb) and at k (yk). traj: 20 x 6 h numerical box trajectory at k; at 4 random steps the state is recorded with yk and yb.
Numerics: 60 x 360 s split loop (== tomas_jax.fast at k=1), coag cap 32768 / cond cap 4096, OH at substep centres rebuilt from the 13 endpoints.
--chk: only compare the k=1 loop answer with the stored label yp of 4800 train rows per set (sanity of the denormalisation / OH rebuild) and exit."""
import sys, os, time, zlib, numpy as np, torch, jax, jax.numpy as jnp
sys.path.insert(0, '/data/AIDE-SAI-link/runs/simple_netonly_20261111/src')
import spec_common as SC, procprof as P
P.CAP_COAG, P.CAP_COND = 32768, 4096
part, nparts = int(sys.argv[1]), int(sys.argv[2]); CHK = '--chk' in sys.argv; CH = 4800
DS0 = '/mnt/nvme_stage2/aide_sai_micro_ft/ds'; OLD = '/data/tomas-jax-output/emulator_speed_20261110/ds'
SETS = [s for s in open('sets.txt').read().strip().split(',') if s != 'rk']
cm, cs = SC.norm.cond_mean.cpu().numpy().astype(np.float64), SC.norm.cond_std.cpu().numpy().astype(np.float64)
def rows(nm, split, rs, n):
    pre = f'{OLD}/{split}' if nm == 'old' else f'{DS0}/{nm}_{split}'; k = np.load(pre + '_k.npy', mmap_mode='r'); kk = np.asarray(k[:6_000_000]).astype(int); cls = np.unique(kk)
    ix = np.sort(np.concatenate([rs.choice(np.nonzero(kk == c)[0], n // len(cls) + 1, replace=True) for c in cls])[:n])
    s = np.load(pre + '_s.npy', mmap_mode='r')[ix]; c = np.load(pre + '_c.npy', mmap_mode='r')[ix].astype(np.float64); yp = np.load(pre + '_yp.npy', mmap_mode='r')[ix]
    L = SC.norm.denorm_state(torch.from_numpy(np.ascontiguousarray(s))).double().numpy(); N = np.exp(L[:, :40]); M = np.exp(L[:, 40:80]); N[N < 1e-19] = 0.0; M[(M < 1e-29) | (N == 0)] = 0.0
    H = np.exp(L[:, 80]); S = np.exp(L[:, 81]); H[H < 1e-29] = 0.0
    return dict(Nk=N, Mk=M, H=H, S=S, P=np.exp(c[:, 0] * cs[0] + cm[0]), T=c[:, 1] * cs[1] + cm[1], RH=c[:, 2] * cs[2] + cm[2], OH13=np.exp(c[:, 3:16] * cs[3] + cm[3])), kk[ix].astype(np.int8), yp
def oh_rec(e):
    t13 = np.arange(13) * 5.0; ts = np.arange(60) + 0.5; j = np.minimum((ts // 5).astype(int), 11); w = (ts - t13[j]) / 5.0
    return (e[:, j] * (1 - w) + e[:, j + 1] * w).T
def draw(rs):
    lnk = np.zeros(4); npr = rs.choice([1, 2, 4], p=[0.35, 0.25, 0.4])
    for i in rs.choice(4, npr, replace=False):
        u = rs.rand(); lnk[i] = rs.uniform(-np.log(100), np.log(100)) if u < 0.5 else (np.clip(rs.normal(0, np.log(2)), -np.log(100), np.log(100)) if u < 0.85 else rs.uniform(-np.log(10), np.log(10)))
    return lnk
unp = lambda st: (np.asarray(st[0]), np.asarray(st[1][..., 0]), np.asarray(st[2]))
def start(A):
    Mk3 = np.zeros((CH, 40, 2)); Mk3[:, :, 0] = A['Mk']
    return (jnp.asarray(A['Nk']), jnp.asarray(Mk3), jnp.asarray(np.stack([A['H'], A['S']], 1))), tuple(jnp.asarray(A[k]) for k in ('T', 'P', 'RH')), jnp.asarray(oh_rec(A['OH13']))
if CHK:
    for si, nm in enumerate(SETS):
        A, cl, yp = rows(nm, 'train', np.random.RandomState(1), CH); st, env, OH = start(A); N2, M2, G2 = unp(P.run_split(st, env, OH, P.DT))
        L = SC.norm.denorm_state(torch.from_numpy(np.ascontiguousarray(yp))).double().numpy(); Ny, My = np.exp(L[:, :40]), np.exp(L[:, 40:80]); dp = P.dp_nm
        f = lambda a, b, m: 100 * (a[:, m].sum() / max(b[:, m].sum(), 1e-300) - 1)
        print(f'{nm:14s} k=1 loop vs stored label, class totals %: N<10 {f(N2, Ny, dp < 10):+7.2f}  N10-100 {f(N2, Ny, (dp >= 10) & (dp < 100)):+6.2f}  N>100 {f(N2, Ny, dp >= 100):+6.3f}  M>100 {f(M2, My, dp >= 100):+6.3f}  finite {bool(np.isfinite(N2).all())}', flush=True)
    sys.exit()
jobs = [(si, split, mode, j) for si in range(len(SETS)) for split, mode, n in (('train', 'pair', 8), ('train', 'traj', 3), ('test', 'pair', 2), ('test', 'traj', 1)) for j in range(n)]
mine = jobs[part::nparts]; print('jobs', len(jobs), 'mine', len(mine), flush=True)
KEYS = ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13'); OUTK = KEYS + ('lnk', 'cls', 'istest', 'setid', 'tstep', 'Nk2', 'Mk2', 'H2', 'S2', 'Nk2b', 'Mk2b', 'H2b', 'S2b'); out = {k: [] for k in OUTK}; t0 = time.time(); ndrop = 0
def emit(N0, M0, G0, A, cl, lnk, ist, si, j, y2, yb):
    global ndrop
    ok = np.isfinite(y2[0]).all(1) & np.isfinite(y2[1]).all(1) & np.isfinite(y2[2]).all(1) & np.isfinite(yb[0]).all(1) & np.isfinite(yb[1]).all(1) & np.isfinite(yb[2]).all(1); ndrop += int((~ok).sum()); n = int(ok.sum())
    for k, v in (('Nk', N0), ('Mk', M0), ('H', G0[:, 0]), ('S', G0[:, 1]), ('Nk2', y2[0]), ('Mk2', y2[1]), ('H2', y2[2][:, 0]), ('S2', y2[2][:, 1]), ('Nk2b', yb[0]), ('Mk2b', yb[1]), ('H2b', yb[2][:, 0]), ('S2b', yb[2][:, 1])): out[k].append(v[ok].astype(np.float32))
    for k in ('T', 'P', 'RH', 'OH13'): out[k].append(A[k][ok].astype(np.float32))
    out['lnk'].append(np.tile(lnk.astype(np.float32), (n, 1))); out['cls'].append(cl[ok])
    for k, v in (('istest', ist), ('setid', si), ('tstep', j)): out[k].append(np.full(n, v, np.int8))
for ji, (si, split, mode, j) in enumerate(mine):
    rs = np.random.RandomState(zlib.crc32(f'{SETS[si]}/{split}/{mode}/{j}'.encode()) & 0x7fffffff); A, cl, _ = rows(SETS[si], split, rs, CH); lnk = draw(rs); sc = dict(zip(P.PROCS, np.exp(lnk)))
    st, env, OH = start(A); ist = int(split == 'test')
    if mode == 'pair':
        emit(A['Nk'], A['Mk'], np.stack([A['H'], A['S']], 1), A, cl, lnk, ist, si, 0, unp(P.run_split(st, env, OH, P.DT, scale=sc)), unp(P.run_split(st, env, OH, P.DT)))
    else:
        rec = set(rs.choice(np.arange(1, 20), 4, replace=False).tolist())
        for t in range(20):
            if t in rec: s0 = unp(st); yb = unp(P.run_split(st, env, OH, P.DT))
            st = P.run_split(st, env, OH, P.DT, scale=sc)
            if t in rec: emit(s0[0], s0[1], s0[2], A, cl, lnk, ist, si, t, unp(st), yb)
    print(f'{ji}/{len(mine)} {SETS[si]} {split} {mode} lnk {np.round(lnk, 2).tolist()} {time.time()-t0:.0f}s dropped {ndrop}', flush=True)
    if ji % 15 == 14 or ji == len(mine) - 1: np.savez(f'raw2/part{part}.npz', sets=np.array(SETS), **{k: np.concatenate(v) for k, v in out.items()})
print('done', sum(len(x) for x in out['cls']), 'rows', 'dropped non-finite', ndrop, f'{time.time()-t0:.0f}s', flush=True)
