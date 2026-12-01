"""gen_traj.py PART NPARTS : PAIRED rate-response labels on states that lie ON perturbed-rate numerical trajectories (the 5-day box test showed the response net
fails on its own off-distribution states when coagulation is slowed or chemistry sped up by 10-100x: every earlier training state came from a k=1 run).
Per chunk: 4 non-benchmark label files -> 1600 PLUME + 1200 BELT + 2000 RAND cells (seed+5), one rate vector k (ln k ~ U(-ln100, ln100), 60 % single-process),
numerical box trajectory of 20 x 6 h at rates k (60 x 360 s loop, raised caps, OH rebuilt from the 13 endpoints and repeated). At 4 random steps j in 1..19:
input = state s_j, yk = one more 6-h step at k, yb = one 6-h step from s_j at k = 1.  -> rawt/part*.npz (same keys as rawpw + 'tstep')."""
import sys, glob, zlib, time, numpy as np, jax, jax.numpy as jnp
import procprof as P
P.CAP_COAG, P.CAP_COND = 32768, 4096
part, nparts = int(sys.argv[1]), int(sys.argv[2]); NPC = {'PLUME': 400, 'BELT': 300, 'RAND': 500}; CID = {'BELT': 0, 'RAND': 1, 'PLUME': 2}; CH = 4800
files = sorted(glob.glob('/mnt/nvme_stage2/aide_sai_micro_ft2/labs/*/cap_c*.npz')); test = [f for f in files if f.endswith('cap_c0007.npz')]; train = [f for f in files if not f.endswith('cap_c0007.npz')]
rs0 = np.random.RandomState(5); rs0.shuffle(train); rs0.shuffle(test)
groups = [(train[i:i + 4], 0) for i in range(0, len(train), 4)][:int(sys.argv[3]) if len(sys.argv) > 3 else 10**9] + [(test[i:i + 4], 1) for i in range(0, len(test), 4)]
mine = groups[part::nparts]; print('groups', len(groups), 'mine', len(mine), flush=True)
def oh_rec(e):
    t13 = np.arange(13) * 5.0; ts = np.arange(60) + 0.5; j = np.minimum((ts // 5).astype(int), 11); w = (ts - t13[j]) / 5.0
    return (e[:, j] * (1 - w) + e[:, j + 1] * w).T
KEYS = ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13'); OUTK = KEYS + ('lnk', 'cls', 'istest', 'tstep', 'Nk2', 'Mk2', 'H2', 'S2', 'Nk2b', 'Mk2b', 'H2b', 'S2b'); out = {k: [] for k in OUTK}; t0 = time.time()
unp = lambda st: (np.asarray(st[0]), np.asarray(st[1][..., 0]), np.asarray(st[2]))
for gi, (fl, ist) in enumerate(mine):
    rs = np.random.RandomState((zlib.crc32(fl[0].encode()) + 5) & 0x7fffffff); A = {k: [] for k in KEYS}; cl = []
    for f in fl:
        z = np.load(f)
        for c, n in NPC.items():
            if f'{c}__T' not in z.files: continue
            m = z[f'{c}__T'].shape[0]; sl = np.sort(rs.choice(m, min(m, n), replace=False))
            for k in KEYS: A[k].append(z[f'{c}__{k}'][sl].astype(np.float64))
            cl += [CID[c]] * len(sl)
    A = {k: np.concatenate(v) for k, v in A.items()}; cl = np.array(cl, np.int8); nreal = len(cl); ix = np.arange(nreal)
    if nreal < CH: ix = np.concatenate([ix, rs.choice(nreal, CH - nreal)])
    lnk = np.zeros(4)
    if rs.rand() < 0.6: lnk[rs.randint(4)] = rs.uniform(-np.log(100), np.log(100))
    else: lnk = rs.uniform(-np.log(100), np.log(100), 4)
    sc = dict(zip(P.PROCS, np.exp(lnk))); Mk3 = np.zeros((CH, 40, 2)); Mk3[:, :, 0] = A['Mk'][ix]
    st = (jnp.asarray(A['Nk'][ix]), jnp.asarray(Mk3), jnp.asarray(np.stack([A['H'][ix], A['S'][ix]], 1)))
    env = tuple(jnp.asarray(A[k][ix]) for k in ('T', 'P', 'RH')); OH = jnp.asarray(oh_rec(A['OH13'][ix])); rec = set(rs.choice(np.arange(1, 20), 4, replace=False).tolist())
    for j in range(20):
        if j in rec:
            N0, M0, G0 = unp(st); Nb, Mb, Gb = unp(P.run_split(st, env, OH, P.DT))
        st = P.run_split(st, env, OH, P.DT, scale=sc)
        if j in rec:
            N2, M2, G2 = unp(st)
            ok = np.isfinite(N2).all(1) & np.isfinite(M2).all(1) & np.isfinite(G2).all(1) & np.isfinite(Nb).all(1) & np.isfinite(Mb).all(1); ok[nreal:] = False
            if not ok[:nreal].all(): print(f'  group {gi} step {j}: {int((~ok[:nreal]).sum())} non-finite cells dropped (reported, not patched)', flush=True)
            for k, v in (('Nk', N0), ('Mk', M0), ('H', G0[:, 0]), ('S', G0[:, 1]), ('Nk2', N2), ('Mk2', M2), ('H2', G2[:, 0]), ('S2', G2[:, 1]), ('Nk2b', Nb), ('Mk2b', Mb), ('H2b', Gb[:, 0]), ('S2b', Gb[:, 1])): out[k].append(v[ok].astype(np.float32))
            for k in ('T', 'P', 'RH', 'OH13'): out[k].append(A[k][ix][ok].astype(np.float32))
            n = int(ok.sum()); out['lnk'].append(np.tile(lnk.astype(np.float32), (n, 1))); out['cls'].append(cl[ix][ok]); out['istest'].append(np.full(n, ist, np.int8)); out['tstep'].append(np.full(n, j, np.int8))
    print(f'{gi}/{len(mine)} {time.time()-t0:.0f}s lnk {np.round(lnk, 2).tolist()}', flush=True)
    if gi % 10 == 9 or gi == len(mine) - 1: np.savez(f'rawt/part{part}.npz', **{k: np.concatenate(v) for k, v in out.items()})
print('done', sum(len(x) for x in out['cls']), 'rows', f'{time.time()-t0:.0f}s', flush=True)
