"""gen_rkpw.py = gen_rkp.py (PAIRED k=1 / k labels) for WIDE rates ln k ~ U(-ln100, ln100), 60 % single-process, seed+3, raised caps (coag 32768, cond 4096) for BOTH members of the pair. -> rawpw/
gen_rkp.py = gen_rk.py with PAIRED labels: every chunk is integrated twice, at k=1 and at the perturbed rates (same cells, same rebuilt OH), so the
RESPONSE ln y(k) - ln y(1) is known per cell and bin free of common-mode error. Different cells (seed+1), rates U(-ln3, ln3), 70 % single-process. -> rawp/part*.npz
gen_rk.py PART NPARTS : rate-perturbed 6-h physics labels for the rate-conditioned emulator.
Source states: non-benchmark label files /mnt/nvme_stage2/aide_sai_micro_ft2/labs/*/cap_c*.npz (the hold-out benchmark scenario is not in there).
Per file: 800 PLUME + 600 BELT + 1000 RAND cells (seeded), shuffled into 2 chunks of 1200; each chunk gets ONE rate vector k = (chem, nucl, coag, cond):
40 % of chunks one process ln k ~ U(-ln2, ln2) and the rest 1; 60 % all four independent. Physics = 60 x 360 s split loop (== tomas_jax.fast.fast_step at k=1),
process p integrated with dt*k_p. OH at the 60 substep centres is rebuilt linearly from the 13 stored endpoints (raw OHsub was deleted; measured effect <= 0.26 % in any band).
Output raw/part<PART>.npz : inputs + lnk + class + file id + Nk2 Mk2 H2 S2 (float32)."""
import sys, glob, zlib, numpy as np, jax, jax.numpy as jnp, time
import procprof as P
P.CAP_COAG, P.CAP_COND = 32768, 4096
part, nparts = int(sys.argv[1]), int(sys.argv[2]); CH = 1200; NPC = {'PLUME': 800, 'BELT': 600, 'RAND': 1000}; CID = {'BELT': 0, 'RAND': 1, 'PLUME': 2}
files = sorted(glob.glob('/mnt/nvme_stage2/aide_sai_micro_ft2/labs/*/cap_c*.npz'))
if '--files' in sys.argv: files = files[:int(sys.argv[sys.argv.index('--files') + 1])]
mine = files[part::nparts]; print('files', len(files), 'mine', len(mine), flush=True)
def oh_rec(e):
    t13 = np.arange(13) * 5.0; ts = np.arange(60) + 0.5; j = np.minimum((ts // 5).astype(int), 11); w = (ts - t13[j]) / 5.0
    return (e[:, j] * (1 - w) + e[:, j + 1] * w).T
KEYS = ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13'); out = {k: [] for k in KEYS + ('lnk', 'cls', 'fid', 'Nk2', 'Mk2', 'H2', 'S2', 'Nk2b', 'Mk2b', 'H2b', 'S2b')}; t0 = time.time()
for fi, f in enumerate(mine):
    seed = (zlib.crc32(f.encode()) + 3) & 0x7fffffff; rs = np.random.RandomState(seed); z = np.load(f); A = {k: [] for k in KEYS}; cl = []
    for c, n in NPC.items():
        if f'{c}__T' not in z.files: continue
        m = z[f'{c}__T'].shape[0]; sl = np.sort(rs.choice(m, min(m, n), replace=False))
        for k in KEYS: A[k].append(z[f'{c}__{k}'][sl].astype(np.float64))
        cl += [CID[c]] * len(sl)
    A = {k: np.concatenate(v) for k, v in A.items()}; cl = np.array(cl, np.int8); n = len(cl); perm = rs.permutation(n)
    for c0 in range(0, n, CH):
        ix = perm[c0:c0 + CH]; nreal = len(ix)
        if nreal < CH: ix = np.concatenate([ix, rs.choice(perm, CH - nreal)])       # pad to the compiled batch size, trimmed below
        lnk = np.zeros(4)
        if rs.rand() < 0.6: lnk[rs.randint(4)] = rs.uniform(-np.log(100), np.log(100))
        else: lnk = rs.uniform(-np.log(100), np.log(100), 4)
        Mk3 = np.zeros((CH, 40, 2)); Mk3[:, :, 0] = A['Mk'][ix]
        st = (jnp.asarray(A['Nk'][ix]), jnp.asarray(Mk3), jnp.asarray(np.stack([A['H'][ix], A['S'][ix]], 1)))
        env = tuple(jnp.asarray(A[k][ix]) for k in ('T', 'P', 'RH')); OH = jnp.asarray(oh_rec(A['OH13'][ix]))
        sb = P.run_split(st, env, OH, P.DT); Nb, Mb, Gb = np.asarray(sb[0]), np.asarray(sb[1][..., 0]), np.asarray(sb[2])
        assert np.isfinite(Nb).all() and np.isfinite(Mb).all() and np.isfinite(Gb).all()
        out['Nk2b'].append(Nb[:nreal].astype(np.float32)); out['Mk2b'].append(Mb[:nreal].astype(np.float32)); out['H2b'].append(Gb[:nreal, 0].astype(np.float32)); out['S2b'].append(Gb[:nreal, 1].astype(np.float32))
        st = P.run_split(st, env, OH, P.DT, scale=dict(zip(P.PROCS, np.exp(lnk))))
        N2, M2, G2 = np.asarray(st[0]), np.asarray(st[1][..., 0]), np.asarray(st[2])
        assert np.isfinite(N2).all() and np.isfinite(M2).all() and np.isfinite(G2).all(), f'non-finite physics label in {f}'
        for k in KEYS: out[k].append(A[k][ix][:nreal].astype(np.float32))
        out['lnk'].append(np.tile(lnk.astype(np.float32), (nreal, 1))); out['cls'].append(cl[ix][:nreal]); out['fid'].append(np.full(nreal, files.index(f), np.int32))
        out['Nk2'].append(N2[:nreal].astype(np.float32)); out['Mk2'].append(M2[:nreal].astype(np.float32)); out['H2'].append(G2[:nreal, 0].astype(np.float32)); out['S2'].append(G2[:nreal, 1].astype(np.float32))
    if fi % 10 == 0: print(f'{fi}/{len(mine)} {time.time()-t0:.0f}s', flush=True)
np.savez(f'rawpw/part{part}.npz', files=np.array(files), **{k: np.concatenate(v) for k, v in out.items()})
print('done', sum(len(x) for x in out['cls']), 'cells', f'{time.time()-t0:.0f}s', flush=True)
