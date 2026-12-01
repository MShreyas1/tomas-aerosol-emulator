"""rung1.py : is the 6-h response to process-rate scaling large compared with the transformer's own 6-h error? Held-out cells (cme_inj_d690 c0003).
Also: effect of rebuilding the 60-substep OH from the 13 stored endpoints (needed to relabel the non-benchmark training captures)."""
import sys, numpy as np, jax, jax.numpy as jnp
import procprof as P
dp = P.dp_nm; edges = [0, 10, 30, 50, 100, 200, 400, 800, 1e9]
z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz'); tf = np.load('tf_r7a.npz')
def oh_rec(e):   # (C,13) endpoints -> (60,C) substep centres, linear
    t13 = np.arange(13) * 5.0; ts = np.arange(60) + 0.5; j = np.minimum((ts // 5).astype(int), 11); w = (ts - t13[j]) / 5.0
    return (e[:, j] * (1 - w) + e[:, j + 1] * w).T
for c, n in (('PLUME', 4000), ('BELT', 10000), ('RAND', 10000)):
    Nc = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Nc, min(Nc, n), replace=False))
    g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64)
    Mk3 = np.zeros((len(sl), 40, 2)); Mk3[:, :, 0] = g('Mk')
    st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
    env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T); OHr = jnp.asarray(oh_rec(g('OH13')))
    def run(scale, oh=OH):
        st = P.run_split(st0, env, oh, P.DT, scale=scale); return np.asarray(st[0]), np.asarray(st[1][..., 0]), np.asarray(st[2][:, 0])
    ref = run({}); rec = run({}, OHr)
    def bands(x, r): return [100 * (x[:, (dp >= lo) & (dp < hi)].sum() / r[:, (dp >= lo) & (dp < hi)].sum() - 1) for lo, hi in zip(edges[:-1], edges[1:])]
    print(f'== {c}  % change of class-total per band (<10,10-30,30-50,50-100,100-200,200-400,400-800,>800 nm) | H2SO4 gas')
    fmt = lambda b: ' '.join(f'{v:+7.2f}' for v in b)
    print(f'  rebuilt-OH vs true-OH physics   N {fmt(bands(rec[0], ref[0]))} | H {100*(rec[2].sum()/ref[2].sum()-1):+.2f}')
    print(f'                                  M {fmt(bands(rec[1], ref[1]))}')
    print(f'  transformer r7a 6-h error       N {fmt(bands(tf[f"{c}_6h_N"], ref[0]))} | H {100*(tf[f"{c}_6h_H"].sum()/ref[2].sum()-1):+.2f}')
    print(f'                                  M {fmt(bands(tf[f"{c}_6h_M"], ref[1]))}')
    for p in P.PROCS:
        for k in (0.5, 0.9, 1.1, 2.0):
            r = run({p: k})
            print(f'  physics {p} x{k:<4}               N {fmt(bands(r[0], ref[0]))} | H {100*(r[2].sum()/ref[2].sum()-1):+.2f}')
            print(f'                                  M {fmt(bands(r[1], ref[1]))}')
