"""phys5d.py OUT : numerical 5-day box reference (360-s loop) on the held-out cells (cme_inj_d690 c0003, seed-2 selection) at k=1 and each process x0.9 / x1.1.
Saves per-bin N, M and H at 6 h and 5 d."""
import sys, numpy as np, jax, jax.numpy as jnp
import procprof as P
P.CAP_COAG, P.CAP_COND = 32768, 4096      # phys5dw: wide rates x0.1 / x10 (and x0.01 / x100), raised caps
z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz'); R = {'dp_nm': P.dp_nm}
VAR = [('base', {})] + [(f'{p}_x{k:g}', {p: k}) for p in P.PROCS for k in (0.01, 0.1, 10.0, 100.0)]
for c, n in (('PLUME', 2000), ('BELT', 3000), ('RAND', 3000)):
    Nc = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Nc, min(Nc, n), replace=False))
    g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64)
    Mk3 = np.zeros((len(sl), 40, 2)); Mk3[:, :, 0] = g('Mk')
    st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
    env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T)
    for v, sc in VAR:
        st = st0
        for d in range(20):
            st = P.run_split(st, env, OH, P.DT, scale=sc)
            if d in (0, 19):
                h = '6h' if d == 0 else '5d'
                R[f'{c}_{v}_{h}_N'] = np.asarray(st[0]); R[f'{c}_{v}_{h}_M'] = np.asarray(st[1][..., 0]); R[f'{c}_{v}_{h}_H'] = np.asarray(st[2][:, 0])
        print(c, v, flush=True)
np.savez(sys.argv[1], **R)
