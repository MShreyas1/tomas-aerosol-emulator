"""gen_eval.py : held-out falsifier set. Benchmark-scenario states (never trained on): cme_{inj,ctrl}_d690 cap_c0003, 4000 cells per class (seed 2),
physics 6 h at k=1 and each process at x0.5, x0.9, x1.1, x2 (true 60-substep OH). -> eval_set.npz"""
import numpy as np, jax, jax.numpy as jnp
import procprof as P
P.CAP_COAG, P.CAP_COND = 32768, 4096
R = {}; VAR = [('base', {})] + [(f'{p}_{k}', {p: k}) for p in P.PROCS for k in (0.01, 0.1, 10.0, 100.0)]
for cap in ('cme_inj_d690', 'cme_ctrl_d690'):
    z = np.load(f'/mnt/nvme_stage2/aide_sai_micro_ft/caps/{cap}/cap_c0003.npz')
    for c in ('PLUME', 'BELT', 'RAND'):
        if f'{c}__T' not in z.files: continue
        Nc = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Nc, min(Nc, 4000), replace=False))
        g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64); t = f'{cap}/{c}'
        for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OH13'): R[f'{t}/{k}'] = g(k).astype(np.float32)
        Mk3 = np.zeros((len(sl), 40, 2)); Mk3[:, :, 0] = g('Mk')
        st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
        env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T)
        for v, sc in VAR:
            st = P.run_split(st0, env, OH, P.DT, scale=sc)
            R[f'{t}/{v}/N'] = np.asarray(st[0]).astype(np.float32); R[f'{t}/{v}/M'] = np.asarray(st[1][..., 0]).astype(np.float32); R[f'{t}/{v}/H'] = np.asarray(st[2][:, 0]).astype(np.float32)
        print(t, len(sl), flush=True)
np.savez('eval_set_wide.npz', **R)
