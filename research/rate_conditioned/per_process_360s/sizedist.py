"""sizedist.py CAPFILE NDAYS OUT : per-bin number and dry-SO4-mass distributions after NDAYS, physics loop vs emulator-swapped loops."""
import sys, numpy as np, jax, jax.numpy as jnp, time
cap, ndays, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; sys.argv = ['x', cap, '0', 'cap1']
ND = ndays; exec(open("swap.py").read().split("z = np.load(cap)")[0]); ndays = ND
V = {'phys': (None, None), 'coag_emu': ('runs/coag_v2', None), 'coag_emu_small': ('runs/coag_v1s', None), 'cond_emu': (None, 'runs/cond_v1'),
     'both': ('runs/coag_v2', 'runs/cond_v1'), 'both_small': ('runs/coag_v1s', 'runs/cond_v1')}
z = np.load(cap); R = {'dp_nm': P.dp_nm}
for c, n in (('PLUME', 4000), ('BELT', 10000), ('RAND', 10000)):
    Ncell = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Ncell, min(Ncell, n), replace=False))
    g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64)
    Mk3 = np.zeros((len(sl), 40, 2)); Mk3[:, :, 0] = g('Mk')
    st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
    env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T)
    R[f'{c}_init_N'] = np.asarray(st0[0]); R[f'{c}_init_M'] = np.asarray(st0[1][..., 0])
    for v, (a, b) in V.items():
        emu = make_emu_coag(a) if a else None; cemu = make_emu_cond(b) if b else None; st = st0
        for t in range(int(ndays * 240)):
            for p in P.PROCS:
                if p == 'coag' and emu is not None: st = emu(*st, *env, 1.0)
                elif p == 'cond' and cemu is not None: st = cemu(*st, *env, 1.0)
                else: st, _ = P.apply(p, st, env, OH[t % 60], 1.0)
        R[f'{c}_{v}_N'] = np.asarray(st[0]); R[f'{c}_{v}_M'] = np.asarray(st[1][..., 0]); print(c, v, 'done', flush=True)
np.savez(out, **R)
