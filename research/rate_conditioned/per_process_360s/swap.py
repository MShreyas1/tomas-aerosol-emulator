"""swap.py CAPFILE NDAYS variant[,variant...]   variants: emu:<rundir>  cap1  nocoag  coag11  condemu:<rundir>
In-loop falsifier: 360-s split loop with ONE process replaced; compare with the physics loop on the same cells."""
import sys, numpy as np, jax, jax.numpy as jnp, time
import procprof as P
from tomas_jax.fast.config import SRTSO4, ICOMP_NODIAG, GH2SO4
from tomas_jax.fast.water import equilibrium_water
from tomas_jax.fast.mnfix import mnfix
from tomas_jax.fast.coagulation_pallas import coagulation_step_pallas as coag_fn
cap, ndays, variants = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(',')
XK = P.XK; xmid = jnp.sqrt(XK[:-1] * XK[1:])
def mlp(run):
    W = np.load(f'{run}/weights.npz'); nl = sum(k.startswith('w') for k in W.files)
    Ws = [(jnp.asarray(W[f'w{j}'], jnp.float32).T, jnp.asarray(W[f'b{j}'], jnp.float32)) for j in range(nl)]
    mu, sd, ysd = (jnp.asarray(W[k], jnp.float32) for k in ('mu', 'sd', 'ysd')); F, FH, S = float(W['F_N']), float(W['F_H']), float(W['S'])
    def f(X):
        h = (X.astype(jnp.float32) - mu) / sd
        for j, (w, b) in enumerate(Ws):
            h = h @ w + b
            if j < nl - 1: h = jax.nn.gelu(h, approximate=False)
        return (jnp.sinh(jnp.clip(h * ysd, -9.2, 9.2)) * S).astype(jnp.float64)     # |dx| <= ~5
    return f, F, FH
def make_emu_coag(run):
    f, F, FH = mlp(run)
    @jax.jit
    def step(Nk, Mk, Gc, T, P_, RH, s):
        M = Mk[..., SRTSO4]; x0 = jnp.log(Nk + F); m0 = jnp.log(M + F * xmid)
        X = jnp.concatenate([x0, m0 - x0 - jnp.log(xmid), ((T - 220.) / 20.)[:, None], (jnp.log(P_) / 10.)[:, None], RH[:, None]], 1)
        d = f(X)
        N1 = jnp.maximum(jnp.exp(x0 + d[:, :40]) - F, 0.); M1 = jnp.maximum(jnp.exp(m0 + d[:, 40:]) - F * xmid, 0.)
        M1 = M1 * (M.sum(1) / jnp.maximum(M1.sum(1), 1e-300))[:, None]          # coagulation conserves dry mass
        Mk1 = equilibrium_water(jnp.stack([M1, jnp.zeros_like(M1)], -1), T, RH)
        N1, Mk1 = mnfix(N1, Mk1, XK, ICOMP_NODIAG)
        return N1, Mk1, Gc
    return step
def make_emu_cond(run):
    f, F, FH = mlp(run)
    @jax.jit
    def step(Nk, Mk, Gc, T, P_, RH, s):
        M = Mk[..., SRTSO4]; H = Gc[:, GH2SO4]; x0 = jnp.log(Nk + F); m0 = jnp.log(M + F * xmid); h0 = jnp.log(H + FH)
        X = jnp.concatenate([x0, m0 - x0 - jnp.log(xmid), ((T - 220.) / 20.)[:, None], (jnp.log(P_) / 10.)[:, None], RH[:, None], ((h0 + 35.) / 5.)[:, None]], 1)
        d = f(X)
        N1 = jnp.maximum(jnp.exp(x0 + d[:, :40]) - F, 0.); M1 = jnp.maximum(jnp.exp(m0 + d[:, 40:80]) - F * xmid, 0.)
        H1 = jnp.clip(jnp.exp(h0 + d[:, 80]) - FH, 0., H)                       # condensation only removes gas
        M1 = M1 * ((M.sum(1) + (H - H1) * 96. / 98.) / jnp.maximum(M1.sum(1), 1e-300))[:, None]   # sulfur closure
        Mk1 = equilibrium_water(jnp.stack([M1, jnp.zeros_like(M1)], -1), T, RH)
        N1, Mk1 = mnfix(N1, Mk1, XK, ICOMP_NODIAG)
        return N1, Mk1, Gc.at[:, GH2SO4].set(H1)
    return step
@jax.jit
def coag_cap1(Nk, Mk, Gc, T, P_, RH, s):
    Mk = equilibrium_water(Mk, T, RH)
    Nk, Mk, ovf, hit, nsub = coag_fn(Nk, Mk, XK, T, P_, jnp.full_like(T, P.BOX), P.DT * s, c_max=P.CMAX, n_sub_cap=1)
    return Nk, Mk, Gc
z = np.load(cap); res = {}
for c, n in (('PLUME', 4000), ('BELT', 10000), ('RAND', 10000)):
    Ncell = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Ncell, min(Ncell, n), replace=False))
    g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64)
    Mk3 = np.zeros((len(sl), 40, 2)); Mk3[:, :, 0] = g('Mk')
    st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
    env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T)
    def run(variant):
        st = st0; emu = None; cemu = None; scale = {}
        if variant.startswith('emu:'): emu = make_emu_coag(variant[4:])
        if variant.startswith('cemu:'): cemu = make_emu_cond(variant[5:])
        if variant.startswith('both:'): a, b = variant[5:].split(':'); emu = make_emu_coag(a); cemu = make_emu_cond(b)
        if variant == 'cond11': scale = {'cond': 1.1}
        if variant == 'nocond': scale = {'cond': 0.0}
        if variant == 'cap1': emu = coag_cap1
        if variant == 'nocoag': scale = {'coag': 0.0}
        if variant == 'coag11': scale = {'coag': 1.1}
        tco = 0.
        for t in range(int(ndays * 240)):
            for p in P.PROCS:
                if p == 'coag' and emu is not None:
                    jax.block_until_ready(st); t0 = time.perf_counter(); st = emu(*st, *env, 1.0); jax.block_until_ready(st); tco += time.perf_counter() - t0
                elif p == 'cond' and cemu is not None:
                    st = cemu(*st, *env, 1.0)
                else:
                    if p == 'coag': jax.block_until_ready(st); t0 = time.perf_counter()
                    st, _ = P.apply(p, st, env, OH[t % 60], scale.get(p, 1.0))
                    if p == 'coag': jax.block_until_ready(st); tco += time.perf_counter() - t0
        return P.metrics(st), tco
    ref, tref = run('phys')
    for v in variants:
        m, tv = run(v); w = ref['M']
        e50 = np.abs(m['N50'] - ref['N50']) / np.maximum(ref['N50'], 1e-300)
        print(f"{c:5s} {ndays:g}d {v.replace('runs/',''):22s}: N sum {100*(m['N'].sum()/ref['N'].sum()-1):+8.2f}% | N50 sum {100*(m['N50'].sum()/ref['N50'].sum()-1):+7.2f}% cell p50 {100*np.median(e50):.2f}% p99 {100*np.percentile(e50,99):.1f}% | M sum {100*(m['M'].sum()/ref['M'].sum()-1):+.3f}% | reff M-wtd {100*np.sum(w*(m['reff']/ref['reff']-1))/w.sum():+.2f}% | H sum {100*(m['H'].sum()/ref['H'].sum()-1):+.1f}% | finite {bool(np.isfinite(m['N']).all())} | coag time {tv:.1f}s vs phys {tref:.1f}s", flush=True)
