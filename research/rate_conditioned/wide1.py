"""wide1.py : is the numerical scheme still valid when a process rate is scaled by 0.01 .. 100 (dt*k inside each 360-s step)? Held-out cells (cme_inj_d690 c0003),
1000 cells per class, 6 h. Reports: coag shared substeps needed / cap hits, cond cap hits, sulfur conservation, finiteness, wall time; at production caps and raised caps."""
import sys, time, numpy as np, jax, jax.numpy as jnp
import procprof as P
from tomas_jax.fast.config import SRTSO4, ICOMP_NODIAG, GH2SO4, GSO2
from tomas_jax.fast.water import equilibrium_water
from tomas_jax.fast.mnfix import mnfix
from tomas_jax.fast.condensation import condensation_step
from tomas_jax.fast.coagulation_pallas import coagulation_step_pallas as coag_fn
XK = P.XK
def mk(capc, capd):
    @jax.jit
    def coag(Nk, Mk, T, Pr, RH, s):
        Mk = equilibrium_water(Mk, T, RH); Nk, Mk, ovf, hit, nsub = coag_fn(Nk, Mk, XK, T, Pr, jnp.full_like(T, P.BOX), P.DT * s, c_max=P.CMAX, n_sub_cap=capc)
        return Nk, Mk, ovf[:, SRTSO4], hit, nsub
    @jax.jit
    def cond(Nk, Mk, Gc, T, Pr, RH, s):
        Nk, Mk, Gc, hit = condensation_step(Nk, Mk, Gc, XK, T, Pr, jnp.full_like(T, P.BOX), P.DT * s, alpha=1.0, n_sub_cap=capd)
        Mk = equilibrium_water(Mk, T, RH); Nk, Mk = mnfix(Nk, Mk, XK, ICOMP_NODIAG); return Nk, Mk, Gc, hit
    return coag, cond
def run(st, env, OH, sc, coag, cond):
    Nk, Mk, Gc = st; T, Pr, RH = env; nmax = 0; hc = 0; hd = 0; ovf = 0.
    for t in range(60):
        (Nk, Mk, Gc), _ = P.apply('chem', (Nk, Mk, Gc), env, OH[t], sc.get('chem', 1.0)); (Nk, Mk, Gc), _ = P.apply('nucl', (Nk, Mk, Gc), env, OH[t], sc.get('nucl', 1.0))
        Nk, Mk, o, h, ns = coag(Nk, Mk, T, Pr, RH, sc.get('coag', 1.0)); nmax = max(nmax, int(ns)); hc += int(np.asarray(h).sum()); ovf += float(np.asarray(o).sum())
        Nk, Mk, Gc, h = cond(Nk, Mk, Gc, T, Pr, RH, sc.get('cond', 1.0)); hd += int(np.asarray(h).sum())
    return (Nk, Mk, Gc), nmax, hc, hd, ovf
z = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/caps/cme_inj_d690/cap_c0003.npz')
stot = lambda st: float((np.asarray(st[1][..., 0]).sum(-1) / 96. + np.asarray(st[2][:, 0]) / 98. + np.asarray(st[2][:, 1]) / 64.).sum())
for c in ('PLUME', 'RAND'):
    sl = np.sort(np.random.RandomState(3).choice(z[f'{c}__idx'].shape[0], 1000, replace=False)); g = lambda k: z[f'{c}__{k}'][sl].astype(np.float64)
    Mk3 = np.zeros((1000, 40, 2)); Mk3[:, :, 0] = g('Mk'); st0 = (jnp.asarray(g('Nk')), jnp.asarray(Mk3), jnp.asarray(np.stack([g('H'), g('S')], 1)))
    env = tuple(jnp.asarray(g(k)) for k in ('T', 'P', 'RH')); OH = jnp.asarray(g('OHsub').T); S0 = stot(st0)
    for capc, capd in ((256, 40), (32768, 4096)):
        coag, cond = mk(capc, capd); run(st0, env, OH, {}, coag, cond); res = {}
        for p in P.PROCS:
            for k in (0.01, 0.1, 10., 100.):
                t0 = time.perf_counter(); st, nmax, hc, hd, ovf = run(st0, env, OH, {p: k}, coag, cond); jax.block_until_ready(st); dt = time.perf_counter() - t0
                N = np.asarray(st[0]); M = np.asarray(st[1][..., 0]); res[(p, k)] = (N.sum(), M.sum())
                print(f'{c} caps {capc}/{capd} {p} x{k:<6}: finite {bool(np.isfinite(N).all() and np.isfinite(M).all())} coag nsub max {nmax:6d} coag cap-hit cell-steps {hc:6d} cond cap-hit {hd:6d} | S total {100*(stot(st)/S0-1):+.4f}% (+ovf {100*ovf/96./S0:.4f}%) | N {N.sum():.3e} M {M.sum():.4e} | {dt:.1f}s', flush=True)
