"""Per-process profile of tomas_jax.fast on captured in-loop cells.

procprof.py CAPFILE OUTNPZ [--max N] [--exp e0,e1,...]

Processes (fast_step order): chem -> nucl(+mnfix) -> [water] coag -> cond(+water+mnfix).
Each process p runs with dt_p = 360 * scale[p]; scale=1 everywhere must reproduce fast_step.
"""
import os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from tomas_jax.fast import FastState, run_fast
from tomas_jax.fast.config import GH2SO4, GSO2, SRTSO4, ICOMP_NODIAG, xk_boundaries
from tomas_jax.fast.step import so2_oxidation
from tomas_jax.fast.nucleation import nucleation_step
from tomas_jax.fast.mnfix import mnfix
from tomas_jax.fast.water import equilibrium_water
from tomas_jax.fast.coagulation_pallas import coagulation_step_pallas as coag_fn
from tomas_jax.fast.condensation import condensation_step

DT = 360.0; NS = 60; BOX = 1.0e6
CAP_COAG, CAP_COND, CMAX = 256, 40, 0.05    # production knobs (tomas_fast.py)
PROCS = ('chem', 'nucl', 'coag', 'cond')
XK = xk_boundaries()
xk = np.asarray(XK)
mmid = np.sqrt(xk[:-1] * xk[1:])
dp_nm = (6 * mmid / (np.pi * 1770.0)) ** (1 / 3) * 1e9   # dry SO4 diameter at bin mass mid


@jax.jit
def p_chem(Nk, Mk, Gc, T, P, RH, oh, s):
    return Nk, Mk, so2_oxidation(Gc, T, P, RH, DT * s, oh)

@jax.jit
def p_nucl(Nk, Mk, Gc, T, s):
    Nk, Mk, Gc = nucleation_step(Nk, Mk, Gc, T, jnp.full_like(T, BOX), DT * s, 1.0)
    Nk, Mk = mnfix(Nk, Mk, XK, ICOMP_NODIAG)
    return Nk, Mk, Gc

@jax.jit
def p_coag(Nk, Mk, Gc, T, P, RH, s):
    Mk = equilibrium_water(Mk, T, RH)
    Nk, Mk, ovf, hit, nsub = coag_fn(Nk, Mk, XK, T, P, jnp.full_like(T, BOX), DT * s,
                                     c_max=CMAX, n_sub_cap=CAP_COAG)
    return Nk, Mk, Gc, ovf[:, SRTSO4], nsub

@jax.jit
def p_cond(Nk, Mk, Gc, T, P, RH, s):
    Nk, Mk, Gc, hit = condensation_step(Nk, Mk, Gc, XK, T, P, jnp.full_like(T, BOX), DT * s,
                                        alpha=1.0, n_sub_cap=CAP_COND)
    Mk = equilibrium_water(Mk, T, RH)
    Nk, Mk = mnfix(Nk, Mk, XK, ICOMP_NODIAG)
    return Nk, Mk, Gc


def apply(p, st, env, oh, s):
    Nk, Mk, Gc = st
    T, P, RH = env
    if p == 'chem': return p_chem(Nk, Mk, Gc, T, P, RH, oh, s), None
    if p == 'nucl': return p_nucl(Nk, Mk, Gc, T, s), None
    if p == 'coag':
        Nk, Mk, Gc, ovf, nsub = p_coag(Nk, Mk, Gc, T, P, RH, s); return (Nk, Mk, Gc), (ovf, nsub)
    if p == 'cond': return p_cond(Nk, Mk, Gc, T, P, RH, s), None


def metrics(st):
    Nk, Mk, Gc = [np.asarray(a) for a in st]
    m = Mk[..., SRTSO4]
    N = Nk.sum(-1)
    big = dp_nm >= 50
    v = Nk * mmid / 1770.0; a = Nk * (np.pi * (6 * mmid / (np.pi * 1770.0)) ** (2 / 3))
    reff = 3 * v.sum(-1) / np.maximum(a.sum(-1), 1e-300) * 1e9   # nm, dry, bin-mid
    return dict(N=N, N50=(Nk * big).sum(-1), M=m.sum(-1), H=Gc[:, GH2SO4], S=Gc[:, GSO2], reff=reff,
                Stot=m.sum(-1) / 96. + Gc[:, GH2SO4] / 98. + Gc[:, GSO2] / 64.)


def run_split(st, env, OH, delta, scale=None, timing=None, budget=None, nsteps=NS):
    """Lie splitting at block length delta [s] (multiple of DT); every process
    sub-integrated at DT inside the block. delta=DT == fast_step."""
    scale = scale or {}
    k = int(round(delta / DT)); assert k * DT == delta and nsteps % k == 0
    for b in range(nsteps // k):
        for p in PROCS:
            for i in range(k):
                t = b * k + i
                m0 = metrics(st) if budget is not None else None
                if timing is not None:
                    jax.block_until_ready(st); t0 = time.perf_counter()
                st, extra = apply(p, st, env, OH[t % OH.shape[0]], scale.get(p, 1.0))
                if timing is not None:
                    jax.block_until_ready(st); timing[p].append(time.perf_counter() - t0)
                    if p == 'coag': timing['coag_nsub'].append(int(extra[1]))
                if budget is not None:
                    m1 = metrics(st)
                    for q in ('N', 'N50', 'M', 'H'):
                        budget[p][q] += m1[q] - m0[q]
    return st


def main():
    cap, out = sys.argv[1], sys.argv[2]
    nmax = int(sys.argv[sys.argv.index('--max') + 1]) if '--max' in sys.argv else 10 ** 9
    exps = sys.argv[sys.argv.index('--exp') + 1].split(',') if '--exp' in sys.argv else ['e0', 'e1', 'e2', 'e3']
    z = np.load(cap)
    cls = []; parts = {k: [] for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OHsub')}
    for c in ('PLUME', 'BELT', 'RAND'):
        n = min(z[f'{c}__idx'].shape[0], nmax)
        sl = np.sort(np.random.RandomState(0).choice(z[f'{c}__idx'].shape[0], n, replace=False))
        for k in parts: parts[k].append(z[f'{c}__{k}'][sl].astype(np.float64))
        cls += [c] * n
    cls = np.array(cls)
    A = {k: np.concatenate(v) for k, v in parts.items()}
    C = len(cls); print('cells', {c: int((cls == c).sum()) for c in ('PLUME', 'BELT', 'RAND')}, flush=True)
    Mk3 = np.zeros((C, 40, 2)); Mk3[:, :, SRTSO4] = A['Mk']
    Gc = np.zeros((C, 2)); Gc[:, GH2SO4] = A['H']; Gc[:, GSO2] = A['S']
    env = tuple(jnp.asarray(A[k]) for k in ('T', 'P', 'RH'))
    OH = jnp.asarray(A['OHsub'].T)   # (60, C)
    st0 = (jnp.asarray(A['Nk']), jnp.asarray(Mk3), jnp.asarray(Gc))
    R = dict(cls=cls, P=A['P'], T=A['T'], RH=A['RH'], dp_nm=dp_nm)
    for k, v in metrics(st0).items(): R[f'm0_{k}'] = v

    if '--ref' in sys.argv:
        Rp = np.load(sys.argv[sys.argv.index('--ref') + 1])
    # e0: my split step at delta=DT vs production run_fast (fast_step), same knobs
    st_ref = run_split(st0, env, OH, DT)
    for k, v in metrics(st_ref).items(): R[f'ref_{k}'] = v
    if 'e0' in exps:
        fs = FastState.create(Nk=A['Nk'], Mk=Mk3, Gc=Gc, xk=xk, temp=A['T'], pres=A['P'], boxvol=BOX, rh=A['RH'])
        t0 = time.perf_counter()
        fs2, dg = run_fast(fs, NS, dt=DT, oh_conc=np.asarray(OH), alpha=1.0, fn_scale=1.0,
                           coag_sub_cap=CAP_COAG, cond_sub_cap=CAP_COND, coag_c_max=CMAX)
        jax.block_until_ready(fs2.Nk); twall = time.perf_counter() - t0
        t0 = time.perf_counter()
        fs2, dg = run_fast(fs, NS, dt=DT, oh_conc=np.asarray(OH), alpha=1.0, fn_scale=1.0,
                           coag_sub_cap=CAP_COAG, cond_sub_cap=CAP_COND, coag_c_max=CMAX)
        jax.block_until_ready(fs2.Nk); twall = time.perf_counter() - t0
        mr = metrics((fs2.Nk, fs2.Mk, fs2.Gc))
        for k in ('N', 'M', 'H'):
            d = np.abs(mr[k] - R[f'ref_{k}']) / np.maximum(np.abs(mr[k]), 1e-300)
            print(f'e0 {k}: max rel diff split(DT) vs run_fast {d.max():.2e}', flush=True)
        R['e0_runfast_s'] = twall; print(f'e0 run_fast fused 6h: {twall:.2f} s for {C} cells', flush=True)

    if 'e1' in exps:   # timing + per-process budget (unfused python loop; second pass is timed)
        timing = {p: [] for p in PROCS}; timing['coag_nsub'] = []
        run_split(st0, env, OH, DT, timing=timing, nsteps=6)
        timing = {p: [] for p in PROCS}; timing['coag_nsub'] = []
        budget = {p: {q: np.zeros(C) for q in ('N', 'N50', 'M', 'H')} for p in PROCS}
        run_split(st0, env, OH, DT, timing=timing, budget=budget)
        for p in PROCS:
            R[f'e1_t_{p}'] = np.array(timing[p])
            for q in budget[p]: R[f'e1_b_{p}_{q}'] = budget[p][q]
        R['e1_coag_nsub'] = np.array(timing['coag_nsub'])
        tot = sum(np.sum(timing[p]) for p in PROCS)
        print('e1 time/6h (unfused):', {p: round(float(np.sum(timing[p])), 2) for p in PROCS}, f'total {tot:.2f}s', flush=True)

    if 'e2' in exps:   # splitting block length
        for delta in (1800., 3600., 10800., 21600.):
            st = run_split(st0, env, OH, delta)
            for k, v in metrics(st).items(): R[f'e2_{int(delta)}_{k}'] = v
            print('e2 done', delta, flush=True)

    if 'e2b' in exps:   # coag split off at delta; chem/nucl/cond coupled at DT. lie = block then coag; strang = coag/2, block, coag/2
        for delta in (1800., 3600., 10800., 21600.):
            k = int(delta / DT)
            for mode in ('lie', 'strang'):
                st = st0
                for b in range(NS // k):
                    if mode == 'strang':
                        for i in range(k): st, _ = apply('coag', st, env, None, 0.5)
                    for i in range(k):
                        t = b * k + i
                        for p in ('chem', 'nucl', 'cond'): st, _ = apply(p, st, env, OH[t], 1.0)
                    if mode == 'strang':
                        for i in range(k): st, _ = apply('coag', st, env, None, 0.5)
                    else:
                        for i in range(k): st, _ = apply('coag', st, env, None, 1.0)
                for kk, v in metrics(st).items(): R[f'e2b_{mode}_{int(delta)}_{kk}'] = v
                print('e2b done', mode, delta, flush=True)

    if 'e3' in exps:   # rate perturbations (6 h), one-at-a-time and one pair
        cases = {f'{p}_{s}': {p: s} for p in PROCS for s in (0.9, 1.1)}
        cases.update({f'{p}_0': {p: 0.0} for p in PROCS})
        cases['coag_1.1+cond_1.1'] = {'coag': 1.1, 'cond': 1.1}
        cases['nucl_1.1+cond_1.1'] = {'nucl': 1.1, 'cond': 1.1}
        for name, sc in cases.items():
            st = run_split(st0, env, OH, DT, scale=sc)
            for k, v in metrics(st).items(): R[f'e3_{name}_{k}'] = v
            print('e3 done', name, flush=True)
    np.savez(out, **R)
    print('wrote', out)


if __name__ == '__main__':
    main()
