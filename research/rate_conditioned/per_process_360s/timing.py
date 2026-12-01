"""timing.py CAPFILE : per-360-s-step wall time of each physics process vs emulator operators, all cells of a capture, idle GPU."""
import sys, numpy as np, jax, jax.numpy as jnp, time
cap = sys.argv[1]; sys.argv = ['x', cap, '0', 'cap1']
src = open('swap.py').read().split("z = np.load(cap)")[0]; exec(src)
z = np.load(cap); parts = {k: [] for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OHsub')}
for c in ('PLUME', 'BELT', 'RAND'):
    for k in parts: parts[k].append(z[f'{c}__{k}'].astype(np.float64))
A = {k: np.concatenate(v) for k, v in parts.items()}; C = A['T'].shape[0]
Mk3 = np.zeros((C, 40, 2)); Mk3[:, :, 0] = A['Mk']
st = (jnp.asarray(A['Nk']), jnp.asarray(Mk3), jnp.asarray(np.stack([A['H'], A['S']], 1)))
env = tuple(jnp.asarray(A[k]) for k in ('T', 'P', 'RH')); OH = jnp.asarray(A['OHsub'].T)
ops = {'phys chem': lambda s: P.apply('chem', s, env, OH[0], 1.0)[0], 'phys nucl': lambda s: P.apply('nucl', s, env, OH[0], 1.0)[0],
       'phys coag': lambda s: P.apply('coag', s, env, OH[0], 1.0)[0], 'phys cond': lambda s: P.apply('cond', s, env, OH[0], 1.0)[0],
       'phys coag 1 substep': lambda s: coag_cap1(*s, *env, 1.0)}
ec = make_emu_coag('runs/coag_v2'); ed = make_emu_cond('runs/cond_v1')
ops['emu coag (768x4 + closure)'] = lambda s: ec(*s, *env, 1.0); ops['emu cond (768x4 + closure)'] = lambda s: ed(*s, *env, 1.0)
f, F, FH = mlp('runs/coag_v2'); fj = jax.jit(f); X = jnp.zeros((C, 83), jnp.float32)
print('cells', C)
# advance 5 physics steps so the state is a typical in-loop one
for t in range(5):
    for p in P.PROCS: st, _ = P.apply(p, st, env, OH[t], 1.0)
_, _, _, _, nsub = P.p_coag(*st, *env, 1.0); print('coag shared substeps on this state:', int(nsub))
for name, op in ops.items():
    r = op(st); jax.block_until_ready(r); ts = []
    for i in range(20):
        t0 = time.perf_counter(); r = op(st); jax.block_until_ready(r); ts.append(time.perf_counter() - t0)
    print(f'{name:28s} {1e3*np.median(ts):8.2f} ms/step  {1e9*np.median(ts)/C:8.1f} ns/cell/step  -> {60*1e6*np.median(ts)/C:7.2f} us/cell/6h')
r = fj(X); jax.block_until_ready(r); ts = []
for i in range(20):
    t0 = time.perf_counter(); r = fj(X); jax.block_until_ready(r); ts.append(time.perf_counter() - t0)
print(f'{"MLP forward only (768x4)":28s} {1e3*np.median(ts):8.2f} ms/step  {1e9*np.median(ts)/C:8.1f} ns/cell/step  -> {60*1e6*np.median(ts)/C:7.2f} us/cell/6h')
