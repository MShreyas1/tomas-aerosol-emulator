"""gen.py CAP OUT [ncell_per_class]: run the physics 6 h (60 x 360 s, split loop == run_fast) on captured cells and record,
every 3rd step, the INPUT and OUTPUT of the coagulation and condensation process steps (dry SO4 only; water is diagnostic).
coag: (Nk, Mk, T, P, RH) -> (Nk, Mk).   cond: (Nk, Mk, H, T, P, RH) -> (Nk, Mk, H)   [cond incl. closing water+mnfix]"""
import sys, numpy as np, jax.numpy as jnp
import procprof as P
cap, out = sys.argv[1], sys.argv[2]; nper = int(sys.argv[3]) if len(sys.argv) > 3 else 28000
z = np.load(cap); parts = {k: [] for k in ('Nk', 'Mk', 'H', 'S', 'T', 'P', 'RH', 'OHsub')}; cls = []
for ci, c in enumerate(('PLUME', 'BELT', 'RAND')):
    N = z[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(0).choice(N, min(N, nper), replace=False))
    for k in parts: parts[k].append(z[f'{c}__{k}'][sl].astype(np.float64))
    cls += [ci] * len(sl)
A = {k: np.concatenate(v) for k, v in parts.items()}; C = len(cls)
Mk3 = np.zeros((C, 40, 2)); Mk3[:, :, 0] = A['Mk']
st = (jnp.asarray(A['Nk']), jnp.asarray(Mk3), jnp.asarray(np.stack([A['H'], A['S']], 1)))
env = tuple(jnp.asarray(A[k]) for k in ('T', 'P', 'RH')); OH = jnp.asarray(A['OHsub'].T)
f32 = lambda a: np.asarray(a, np.float32)
rec = {k: [] for k in ('cgN0', 'cgM0', 'cgN1', 'cgM1', 'cdN0', 'cdM0', 'cdH0', 'cdN1', 'cdM1', 'cdH1', 'step')}
for t in range(60):
    st, _ = P.apply('chem', st, env, OH[t], 1.0)
    st, _ = P.apply('nucl', st, env, OH[t], 1.0)
    a = st; st, _ = P.apply('coag', st, env, OH[t], 1.0)
    b = st; st, _ = P.apply('cond', st, env, OH[t], 1.0)
    if t % 3 == 0:
        rec['cgN0'].append(f32(a[0])); rec['cgM0'].append(f32(a[1][..., 0])); rec['cgN1'].append(f32(b[0])); rec['cgM1'].append(f32(b[1][..., 0]))
        rec['cdN0'].append(f32(b[0])); rec['cdM0'].append(f32(b[1][..., 0])); rec['cdH0'].append(f32(b[2][:, 0]))
        rec['cdN1'].append(f32(st[0])); rec['cdM1'].append(f32(st[1][..., 0])); rec['cdH1'].append(f32(st[2][:, 0]))
        rec['step'].append(np.full(C, t, np.int16))
R = {k: np.concatenate(v) for k, v in rec.items()}
n = len(rec['step'])
for k in ('T', 'P', 'RH'): R[k] = np.tile(A[k].astype(np.float32), n)
R['cls'] = np.tile(np.array(cls, np.int8), n)
np.savez(out, **R); print(out, {k: v.shape for k, v in R.items() if k in ('cgN0', 'cdH0')}, flush=True)
