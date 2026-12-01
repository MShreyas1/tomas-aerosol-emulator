import numpy as np, sys
R = np.load(sys.argv[1]); dp = R['dp_nm']; V = ('coag_emu', 'coag_emu_small', 'cond_emu', 'both', 'both_small')
edges = [0, 10, 30, 50, 100, 200, 400, 800, 1e9]
for c in ('PLUME', 'BELT', 'RAND'):
    print(f'== {c}: class-total per size band, emulated/physics - 1 (%), number then mass; phys share of total in brackets')
    for q in ('N', 'M'):
        ref = R[f'{c}_phys_{q}']; tot = ref.sum()
        print(f' {q}  band(nm)   ' + ' '.join(f'{v:>14s}' for v in V) + '   phys share   init/phys-1')
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (dp >= lo) & (dp < hi); r = ref[:, m].sum()
            print(f'    {lo:4.0f}-{min(hi,9999):4.0f}  ' + ' '.join(f'{100*(R[f"{c}_{v}_{q}"][:, m].sum()/r-1):+13.1f}%' for v in V) + f'   {100*r/tot:8.3f}%   {100*(R[f"{c}_init_{q}"][:, m].sum()/r-1):+9.1f}%')
    # shape skill: per-cell log-space RMSE over bins holding 99.9% of phys quantity, and median diameters
    for q in ('N', 'M'):
        ref = R[f'{c}_phys_{q}']
        def med(x): 
            cs = np.cumsum(x.sum(0)); return np.interp(0.5 * cs[-1], cs, dp)
        s = []
        for v in V + ('init',):
            x = R[f'{c}_{v}_{q}']; w = ref / ref.sum(1, keepdims=True); ok = (ref > 0) & (x > 0)
            e = np.sqrt(np.sum(np.where(ok, w * np.log(np.where(ok, x, 1) / np.where(ok, ref, 1)) ** 2, 0), 1))
            s.append(f'{v} rms-ln {np.median(e):.3f} (p95 {np.percentile(e,95):.2f}) med-D {med(x):.0f}')
        print(f' {q} shape, per-cell {q}-weighted rms ln(emu/phys) over bins; class median diameter nm (phys {med(ref):.0f}): ' + ' | '.join(s))
