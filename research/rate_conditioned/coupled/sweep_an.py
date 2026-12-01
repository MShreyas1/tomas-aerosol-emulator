import numpy as np, glob, os
R = 'repo/runs'; names = ['base'] + [f'{p}{s}' for s in ('11', '09') for p in ('chem', 'nucl', 'coag', 'cond')]
ts = {}
for n in names:
    f = f'{R}/sw_{n}/coupled_timeseries_sw_{n}.npz'
    if not os.path.exists(f): f = f'{R}/sw_{n}/coupled_timeseries_sw_{n}_ckpt.npz'
    if os.path.exists(f): ts[n] = np.load(f, allow_pickle=True)
print('runs found:', {n: len(ts[n]['hours']) for n in ts})
Q = ('aod550', 'arf_toa', 'reff_nm', 'meanDp_mass_nm', 'Nburden', 'Mburden', 'SO2burden', 'H2SO4burden', 'settleM_cum')
b = ts['base']
for day in (5, 10, 20, 30):
    i = day * 4 - 1
    if len(b['hours']) <= i: continue
    print(f'--- day {day} after perturbation onset: elasticity d ln X / d ln k  (base value first)')
    print('proc      ' + ' '.join(f'{q[:11]:>11s}' for q in Q))
    print('base      ' + ' '.join(f'{float(b[q][i]):11.4g}' for q in Q))
    for n in names[1:]:
        if n not in ts or len(ts[n]['hours']) <= i: continue
        k = 1.1 if n.endswith('11') else 0.9
        row = []
        for q in Q:
            x, x0 = float(ts[n][q][i]), float(b[q][i])
            if q == 'settleM_cum': x, x0 = x - float(ts[n][q][0]), x0 - float(b[q][0])
            row.append(np.log(x / x0) / np.log(k) if x * x0 > 0 else np.nan)
        print(f'{n:9s} ' + ' '.join(f'{v:+11.3f}' for v in row))
