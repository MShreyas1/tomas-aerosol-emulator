import numpy as np
R = 'repo/runs'; names = ['base', 'chem11', 'chem09', 'coag11', 'coag09']
Q = ('aod550', 'arf_toa', 'reff_nm', 'meanDp_mass_nm', 'Nburden', 'Mburden', 'SO2burden', 'H2SO4burden')
ts = {}
for n in names:
    a = np.load(f'{R}/sw_{n}/coupled_timeseries_sw_{n}.npz'); b = np.load(f'{R}/s6_{n}/coupled_timeseries_s6_{n}.npz')
    ts[n] = {q: np.concatenate([a[q], b[q]]) for q in Q + ('hours',)}
h = ts['base']['hours']; print('entries', {n: len(ts[n]['hours']) for n in names}, 'hours', h[0], h[119], h[120], h[-1], 'monotone', bool((np.diff(h) == 6).all()))
print('elasticity d ln X / d ln k, 5-day mean ending at the given day after perturbation onset')
print('day  proc    ' + ' '.join(f'{q[:11]:>11s}' for q in Q))
for day in (30, 60, 90, 120, 150, 180):
    sl = slice(day * 4 - 20, day * 4)
    print(f'{day:3d}  base    ' + ' '.join(f'{ts["base"][q][sl].mean():11.4g}' for q in Q))
    for n in names[1:]:
        k = 1.1 if n.endswith('11') else 0.9
        print(f'{day:3d}  {n:7s} ' + ' '.join(f'{np.log(ts[n][q][sl].mean() / ts["base"][q][sl].mean()) / np.log(k):+11.3f}' for q in Q))
