"""esweep_an.py NAME [NAME..] : 30-day coupled runs from the same day-420 state. (1) emulated k=1 vs numerical (sw_base), 5-day means. (2) elasticities d ln X / d ln k
(x0.9 & x1.1 pair, 5-day mean ending day 30): numerical sweep (sw_*) vs rate-conditioned emulator (e_NAME_*)."""
import sys, os, numpy as np
R = 'repo/runs'; Q = ('aod550', 'arf_toa', 'reff_nm', 'meanDp_mass_nm', 'Nburden', 'Mburden', 'SO2burden', 'H2SO4burden')
def ts(tag):
    f = f'{R}/{tag}/coupled_timeseries_{tag}.npz'; return np.load(f) if os.path.exists(f) else None
num = {v: ts(f'sw_{v}') for v in ['base'] + [p + s for p in ('chem', 'nucl', 'coag', 'cond') for s in ('11', '09')]}
m = lambda z, q, day: float(z[q][day * 4 - 20:day * 4].mean())
print('quantities: ' + ' '.join(Q))
for n in sys.argv[1:]:
    b = ts(f'e_{n}_base')
    if b is None: print(n, 'base missing'); continue
    print(f'== {n}: emulated k=1 vs numerical, % (5-day means); entries {len(b["hours"])}')
    for day in (5, 10, 20, 30): print(f'  day {day:2d} ' + ' '.join(f'{100*(m(b, q, day)/m(num["base"], q, day)-1):+8.2f}' for q in Q))
    for p in ('chem', 'nucl', 'coag', 'cond'):
        for day in (10, 30):
            en = [np.log(m(num[p + '11'], q, day) / m(num[p + '09'], q, day)) / np.log(1.1 / 0.9) for q in Q]
            hi, lo = ts(f'e_{n}_{p}11'), ts(f'e_{n}_{p}09')
            print(f'  {p} d{day} numerical ' + ' '.join(f'{v:+8.3f}' for v in en))
            if hi is not None and lo is not None: print(f'  {p} d{day} emulator  ' + ' '.join(f'{np.log(m(hi, q, day) / m(lo, q, day)) / np.log(1.1 / 0.9):+8.3f}' for q in Q))
