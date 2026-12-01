"""box_an.py NAME [NAME..] : 5-day box, emulator(s) vs numerical (phys5d.npz). (1) k=1 per-band error. (2) elasticity d ln X / d ln k from the x0.9 / x1.1 pair."""
import sys, numpy as np
Pz = np.load('phys5d.npz'); dp = Pz['dp_nm']; edges = [0, 10, 30, 50, 100, 200, 400, 800, 1e9]; BM = [(dp >= lo) & (dp < hi) for lo, hi in zip(edges[:-1], edges[1:])]
names = sys.argv[1:]; H = '5d' if '--6h' not in sys.argv else '6h'; names = [n for n in names if not n.startswith('--')]
def q(N, M, Hh):
    big = dp >= 50; reff = 3 * (N * dp ** 3).sum() / (N * dp ** 2).sum() / 2
    return np.array([N[:, m].sum() for m in BM] + [M[:, m].sum() for m in BM] + [N[:, big].sum(), reff, Hh.sum()])
LAB = ['N<10', 'N10-30', 'N30-50', 'N50-100', 'N100-200', 'N200-400', 'N400-800', 'N>800', 'M<10', 'M10-30', 'M30-50', 'M50-100', 'M100-200', 'M200-400', 'M400-800', 'M>800', 'N50', 'reff', 'H2SO4']
SH = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18]
ph = lambda c, v: q(*(Pz[f'{c}_{v}_{H}_{x}'] for x in 'NMH'))
def em(n, c, v): z = np.load(f'box/{n}_{v}.npz'); return q(*(z[f'{c}_{H}_{x}'] for x in 'NMH'))
print(f'horizon {H}; columns: ' + ' '.join(LAB[i] for i in SH))
for c in ('PLUME', 'BELT', 'RAND'):
    pb = ph(c, 'base'); print(f'== {c}: k=1 error % vs numerical')
    for n in names: print(f'  {n:10s} ' + ' '.join(f'{100*(em(n, c, "base")[i]/pb[i]-1):+7.2f}' for i in SH))
    print('   elasticity d ln X / d ln k (x0.9 & x1.1)')
    for p in ('chem', 'nucl', 'coag', 'cond'):
        e = np.log(ph(c, p + '11') / ph(c, p + '09')) / np.log(1.1 / 0.9); print(f'  {p} numerical ' + ' '.join(f'{e[i]:+7.3f}' for i in SH))
        for n in names:
            try: e = np.log(em(n, c, p + '11') / em(n, c, p + '09')) / np.log(1.1 / 0.9); print(f'  {p} {n:9s} ' + ' '.join(f'{e[i]:+7.3f}' for i in SH))
            except FileNotFoundError: pass
