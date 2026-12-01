"""boxw_an.py NAME : 5-day (or --6h) box at wide rates, emulator (r7a + rate-response net) vs numerical (phys5dw.npz), same cells. Per process and k:
response X(k)/X(1) numerical vs emulator for N<10, N10-50, N50 (>50 nm), reff, M>400 nm share, and the emulator's absolute error at that k."""
import sys, numpy as np
Pz = np.load('phys5dw.npz'); dp = Pz['dp_nm']; n = sys.argv[1]; H = '6h' if '--6h' in sys.argv else '5d'
def q(N, M):
    return np.array([N[:, dp < 10].sum(), N[:, (dp >= 10) & (dp < 50)].sum(), N[:, dp >= 50].sum(), 3 * (N * dp ** 3).sum() / (N * dp ** 2).sum() / 2, M[:, dp >= 400].sum() / M.sum(), M.sum()])
LAB = ['N<10', 'N10-50', 'N>50', 'reff', 'M>400 share', 'M total']
ph = lambda c, v: q(Pz[f'{c}_{v}_{H}_N'], Pz[f'{c}_{v}_{H}_M'])
def em(c, v): z = np.load(f'boxw/{n}_{v}.npz'); return q(z[f'{c}_{H}_N'], z[f'{c}_{H}_M'])
f = lambda r: ' '.join(f'{x:9.3g}' for x in r)
print(f'horizon {H}; ratio X(k)/X(1) for: ' + ', '.join(LAB))
for c in ('PLUME', 'BELT', 'RAND'):
    pb, eb = ph(c, 'base'), em(c, 'base'); print(f'== {c}   emulator k=1 error %: ' + ' '.join(f'{100*(e/p-1):+.1f}' for e, p in zip(eb, pb)))
    for p in ('chem', 'nucl', 'coag', 'cond'):
        for k in ('0.01', '0.1', '10', '100'):
            pr = ph(c, f'{p}_x{k}') / pb; er = em(c, f'{p}_x{k}') / eb
            print(f'  {p} x{k:<5} numerical {f(pr)} | emulator {f(er)} | emu/num at this k: ' + ' '.join(f'{100*(a/b-1):+7.1f}%' for a, b in zip(er * eb, pr * pb)))
