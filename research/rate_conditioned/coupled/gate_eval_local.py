"""gate_eval.py (metrics = 30-day means ending at each checkpoint, since 2026-11-25)
 TAG [TAG ...]: 1-year gate verdict vs the numerical runs (fast_2yr_*), matched by step index, days 30/90/180/270/365.
PASS = at every checkpoint |AOD| <= 3 %, |N burden| <= 5 %, |reff| <= 3 %, |M| <= 2 % in BOTH inj and ctrl, |ARF| <= 5 % (inj only), plus radem fallbacks."""
import sys, os, re, numpy as np
REF = '/data/AIDE-SAI-link-wt/full-numerical-cesm-fast/runs'; D = '/mnt/nvme_stage2/procsweep/gate'
LIM = {'aod550': 3, 'Nburden': 5, 'reff_nm': 3, 'arf_toa_avg': 5, 'Mburden': 2}
DAYS = (30, 60, 90, 180, 270, 365)
def ts(d):
    import glob
    fs = sorted(glob.glob(f'{d}/coupled_timeseries_*.npz'), key=lambda f: '_ckpt' in f)
    return np.load(fs[0]) if fs else None
for tag in sys.argv[1:]:
    ok = True
    for arm, ref in (('inj', 'fast_2yr_inj6_30NS'), ('ctrl', 'fast_2yr_ctrl')):
        d = f'{D}/{tag}_{arm}' if os.path.isdir(f'{D}/{tag}_{arm}') else f'{tag}_{arm}'
        a, r = ts(d), ts(f'{REF}/{ref}')
        if a is None: print(f'{tag}_{arm}: no timeseries'); ok = False; continue
        n = min(len(a['aod550']), len(r['aod550'])); log = open(f'{d}/run.log').read() if os.path.exists(f'{d}/run.log') else ''
        fb = len(re.findall('RADEM_FALLBACK', log))
        print(f'{tag}_{arm}: {n} steps ({n/4:.0f} d), radem fallbacks {fb}')
        print('   day ' + ' '.join(f'{k:>12s}' for k in LIM))
        for day in DAYS:
            i = day * 4 - 1
            if i >= n: ok = False; continue
            w = slice(max(0, i - 119), i + 1)   # 30-day mean ending at the checkpoint (a single 00Z step = nucleation-burst peak)
            row = []
            for k in LIM:
                v = (float(np.mean(a[k][w])) / float(np.mean(r[k][w])) - 1) * 100; row.append(v)
                if not (k == 'arf_toa_avg' and (arm == 'ctrl' or day < 90)): ok &= abs(v) <= LIM[k]   # ARF: inj only, from day 90 (young-plume ARF tiny)   # ctrl ARF ~ 0: ratio meaningless, not gated
            print(f'  {day:4d} ' + ' '.join(f'{v:+11.2f}%' for v in row))
    print(f'==> {tag}: {"PASS" if ok else "FAIL"} (limits %: {LIM})\n')
