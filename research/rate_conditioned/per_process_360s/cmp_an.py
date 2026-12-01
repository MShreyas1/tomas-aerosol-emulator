import numpy as np
dp = np.load('sizedist_5d.npz')['dp_nm']; edges = [0, 10, 30, 50, 100, 200, 400, 800, 1e9]
TF = ('csb', 'g2b', 'g2e', 'r6b', 'r7a'); tf = {s: np.load(f'tf_{s}.npz') for s in TF}
lab = np.load('/mnt/nvme_stage2/aide_sai_micro_ft/labs/cme_inj_d690/cap_c0003.npz')
for h, f in (('6h', 'sizedist_6h.npz'), ('5d', 'sizedist_5d.npz')):
    R = np.load(f)
    for c, n in (('PLUME', 4000), ('BELT', 10000), ('RAND', 10000)):
        if h == '6h':
            Nc = lab[f'{c}__idx'].shape[0]; sl = np.sort(np.random.RandomState(2).choice(Nc, min(Nc, n), replace=False))
            print(f'  sanity {c}: my 360-s loop vs stored physics label at 6 h, N sum {R[f"{c}_phys_N"].sum()/lab[f"{c}__Nk2"][sl].sum()-1:+.2e}  M sum {R[f"{c}_phys_M"].sum()/lab[f"{c}__Mk2"][sl].sum()-1:+.2e}')
        print(f'== {h} {c}: emulated/physics - 1 (%) per dry-diameter band')
        for q in ('N', 'M'):
            ref = R[f'{c}_phys_{q}']; tot = ref.sum()
            cols = {'proc both': R[f'{c}_both_{q}'], 'proc coag': R[f'{c}_coag_emu_{q}'], 'proc cond': R[f'{c}_cond_emu_{q}']}
            cols.update({f'tf {s}': tf[s][f'{c}_{h}_{q}'] for s in TF}); cols['no change'] = R[f'{c}_init_{q}']
            print(f' {q} band(nm)  ' + ' '.join(f'{k:>10s}' for k in cols) + '  phys share')
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (dp >= lo) & (dp < hi); r = ref[:, m].sum()
                print(f'   {lo:4.0f}-{min(hi,9999):4.0f} ' + ' '.join(f'{100*(x[:, m].sum()/r-1):+9.1f}%' for x in cols.values()) + f'  {100*r/tot:8.3f}%')
            print(f'   total     ' + ' '.join(f'{100*(x.sum()/tot-1):+9.1f}%' for x in cols.values()))
            if q == 'M':
                s = []
                for k, x in cols.items():
                    w = ref / ref.sum(1, keepdims=True); ok = (ref > 0) & (x > 0)
                    e = np.sqrt(np.sum(np.where(ok, w * np.log(np.where(ok, x, 1) / np.where(ok, ref, 1)) ** 2, 0), 1)); s.append(f'{k} {np.median(e):.3f}/{np.percentile(e,95):.2f}')
                print('   per-cell mass-weighted rms ln(emu/phys), median/p95: ' + ' | '.join(s))
        big = dp >= 50; v = lambda N: 3 * (N * dp ** 3).sum() / (N * dp ** 2).sum() / 2
        print('   N50 err: ' + ' '.join(f'{k} {100*(x[:, big].sum()/R[f"{c}_phys_N"][:, big].sum()-1):+.2f}%' for k, x in {**{"proc both": R[f"{c}_both_N"]}, **{f"tf {s}": tf[s][f"{c}_{h}_N"] for s in TF}}.items()))
        print('   reff err (class aggregate): ' + ' '.join(f'{k} {100*(v(x)/v(R[f"{c}_phys_N"])-1):+.2f}%' for k, x in {**{"proc both": R[f"{c}_both_N"]}, **{f"tf {s}": tf[s][f"{c}_{h}_N"] for s in TF}}.items()))
