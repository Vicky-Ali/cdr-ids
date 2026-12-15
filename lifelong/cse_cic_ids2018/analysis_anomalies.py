"""(v) evidence for the anomaly list. Usage: python src/analysis_anomalies.py --res results/temporal --data data/cse_temporal --out reports
Writes <out>/sections/anomalies_data.md and tables/{l6_breaches,insertion_bias,tail_share}.csv"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_temporal as RT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); T = f'{a.out}/tables'; md = ['## (v) Evidence for the anomalies\n']
    main_cfg = lambda p, H, n: pd.read_csv(f'{a.res}/main/{p}_H{H:g}_n{n}_c0_f0.5.csv').query("status == 'ok'")

    # 1. where L5/L6 breach (window H2, all n)
    rows = []
    for n in (200, 500, 1000, 2000):
        d = main_cfg('window', 2, n)
        x = d[d.method.isin(['L5 CP-K', 'L6 CP-any']) & (d.exceed == 1)]
        for r in x.itertuples():
            rows.append(dict(n_new=n, alpha=r.alpha, method=r.method, seed=r.seed, epoch=r.epoch, day=r.day,
                             fpr=r.fpr, ratio=r.fpr / r.alpha, delta_i=r.delta_i))
    B = pd.DataFrame(rows); B.to_csv(f'{T}/l5_l6_breaches_window_H2.csv', index=False)
    md.append('### A1. Every L5/L6 breach under the window protocol (H = 2 h): count by day, and the largest FPR/alpha\n')
    if len(B):
        s = B.groupby(['method', 'n_new', 'alpha', 'day']).agg(breaches=('seed', 'size'), max_ratio=('ratio', 'max')).reset_index()
        md.append(s.to_markdown(index=False, floatfmt='.3f') + '\n')
        md.append(f'Largest single-epoch FPR/alpha among all L5/L6 breaches: {B.ratio.max():.3f} '
                  f'(median {B.ratio.median():.3f}).\n')

    # 2. insertion bias: FPR(L6) - FPR(L7) per epoch, window vs random (same schedule, only memory differs)
    rows = []
    for p, H in [('window', 2), ('random', 0)]:
        d = main_cfg(p, H, 1000)
        pv = d[d.method.isin(['L6 CP-any', 'L7 recal-any'])].pivot_table(index=['alpha', 'seed', 'epoch', 'day'],
                                                                          columns='method', values='fpr').reset_index()
        pv['diff'] = pv['L6 CP-any'] - pv['L7 recal-any']
        g = pv.groupby(['alpha', 'epoch', 'day'])['diff'].mean().rename(p); rows.append(g)
    I = pd.concat(rows, axis=1).reset_index(); I.to_csv(f'{T}/insertion_bias_n1000.csv', index=False)
    md.append('### A2. Insertion effect on the FPR: mean FPR(L6) - FPR(L7) per epoch, n_new = 1000 (same CP-any '
              'schedule; only the memory differs). Positive = inserting the new sample raises the test FPR relative to '
              'calibration. Window vs random protocol.\n')
    md.append(I[I.alpha == 0.05].to_markdown(index=False, floatfmt='.4f') + '\n')
    md.append('Mean over epochs (alpha = 0.05): window {:.4f}, random {:.4f}.\n'.format(
        I[I.alpha == 0.05].window.mean(), I[I.alpha == 0.05].random.mean()))

    # 3. share of each day's test traffic in the sparse tail (hours >= 9 after the first benign flow)
    rows = []
    for f in sorted(os.listdir(a.data)):
        if not f.endswith('.npz') or f.startswith('Wednesday-14'):
            continue
        tb = np.load(f'{a.data}/{f}')['tb']; lo, hi = RT.main_block_range(tb); tb = tb[(tb >= lo) & (tb <= hi)]
        h = (tb - tb.min()) / 3600; test = h >= 2
        rows.append(dict(day=f[:-4], test_benign=int(test.sum()), share_hours_ge9=float((h[test] >= 9).mean()),
                         share_hours_ge10=float((h[test] >= 10).mean())))
    S = pd.DataFrame(rows); S.to_csv(f'{T}/tail_share.csv', index=False)
    md.append('### A3. Share of each day\'s test benign flows (after the 2-h window) that fall in the late tail\n')
    md.append(S.to_markdown(index=False, floatfmt='.4f') + '\n')

    # 4. L6 feasibility (infeasible = no alarm at all, TPR 0) per alpha / n / epoch
    d = main_cfg('window', 2, 1000)
    F = d[d.method.isin(['L5 CP-K', 'L6 CP-any', 'L7 recal-any'])].pivot_table(index=['alpha', 'epoch'], columns='method',
                                                                               values='feasible').reset_index()
    md.append('### A4. Feasibility (fraction of seeds with a finite CP threshold), window H = 2 h, n_new = 1000 '
              '(m = 500 CALIB units; infeasible = threshold +inf, no alarms, TPR 0)\n')
    md.append(F.to_markdown(index=False, floatfmt='.2f') + '\n')

    # 5. the worst day for the window protocol: per-epoch exceedance on Wednesday-28-02-2018 vs H and n (alpha 0.05)
    out = []
    for H in (1, 2, 4):
        for n in (500, 1000, 2000):
            d = main_cfg('window', H, n).query("alpha == 0.05 and day == 'Wednesday-28-02-2018'")
            out.append(d.groupby('method').exceed.mean().rename(f'H{H}_n{n}'))
    W = pd.concat(out, axis=1); W.to_csv(f'{T}/wed28_exceed_a005.csv')
    md.append('### A5. Per-epoch exceedance on Wednesday-28-02-2018 (epoch 7; delta_7: L4 0.1, L5 0.0111, L6/L7 0.0012), '
              'alpha = 0.05, by window length H and n_new\n')
    md.append(W.reset_index().to_markdown(index=False, floatfmt='.2f') + '\n')
    open(f'{a.out}/sections/anomalies_data.md', 'w').write('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
