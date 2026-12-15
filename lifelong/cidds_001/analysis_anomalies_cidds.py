"""(v) evidence for the anomaly list, CIDDS-001 daily study (adapted from ../temporal/src/analysis_anomalies.py).
Usage: python src/analysis_anomalies_cidds.py --res results/daily --out reports/daily [--H 8 --n 2000]
Writes <out>/sections/anomalies_data.md and tables/{l5_l6_breaches,insertion_bias,weekend_exceed,feasibility,skipped}.csv"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--H', type=float, default=8); ap.add_argument('--n', type=int, default=2000)
    a = ap.parse_args(); T = f'{a.out}/tables'; md = ['## (v-data) Evidence for the anomalies\n']
    H0, N0 = a.H, a.n
    rd = lambda p, H, n: pd.read_csv(f'{a.res}/main/{p}_H{H:g}_n{n}_c0_f0.5.csv')
    files = sorted(glob.glob(f'{a.res}/main/window_*_c0_f0.5.csv'))
    cfgs = sorted({(float(f.split('_H')[1].split('_')[0]), int(f.split('_n')[1].split('_')[0])) for f in files})
    wkend = lambda s: pd.to_datetime(s.str.split('_').str[1], format='%Y-%m-%dT%H').dt.dayofweek >= 5

    # A1. where L5/L6 breach (window, all H, n)
    rows = []
    for H, n in cfgs:
        d = rd('window', H, n).query("status == 'ok'")
        x = d[d.method.isin(['L5 CP-K', 'L6 CP-any']) & (d.exceed == 1)]
        for r in x.itertuples():
            rows.append(dict(H=H, n_new=n, alpha=r.alpha, method=r.method, seed=r.seed, epoch=r.epoch, day=r.day,
                             fpr=r.fpr, ratio=r.fpr / r.alpha, delta_i=r.delta_i))
    B = pd.DataFrame(rows); B.to_csv(f'{T}/l5_l6_breaches_window.csv', index=False)
    md.append('### A1. Every L5/L6 breach under the window protocol (all H, n_new): count by epoch\n')
    if len(B):
        s = B.groupby(['method', 'H', 'n_new', 'alpha', 'epoch', 'day']).agg(breaches=('seed', 'size'),
                                                                           max_ratio=('ratio', 'max')).reset_index()
        md.append(s.to_markdown(index=False, floatfmt='.3f') + '\n')
        md.append('By epoch over all cells:\n')
        md.append(B.groupby(['method', 'epoch', 'day']).size().rename('breaches').reset_index()
                  .to_markdown(index=False) + '\n')
        md.append(f'Largest single-epoch FPR/alpha among all L5/L6 breaches: {B.ratio.max():.3f} (median {B.ratio.median():.3f}).\n')
    else:
        md.append('No L5/L6 breach in any window cell.\n')

    # A2. insertion effect FPR(L6) - FPR(L7), window H0 vs random, n0
    rows = []
    for p, H in [('window', H0), ('random', 0)]:
        d = rd(p, H, N0).query("status == 'ok'")
        pv = d[d.method.isin(['L6 CP-any', 'L7 recal-any'])].pivot_table(index=['alpha', 'seed', 'epoch', 'day'],
                                                                          columns='method', values='fpr').reset_index()
        pv['diff'] = pv['L6 CP-any'] - pv['L7 recal-any']
        rows.append(pv.groupby(['alpha', 'epoch', 'day'])['diff'].mean().rename(p))
    I = pd.concat(rows, axis=1).reset_index(); I.to_csv(f'{T}/insertion_bias_n{N0}.csv', index=False)
    md.append(f'### A2. Insertion effect: mean FPR(L6) - FPR(L7) per epoch, n_new = {N0} (same CP-any schedule; only the '
              f'memory differs), window H = {H0:g} h vs random. Mean over epochs at alpha = 0.05: window '
              f'{I[I.alpha == 0.05].window.mean():.4f}, random {I[I.alpha == 0.05].random.mean():.4f}.\n')
    md.append(I[I.alpha == 0.05].to_markdown(index=False, floatfmt='.4f') + '\n')

    # A3. weekday vs weekend, and before vs after the week-2/week-3 capture break: per-epoch exceedance
    rows = []
    for H, n in cfgs:
        d = rd('window', H, n).query("status == 'ok' and alpha == 0.05")
        d = d.assign(weekend=wkend(d.day), after_break=d.day.str.split('_').str[1] >= '2017-04')
        for (m, we, ab), x in d[d.method.isin(['L0 frozen', 'L2 emp', 'L4 CP-const', 'L6 CP-any'])].groupby(
                ['method', 'weekend', 'after_break']):
            rows.append(dict(H=H, n_new=n, method=m, weekend=we, after_break=ab, epochs=x.epoch.nunique(),
                             exceed_epoch=x.exceed.mean(), fpr_mean=x.fpr.mean()))
    WE = pd.DataFrame(rows); WE.to_csv(f'{T}/weekend_exceed_a005.csv', index=False)
    md.append('### A3. Per-epoch exceedance and mean FPR at alpha = 0.05 by weekday/weekend and before/after the '
              f'capture break (03-29 .. 04-04), window H = {H0:g} h, n_new = {N0}\n')
    md.append(WE[(WE.H == H0) & (WE.n_new == N0)].to_markdown(index=False, floatfmt='.3f') + '\n')

    # A4. feasibility of CP thresholds (infeasible = +inf threshold, no alarms)
    d = rd('window', H0, N0).query("status == 'ok'")
    F = d[d.method.isin(['L5 CP-K', 'L6 CP-any', 'L7 recal-any'])].pivot_table(index=['alpha', 'epoch'], columns='method',
                                                                               values='feasible').reset_index()
    F.to_csv(f'{T}/feasibility_window_H{H0:g}_n{N0}.csv', index=False)
    first_inf = F[F['L6 CP-any'] < 1].groupby('alpha').epoch.min()
    md.append(f'### A4. Feasibility (fraction of seeds with a finite CP threshold), window H = {H0:g} h, n_new = {N0} '
              f'(m = {N0 // 2} CALIB units). First epoch where L6 is infeasible, per alpha: '
              f'{first_inf.to_dict() if len(first_inf) else "none"}.\n')
    md.append(F[F.alpha == 0.01].to_markdown(index=False, floatfmt='.2f') + '\n')
    allF = []
    for H, n in cfgs:
        x = rd('window', H, n).query("status == 'ok' and method == 'L6 CP-any'")
        allF.append(x.groupby('alpha').feasible.mean().rename(f'H{H:g}_n{n}'))
    md.append('L6 feasibility over all epochs and seeds, per window cell:\n')
    md.append(pd.concat(allF, axis=1).reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')

    # A5. epochs skipped because the window had fewer than n_new benign flows ('too_few_units')
    rows = []
    for f in sorted(glob.glob(f'{a.res}/*/*.csv')):
        if f.endswith('_hourly.csv'):
            continue
        d = pd.read_csv(f, usecols=lambda c: c in ('seed', 'epoch', 'day', 'status'))
        if 'status' not in d:
            continue
        sk = d[d.status != 'ok'][['epoch', 'day']].drop_duplicates()
        if len(sk):
            rows.append(dict(file=os.path.relpath(f, a.res), skipped_epochs=len(sk), days=', '.join(sk.day.str[4:14])))
    S = pd.DataFrame(rows); S.to_csv(f'{T}/skipped_epochs.csv', index=False)
    md.append("### A5. Epochs skipped ('too_few_units': fewer benign flows in the window than n_new, or, in the contam "
              'grid, fewer attack flows than the contamination count). A skipped epoch still consumes its index i in '
              'the delta_i schedule.\n')
    md.append(S.to_markdown(index=False) + '\n' if len(S) else 'none\n')
    open(f'{a.out}/sections/anomalies_data.md', 'w').write('\n'.join(md)); print('\n'.join(md)[:4000])


if __name__ == '__main__':
    main()
