"""WEEKLY study (H = 24 h = one full daily cycle of collection) vs DAILY study (H = 8 h).
Usage: python src/analysis_weekly_cidds.py --weekly results/weekly --weekly-kp results/weekly_kp --daily results/daily \
         --out reports/weekly --daily-out reports/daily
Writes <out>/tables/weekly_{fw,per_epoch,hourly_dow}.csv, <out>/tables/daily_vs_weekly.csv, <out>/sections/weekly.md
(also copied to <daily-out>/sections/weekly.md) and appends it to <out>/REPORT_TEMPORAL.md (idempotent marker)."""
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402

MARK = '<!-- ===== ADDED ANALYSES (analysis_weekly_cidds.py) ===== -->'
METH = ['L0 frozen', 'L1 once-CP', 'L2 emp', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'L7 recal-any', 'REF oracle']


def fw_rows(res, label):
    rows = []
    for f in sorted(glob.glob(f'{res}/main/*_c0_f0.5.csv')):
        d = pd.read_csv(f).query("status == 'ok'")
        for (al, m), x in d.groupby(['alpha', 'method']):
            fw = x.groupby('seed').exceed.max(); k, n = int(fw.sum()), len(fw); lo, hi = L.binom_ci(k, n)
            ke, ne = int(x.exceed.sum()), len(x); elo, ehi = L.binom_ci(ke, ne)
            rows.append(dict(study=label, protocol=x.protocol.iloc[0], H=x.H_hours.iloc[0], n_new=int(x.n_new.iloc[0]),
                             epochs=int(x.epoch.nunique()), alpha=al, method=m, k=k, seeds=n, exceed_fw=k / n,
                             fw_lo=lo, fw_hi=hi, exceed_epoch=ke / ne, ep_lo=elo, ep_hi=ehi, fpr_mean=x.fpr.mean(),
                             fpr_max=x.fpr.max(), tpr_mean=x.tpr.mean(), feasible=x.feasible.mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    for k in ('--weekly', '--weekly-kp', '--daily', '--out', '--daily-out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); T, S = f'{a.out}/tables', f'{a.out}/sections'
    os.makedirs(T, exist_ok=True); os.makedirs(S, exist_ok=True)
    from scipy import stats
    from analysis_stats_cidds import holm
    W = pd.concat([fw_rows(a.weekly, 'weekly'), fw_rows(a.weekly_kp, 'weekly_kp')])
    W['p_one_sided'] = [float(stats.binom.sf(k - 1, n, 0.10)) if k > 0 else 1.0 for k, n in zip(W.k, W.seeds)]
    W['p_holm_per_method'] = W.groupby(['study', 'method']).p_one_sided.transform(lambda v: holm(v.to_numpy()))
    W.to_csv(f'{T}/weekly_fw.csv', index=False)
    D = fw_rows(a.daily, 'daily')
    fmt = lambda r: f'{r.k}/{r.seeds} = {r.exceed_fw:.2f} [{r.fw_lo:.2f}, {r.fw_hi:.2f}]'
    md = ['## Weekly epochs: does collecting over a full 24-h cycle fix what the 8-h daily window cannot?\n',
          'Weekly study: source = week 1 (2017-03-15 08:00 + 7 d); epochs = the following capture weeks; the new sample '
          'is drawn from the first 24 h of each week (window H = 24 h), tested on the remaining 6 days. `weekly` = the '
          'pre-specified run (K = 2: weeks starting 03-22 and 04-05); `weekly_kp` = pre-registered variant with '
          '--keep-partial (K = 3: + the last week, which lacks its final 8 night hours) (DECISIONS C3). 50 seeds.\n']
    for lab in ('weekly', 'weekly_kp'):
        x = W[(W.study == lab) & (W.protocol == 'window')]
        if not len(x):
            continue
        for n in sorted(x.n_new.unique()):
            y = x[x.n_new == n]
            tab = pd.DataFrame([{**{'method': m}, **{f'fw a={al:g}': fmt(y[(y.method == m) & (y.alpha == al)].iloc[0])
                                                     for al in (0.01, 0.05, 0.10)},
                                 **{f'ep a={al:g}': f"{y[(y.method == m) & (y.alpha == al)].exceed_epoch.iloc[0]:.3f}"
                                    for al in (0.01, 0.05, 0.10)},
                                 **{f'TPR a={al:g}': f"{y[(y.method == m) & (y.alpha == al)].tpr_mean.iloc[0]:.3f}"
                                    for al in (0.01, 0.05, 0.10)}} for m in METH if m in set(y.method)])
            md += [f'### {lab}: family-wise breach (k/50, 95% CP CI), per-epoch breach rate, mean TPR; window H = 24 h, '
                   f'n_new = {n}, K = {y.epochs.iloc[0]}\n', tab.to_markdown(index=False) + '\n']
        r = W[(W.study == lab) & (W.protocol == 'random')]
        if len(r):
            md += [f'### {lab}: random protocol, alpha = 0.05\n',
                   r[r.alpha == 0.05][['n_new', 'method', 'k', 'seeds', 'exceed_fw', 'exceed_epoch', 'fpr_mean', 'tpr_mean']]
                   .to_markdown(index=False, floatfmt='.3f') + '\n']
    gc = W[W.method.isin(['L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'L7 recal-any'])].groupby(['study', 'method', 'protocol']).agg(
        cells=('k', 'size'), cells_point_gt_delta=('exceed_fw', lambda v: int((v > 0.1).sum())),
        cells_p_lt_005=('p_one_sided', lambda v: int((v < 0.05).sum())),
        cells_holm_lt_005=('p_holm_per_method', lambda v: int((v < 0.05).sum())), max_fw=('exceed_fw', 'max'),
        pooled_k=('k', 'sum'), pooled_n=('seeds', 'sum')).reset_index()
    gc['pooled_fw'] = gc.pooled_k / gc.pooled_n; gc.to_csv(f'{T}/weekly_guarantee_check.csv', index=False)
    md += ['### Weekly guarantee check (one-sided binomial H0: fw <= 0.10 per cell; Holm over the cells of each method '
           'and study: 3 n_new x 3 alpha x {window, random} = 18 cells)\n', gc.to_markdown(index=False, floatfmt='.3f') + '\n']
    # per-epoch FPR
    rows = []
    for lab, res in (('weekly', a.weekly), ('weekly_kp', a.weekly_kp)):
        for f in sorted(glob.glob(f'{res}/main/window_*_c0_f0.5.csv')):
            d = pd.read_csv(f).query("status == 'ok'")
            g = d.groupby(['n_new', 'alpha', 'epoch', 'day', 'method']).agg(fpr=('fpr', 'mean'), fpr_max=('fpr', 'max'),
                                                                            exceed=('exceed', 'mean'), tpr=('tpr', 'mean'),
                                                                            feasible=('feasible', 'mean')).reset_index()
            rows.append(g.assign(study=lab))
    PE = pd.concat(rows); PE.to_csv(f'{T}/weekly_per_epoch.csv', index=False)
    x = PE[(PE.alpha == 0.05) & (PE.n_new == 2000)]
    md += ['### Per-epoch mean FPR (and per-epoch exceedance) at alpha = 0.05, n_new = 2000, window H = 24 h\n',
           x.pivot_table(index=['study', 'epoch', 'day'], columns='method', values='fpr').reset_index()
           .to_markdown(index=False, floatfmt='.4f') + '\n',
           x.pivot_table(index=['study', 'epoch', 'day'], columns='method', values='exceed').reset_index()
           .to_markdown(index=False, floatfmt='.2f') + '\n']
    # hourly FPR over the week (hours since the first flow of the week -> day of week)
    hf = sorted(glob.glob(f'{a.weekly_kp}/main/window_H24_n2000_c0_f0.5_hourly.csv'))
    if hf:
        Hd = pd.read_csv(hf[0]); Hd = Hd[Hd.alpha == 0.05]
        Hd['day_of_epoch'] = Hd.hour // 24
        g = Hd.groupby(['method', 'epoch', 'day', 'day_of_epoch']).apply(
            lambda v: pd.Series(dict(flows=v.n.sum() / v.seed.nunique(), fpr=np.average(v.fpr, weights=v.n)))).reset_index()
        g.to_csv(f'{T}/weekly_hourly_by_dayofepoch_a005.csv', index=False)
        md += ['### FPR by day within the weekly epoch (weekly_kp, n_new = 2000, alpha = 0.05; day 0 = the 24-h collection '
               'day from 08:00, so days 1..6 are tested; flow-weighted)\n',
               g.pivot_table(index=['epoch', 'day', 'day_of_epoch'], columns='method', values='fpr').reset_index()
               .to_markdown(index=False, floatfmt='.4f') + '\n']
    # daily vs weekly comparison (n_new = 2000, window)
    cmp_ = []
    for lab, X, H in (('daily H=8', D, 8.0), ('weekly H=24', W[W.study == 'weekly'], 24.0),
                      ('weekly_kp H=24', W[W.study == 'weekly_kp'], 24.0)):
        y = X[(X.protocol == 'window') & (X.H == H) & (X.n_new == 2000)]
        for r in y[y.method.isin(['L2 emp', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'REF oracle'])].itertuples():
            cmp_.append(dict(study=lab, K=r.epochs, alpha=r.alpha, method=r.method, fw=fmt(r), exceed_epoch=r.exceed_epoch,
                             ep_ci=f'[{r.ep_lo:.3f}, {r.ep_hi:.3f}]', fpr_mean=r.fpr_mean, tpr_mean=r.tpr_mean))
    C = pd.DataFrame(cmp_); C.to_csv(f'{T}/daily_vs_weekly.csv', index=False)
    md += ['### Daily (H = 8 h) vs weekly (H = 24 h), window protocol, n_new = 2000\n',
           'Family-wise rates are not comparable across studies (K = 26 vs 2-3 epochs). The per-epoch breach rate of the '
           'per-epoch methods is the like-for-like check of exchangeability between the collection window and the '
           'test period: for L4 (delta_i = 0.10 every epoch) it should be <= 0.10 if the window is representative, and '
           'for L2 (empirical quantile, no confidence) about 0.5.\n',
           C.to_markdown(index=False, floatfmt='.3f') + '\n']
    txt = '\n'.join(md)
    open(f'{S}/weekly.md', 'w').write(txt)
    os.makedirs(f'{a.daily_out}/sections', exist_ok=True); shutil.copy(f'{S}/weekly.md', f'{a.daily_out}/sections/weekly.md')
    rp = f'{a.out}/REPORT_TEMPORAL.md'
    if os.path.exists(rp):
        base = open(rp).read().split(MARK)[0].rstrip() + '\n\n'
        open(rp, 'w').write(base + MARK + '\n' + txt)
    print(txt[:5000])


if __name__ == '__main__':
    main()
