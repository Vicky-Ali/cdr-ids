"""(ii) paired tests, (iii) within-epoch drift, (iv) headline numbers with 95% Clopper-Pearson intervals.
Usage: python src/analysis_stats_cidds.py --res results/daily --out reports/daily --H 8 --n 2000 [--start-hour 8]
(CIDDS copy of ../temporal/src/analysis_stats.py: H, n_new are parameters; hourly adds clock-hour / weekday bands)
Writes <out>/sections/{tests,hourly,headline}.md and <out>/tables/{tests_mcnemar,tests_wilcoxon,hourly_l6,headline}.csv"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402

ALPHAS = (0.01, 0.05, 0.10)


def cfg(res, n, protocol='window', H=2):
    f = f'{res}/main/{protocol}_H{H:g}_n{n}_c0_f0.5.csv'
    d = pd.read_csv(f); return d[d.status == 'ok']


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def mcnemar_exact(x, y):
    b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
    p = 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, p


def wilcox(x, y):
    dif = np.asarray(x) - np.asarray(y)
    if np.allclose(dif, 0):
        return np.nan, 1.0
    r = stats.wilcoxon(x, y); return float(r.statistic), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--H', type=float, default=8); ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--start-hour', type=float, default=8)
    a = ap.parse_args(); H0, N0 = a.H, a.n; T, S = f'{a.out}/tables', f'{a.out}/sections'; os.makedirs(T, exist_ok=True); os.makedirs(S, exist_ok=True)

    # ---------------- (ii) paired tests
    d = cfg(a.res, N0, H=H0)
    fw = d.groupby(['alpha', 'method', 'seed']).exceed.max().unstack('seed')
    tpr = d.groupby(['alpha', 'method', 'seed']).tpr.mean().unstack('seed')
    M = []
    for al in ALPHAS:
        for A, B in [('L6 CP-any', 'L4 CP-const'), ('L6 CP-any', 'L2 emp'), ('L6 CP-any', 'L0 frozen'),
                     ('L5 CP-K', 'L4 CP-const')]:
            x, y = fw.loc[(al, A)].to_numpy(), fw.loc[(al, B)].to_numpy()
            b, c, p = mcnemar_exact(x, y)
            M.append(dict(alpha=al, A=A, B=B, seeds=len(x), fw_A=x.mean(), fw_B=y.mean(), A_only=b, B_only=c, p=p))
    M = pd.DataFrame(M); M['p_holm_all12'] = holm(M.p)
    M['p_holm_within_alpha'] = M.groupby('alpha').p.transform(lambda s: holm(s.to_numpy()))
    M.to_csv(f'{T}/tests_mcnemar.csv', index=False)
    W = []
    for al in ALPHAS:
        for A, B in [('L6 CP-any', 'L4 CP-const'), ('L6 CP-any', 'L7 recal-any')]:
            x, y = tpr.loc[(al, A)].to_numpy(), tpr.loc[(al, B)].to_numpy()
            st, p = wilcox(x, y)
            W.append(dict(alpha=al, n_new=N0, A=A, B=B, pairs=len(x), tpr_A=x.mean(), tpr_B=y.mean(),
                          median_diff=np.median(x - y), W=st, p=p, pairing='same sample (seed)'))
    rf = sorted(glob.glob(f'{a.res}/retrain/*.csv'))
    if rf:
        R = pd.concat([pd.read_csv(f) for f in rf]); R = R[R.status == 'ok']
        for n in sorted(R.n_new.unique()):
            if not os.path.exists(f'{a.res}/main/window_H{H0:g}_n{n}_c0_f0.5.csv'):
                continue
            dm = cfg(a.res, n, H=H0)
            for al in ALPHAS:
                r = R[(R.n_new == n) & (R.alpha == al) & (R.method == 'IF-retrain CP-any')].groupby('seed').tpr.mean()
                l6 = dm[(dm.alpha == al) & (dm.method == 'L6 CP-any')].groupby('seed').tpr.mean()
                s = r.index.intersection(l6.index)
                st, p = wilcox(l6.loc[s].to_numpy(), r.loc[s].to_numpy())
                W.append(dict(alpha=al, n_new=n, A='L6 CP-any', B='IF-retrain CP-any', pairs=len(s), tpr_A=l6.loc[s].mean(),
                              tpr_B=r.loc[s].mean(), median_diff=float(np.median(l6.loc[s] - r.loc[s])), W=st, p=p,
                              pairing='seed index only (different random samples)'))
    W = pd.DataFrame(W); W['p_holm'] = holm(W.p); W.to_csv(f'{T}/tests_wilcoxon.csv', index=False)
    md = [f'## (ii) Paired tests (window protocol, H = {H0:g} h)\n',
          'Exact McNemar test on the per-seed family-wise breach indicator (1 = some epoch had FPR > alpha). '
          f'n_new = {N0}. `A_only` = seeds where only A breached.'
          ' Holm correction over all 12 tests and, separately, within each alpha.\n',
          M.to_markdown(index=False, floatfmt='.4g') + '\n',
          'Paired Wilcoxon signed-rank test on per-seed mean TPR (mean over the epochs with attacks). Holm over all rows. '
          'L6 vs IF-retrain: the retrain grid draws its own random samples (rng [seed, n, 99]), so pairs share only '
          'the seed index and the day, not the sample.\n',
          W.to_markdown(index=False, floatfmt='.4g') + '\n']
    open(f'{S}/tests.md', 'w').write('\n'.join(md))

    # ---------------- (iii) within-epoch drift
    hf = f'{a.res}/main/window_H{H0:g}_n{N0}_c0_f0.5_hourly.csv'
    md = [f'## (iii) Within-epoch FPR over the daily cycle (window, H = {H0:g} h, n_new = {N0}; hours 0-{H0 - 1:g} since the first benign flow = collection window, not tested)\n']
    if os.path.exists(hf):
        Hd = pd.read_csv(hf)
        g = Hd.groupby(['alpha', 'method', 'epoch', 'day', 'hour']).agg(n=('n', 'mean'), fpr=('fpr', 'mean'),
                                                                         p_exceed=('fpr', lambda v: 0)).reset_index()
        # fraction of seeds with hourly FPR > alpha
        Hd['ex'] = (Hd.fpr > Hd.alpha).astype(int)
        g['p_exceed'] = Hd.groupby(['alpha', 'method', 'epoch', 'day', 'hour']).ex.mean().to_numpy()
        g['ratio'] = g.fpr / g.alpha
        summ = []
        for (al, meth), x in g.groupby(['alpha', 'method']):
            x = x[x.n >= 100]
            rhos = [stats.spearmanr(y.hour, y.fpr)[0] for _, y in x.groupby('day') if len(y) >= 4]
            top = x.sort_values('ratio', ascending=False).iloc[0]
            summ.append(dict(alpha=al, method=meth, day_hours=len(x), max_ratio=top.ratio, at=f'{top.day} h{int(top.hour)}',
                             frac_dayhours_mean_fpr_gt_alpha=(x.fpr > al).mean(),
                             frac_dayhours_ratio_gt_2=(x.ratio > 2).mean(),
                             median_spearman_hour_fpr=np.nanmedian(rhos) if rhos else np.nan,
                             days_rho_pos=int(np.sum(np.array(rhos) > 0)), days=len(rhos)))
        Sm = pd.DataFrame(summ); Sm.to_csv(f'{T}/hourly_summary.csv', index=False)
        md.append('Per (alpha, method): over (day, hour) cells with >= 100 test benign flows (kept sample), the maximum of '
                  'seed-mean hourly FPR / alpha and where it occurs, the fraction of day-hours whose mean FPR exceeds alpha, '
                  'and the median over days of the Spearman correlation between hour and FPR (positive = FPR rises later '
                  'in the day).\n')
        md.append(Sm.to_markdown(index=False, floatfmt='.3f') + '\n')
        l6 = g[(g.method == 'L6 CP-any') & (g.alpha == 0.05)].pivot_table(index='hour', columns='day', values='fpr')
        l6.to_csv(f'{T}/hourly_l6_a005.csv')
        g['clock'] = ((a.start_hour + g.hour) % 24).astype(int)
        g['weekend'] = pd.to_datetime(g.day.str.split('_').str[1], format='%Y-%m-%dT%H').dt.dayofweek >= 5
        g['band'] = np.where((g.clock >= 8) & (g.clock < 18), 'work 08-18', np.where(g.clock >= 18, 'evening 18-24', 'night 00-08'))
        g.to_csv(f'{T}/hourly_by_day.csv', index=False)
        bnd = g[(g.alpha == 0.05)].groupby(['method', 'weekend', 'band']).apply(
            lambda x: pd.Series(dict(day_hours=len(x), flows=x.n.sum(), fpr_weighted=np.average(x.fpr, weights=x.n),
                                     frac_dayhours_fpr_gt_alpha=(x.fpr > 0.05).mean(), max_ratio=x.ratio.max()))).reset_index()
        bnd.to_csv(f'{T}/hourly_bands_a005.csv', index=False)
        md.append('### FPR by clock band (alpha = 0.05; hour h since the first benign flow ~ clock (start + h) mod 24; '
                  'flow-weighted mean of the seed-mean hourly FPR), weekday vs weekend epochs\n')
        md.append(bnd.to_markdown(index=False, floatfmt='.3f') + '\n')
        cl = g[(g.method == 'L6 CP-any') & (g.alpha == 0.05)].groupby(['clock', 'weekend']).apply(
            lambda x: np.average(x.fpr, weights=x.n)).unstack('weekend').rename(columns={False: 'weekday', True: 'weekend'})
        cl.to_csv(f'{T}/hourly_l6_clock_a005.csv')
        md.append('### L6 CP-any, alpha = 0.05: flow-weighted mean FPR per clock hour, weekday vs weekend epochs\n')
        md.append(cl.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')
        md.append('### L6 CP-any, alpha = 0.05: seed-mean FPR by hour since the first benign flow (rows) and day (columns)\n')
        md.append(l6.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')
    open(f'{S}/hourly.md', 'w').write('\n'.join(md))

    # ---------------- (iv) headline table with CP intervals
    rows = []
    for prot, H in [('window', H0), ('random', 0)]:
        f = f'{a.res}/main/{prot}_H{H:g}_n{N0}_c0_f0.5.csv'
        if not os.path.exists(f):
            continue
        x = cfg(a.res, N0, prot, H)
        for al in ALPHAS:
            for meth in L.METHODS:
                y = x[(x.alpha == al) & (x.method == meth)]
                f_ = y.groupby('seed').exceed.max(); k, n = int(f_.sum()), len(f_)
                ke, ne = int(y.exceed.sum()), len(y)
                lo, hi = L.binom_ci(k, n); elo, ehi = L.binom_ci(ke, ne)
                rows.append(dict(protocol=prot, H=H, n_new=N0, epochs=int(y.epoch.nunique()), alpha=al, method=meth, fw_breach=f'{k}/{n}', exceed_fw=k / n,
                                 fw_lo=lo, fw_hi=hi, epoch_breach=f'{ke}/{ne}', exceed_epoch=ke / ne, ep_lo=elo, ep_hi=ehi,
                                 feasible=y.feasible.mean(), fpr_mean=y.fpr.mean(), fpr_max=y.fpr.max(),
                                 tpr_mean=y.tpr.mean()))
    Hd = pd.DataFrame(rows); Hd.to_csv(f'{T}/headline.csv', index=False)
    md = [f'## (iv) Headline numbers with exact 95% Clopper-Pearson intervals (window H = {H0:g} h and random; n_new = {N0})\n',
          'fw = family-wise breach (some epoch of the seed has FPR > alpha); the lifelong target is fw <= delta = 0.10 '
          '(claimed by L5, L6 only). epoch = per-epoch breach over all (seed, epoch) pairs. Probability is over the '
          "operator's random subsample/split, given the recorded traffic (see CSE DECISIONS D3).\n",
          Hd.to_markdown(index=False, floatfmt='.3f') + '\n']
    open(f'{S}/headline.md', 'w').write('\n'.join(md)); print('stats sections written')


if __name__ == '__main__':
    main()
