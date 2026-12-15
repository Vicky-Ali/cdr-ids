"""Guarantee check over the whole main grid + assembly of reports/REPORT_TEMPORAL.md additions.
Run AFTER make_report.py, analysis_shift.py, analysis_stats.py, analysis_anomalies.py:
  python src/analysis_final_cidds.py --res results/daily --out reports/daily (CIDDS copy of ../temporal/src/analysis_final.py)
Writes tables/guarantee_check.csv, sections/guarantee.md, and appends sections/*.md to REPORT_TEMPORAL.md
(idempotent: everything after the marker line is replaced)."""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402
from analysis_stats_cidds import holm  # noqa: E402

MARK = '<!-- ===== ADDED ANALYSES (analysis_*.py) ===== -->'
DELTA = 0.10


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); T, S = f'{a.out}/tables', f'{a.out}/sections'
    import glob
    rows = []
    for f in sorted(glob.glob(f'{a.res}/main/*_c0_f0.5.csv')):
        d = pd.read_csv(f).query("status == 'ok'")
        for (al, m), x in d[d.method.isin(['L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'L7 recal-any'])].groupby(['alpha', 'method']):
            fw = x.groupby('seed').exceed.max(); k, n = int(fw.sum()), len(fw); lo, hi = L.binom_ci(k, n)
            rows.append(dict(protocol=x.protocol.iloc[0], H=x.H_hours.iloc[0], n_new=int(x.n_new.iloc[0]), alpha=al,
                             method=m, k=k, seeds=n, exceed_fw=k / n, lo=lo, hi=hi,
                             p_one_sided=float(stats.binom.sf(k - 1, n, DELTA)) if k > 0 else 1.0))
    G = pd.DataFrame(rows)
    G['p_holm_per_method'] = G.groupby('method').p_one_sided.transform(lambda s: holm(s.to_numpy()))
    G.to_csv(f'{T}/guarantee_check.csv', index=False)
    summ = G.groupby(['method', 'protocol']).agg(cells=('k', 'size'), pooled_k=('k', 'sum'), pooled_n=('seeds', 'sum'),
                                                  cells_point_gt_delta=('exceed_fw', lambda v: int((v > DELTA).sum())),
                                                  cells_lo_gt_delta=('lo', lambda v: int((v > DELTA).sum())),
                                                  cells_p_lt_005=('p_one_sided', lambda v: int((v < 0.05).sum())),
                                                  cells_holm_lt_005=('p_holm_per_method', lambda v: int((v < 0.05).sum())),
                                                  max_exceed_fw=('exceed_fw', 'max')).reset_index()
    summ['pooled_exceed_fw'] = summ.pooled_k / summ.pooled_n
    md = ['## (vi) Does the family-wise guarantee hold across the whole main grid?\n',
          f'Per cell (protocol x H x n_new x alpha, 50 seeds): one-sided exact binomial test of H0: P(fw breach) <= delta = {DELTA} '
          '(p = P(X >= k | seeds, 0.1)); Holm over the cells of each method (all cells of the main grid, window and random '
          'protocol together, as for CSE). Only L5 and L6 claim this guarantee; L4 and L7 are shown for contrast (L7 uses the same CP-any '
          'schedule as L6). Note: pooling cells is descriptive only (the cells share days and are not independent).\n',
          summ.to_markdown(index=False, floatfmt='.3f') + '\n',
          '### Cells where L5 or L6 has a point estimate above delta\n',
          G[G.method.isin(['L5 CP-K', 'L6 CP-any']) & (G.exceed_fw > DELTA)].sort_values(['method', 'p_one_sided'])
          .to_markdown(index=False, floatfmt='.3f') + '\n']
    open(f'{S}/guarantee.md', 'w').write('\n'.join(md)); print('\n'.join(md))

    # assemble report
    rp = f'{a.out}/REPORT_TEMPORAL.md'; base = open(rp).read().split(MARK)[0].rstrip() + '\n\n'
    parts = [MARK, '# Added analyses\n',
             'Probability statements are over the operator\'s random subsample and CALIB/INSERT split given the '
             'recorded traffic (50 seeds; retrain 20), not over independent replications of the traffic (CSE DECISIONS D3). '
             'Data checks: reports/DATA_CHECK.md. Decisions: DECISIONS_CIDDS.md.\n']
    for s in ('shift', 'headline', 'guarantee', 'tests', 'hourly', 'weekly', 'anomalies', 'anomalies_data'):
        f = f'{S}/{s}.md'
        if os.path.exists(f):
            parts.append(open(f).read())
    open(rp, 'w').write(base + '\n'.join(parts)); print('report assembled:', rp)


if __name__ == '__main__':
    main()
