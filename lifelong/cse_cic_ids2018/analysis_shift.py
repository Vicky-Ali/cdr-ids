"""(i) Shift per epoch under the FROZEN source memory: KS and AUROC between source-calibration scores and each epoch's
benign scores; plus the within-day contrast (first H hours vs the rest of the day), which is what the window protocol
relies on. Usage: python src/analysis_shift.py --data data/cse_temporal --out reports
Writes <out>/tables/shift_per_epoch.csv and <out>/sections/shift.md"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402
import run_temporal as RT  # noqa: E402


def auroc(neg, pos):
    """P(pos > neg) + 0.5 P(tie); pos = epoch scores, neg = reference scores."""
    r = stats.rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(f'{a.out}/tables', exist_ok=True); os.makedirs(f'{a.out}/sections', exist_ok=True)
    days, X_mem, X_cal, info = RT.load(a.data)
    s_src = L.topk_dist(X_cal, X_mem, bs=1024)[:, L.K_NN - 1].astype(np.float64)
    rows = []
    for i, d in enumerate(days, start=1):
        s = L.topk_dist(d.Xb, X_mem, bs=1024)[:, L.K_NN - 1].astype(np.float64)
        t0 = d.tb.min(); row = dict(epoch=i, day=d.name, n=len(s),
                                    ks_vs_source=stats.ks_2samp(s_src, s).statistic, auroc_vs_source=auroc(s_src, s))
        for a_ in (0.01, 0.05, 0.10):
            row[f'frozenFPR_a{a_:g}'] = float((s > L.empirical_threshold(s_src, a_)).mean())
        for H in (1, 2, 4):
            w, r = s[d.tb < t0 + H * 3600], s[d.tb >= t0 + H * 3600]
            if len(w) > 10 and len(r) > 10:
                row[f'ks_win{H}h_vs_rest'] = stats.ks_2samp(w, r).statistic
                row[f'auroc_win{H}h_vs_rest'] = auroc(w, r)
                # how far the window's 95% quantile is from the rest's: FPR of rest at the window's 0.95 quantile
                row[f'restFPR_at_win{H}h_q95'] = float((r > np.quantile(w, 0.95, method='higher')).mean())
        rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f'{a.out}/tables/shift_per_epoch.csv', index=False)
    rho, p = stats.spearmanr(T.epoch, T.ks_vs_source)
    md = ['## (i) Shift per epoch under the frozen source memory\n',
          'Score = 10-NN distance to the source memory (40 000 benign flows of Wednesday-14-02). '
          '`ks_vs_source`/`auroc_vs_source`: epoch benign scores vs the 10 000 source-calibration scores '
          '(AUROC > 0.5 = epoch traffic looks more anomalous than source traffic). `frozenFPR_a*`: FPR of the frozen '
          'source threshold on all benign flows of the epoch. `*_win{H}h_vs_rest`: first H hours of the day vs the rest '
          '(within-day exchangeability, which the window protocol needs); `restFPR_at_win{H}h_q95`: FPR on the rest of '
          'the day of the empirical 95% quantile of the first-H-hours scores (0.05 if the window represents the rest).\n',
          T.to_markdown(index=False, floatfmt='.3f') + '\n',
          f'Accumulation check: Spearman rho(epoch index, KS vs source) = {rho:.3f} (p = {p:.3f}, 9 epochs).\n']
    open(f'{a.out}/sections/shift.md', 'w').write('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
