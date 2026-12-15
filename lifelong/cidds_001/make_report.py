"""Tables + figures for the temporal study. Usage: python make_report.py --res results/temporal --out reports/temporal
Writes <out>/REPORT_TEMPORAL.md, <out>/tables/*.csv and <out>/figures/*.pdf|png."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402

RH = float(os.environ.get('REPORT_H', '2')); RN = int(os.environ.get('REPORT_N', '1000'))
MAIN = ['L0 frozen', 'L1 once-CP', 'L2 emp', 'L3 conformal', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'L7 recal-any',
        'REF oracle']


def read(pattern):
    fs = [f for f in sorted(glob.glob(pattern)) if not f.endswith('_hourly.csv')]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def md(df, cols=None, fmt='{:.3f}'):
    d = df[cols] if cols else df
    d = d.copy()
    for c in d.columns:
        if d[c].dtype.kind == 'f':
            d[c] = d[c].map(lambda v: '' if pd.isna(v) else fmt.format(v))
    return d.to_markdown(index=False)


def fig_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    T, F = f'{a.out}/tables', f'{a.out}/figures'; os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    plt = fig_setup(); R = []
    info = json.load(open(f'{a.res}/data_info.json')) if os.path.exists(f'{a.res}/data_info.json') else {}
    R.append('# ' + os.environ.get('REPORT_TITLE', 'Temporal study: lifelong alert-budget control on CSE-CIC-IDS2018 (one epoch per capture day)') + '\n')
    if info:
        R.append(f"Source day {info['source_day']}; {len(info['epochs'])} epochs: {', '.join(info['epochs'])}. "
                 f"Memory {info['n_mem']}, source calibration {info['n_srccal']}.\n")
        R.append(md(pd.DataFrame([dict(day=d, benign=info['benign_per_epoch'][d], attacks=info['attack_per_epoch'][d],
                                       span_h=info['span_h'][d]) for d in info['epochs']])) + '\n')

    main_df = read(f'{a.res}/main/*.csv')
    if len(main_df):
        S = L.summarize(main_df); S.to_csv(f'{T}/summary_main.csv', index=False)
        # headline: window protocol, H=2, alpha=0.05, all n
        h = S[(S.protocol == 'window') & (S.H_hours == RH) & (S.alpha == 0.05)]
        piv = h.pivot_table(index='method', columns='n_new', values='exceed_fw').reindex(MAIN)
        R.append(f'## K1. Family-wise exceedance P(any epoch FPR > alpha), window protocol H = {RH:g} h, alpha = 0.05\n')
        R.append('Lifelong guarantee requires <= delta = 0.10 (only L5/L6 claim it; L4 claims it per epoch only).\n')
        R.append(piv.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')
        for al in (0.01, 0.05, 0.10):
            x = S[(S.protocol == 'window') & (S.H_hours == RH) & (S.alpha == al) & (S.n_new == RN)]
            if len(x):
                R.append(f'### alpha = {al}, n_new = {RN} (window, H = {RH:g} h)\n')
                R.append(md(x, ['method', 'exceed_epoch', 'exceed_fw', 'exceed_fw_lo', 'exceed_fw_hi', 'feasible',
                                'fpr_mean', 'tpr_mean']) + '\n')
        # window vs random protocol
        w = S[(S.alpha == 0.05) & (S.method.isin(['L4 CP-const', 'L6 CP-any', 'L2 emp'])) &
              (((S.protocol == 'window') & (S.H_hours == RH)) | (S.protocol == 'random'))]
        R.append(f'## K2. Time order matters: window (collect first {RH:g} h, test later) vs random (old protocol), alpha = 0.05\n')
        R.append(md(w.sort_values(['method', 'n_new', 'protocol']),
                    ['method', 'n_new', 'protocol', 'exceed_epoch', 'exceed_fw', 'tpr_mean']) + '\n')
        # collection window length
        c = S[(S.protocol == 'window') & (S.alpha == 0.05) & (S.n_new == RN)]
        R.append(f'## K3. Length of the collection window H (n_new = {RN}, alpha = 0.05)\n')
        R.append(c.pivot_table(index='method', columns='H_hours', values='exceed_fw').reindex(MAIN).reset_index()
                 .to_markdown(index=False, floatfmt='.3f') + '\n')
        # drift of the frozen detector per day
        d0 = main_df[(main_df.status == 'ok') & (main_df.protocol == 'window') & (main_df.H_hours == RH) &
                     (main_df.n_new == RN)]
        per_day = d0.groupby(['day', 'epoch', 'alpha', 'method']).agg(fpr=('fpr', 'mean'), exceed=('exceed', 'mean'),
                                                                       tpr=('tpr', 'mean')).reset_index()
        per_day.to_csv(f'{T}/per_epoch_window_H{RH:g}_n{RN}.csv', index=False)
        p5 = per_day[per_day.alpha == 0.05].pivot_table(index=['epoch', 'day'], columns='method', values='fpr')
        R.append(f'## K4. Mean FPR per epoch (window, H = {RH:g} h, n_new = {RN}, alpha = 0.05)\n')
        R.append(p5.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')
        p5e = per_day[per_day.alpha == 0.05].pivot_table(index=['epoch', 'day'], columns='method', values='exceed')
        R.append('### Per-epoch exceedance (fraction of seeds)\n')
        R.append(p5e.reset_index().to_markdown(index=False, floatfmt='.2f') + '\n')
        pt = per_day[per_day.alpha == 0.05].pivot_table(index=['epoch', 'day'], columns='method', values='tpr')
        R.append('### Mean TPR per epoch\n')
        R.append(pt.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')
        # figures
        fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
        for k, al in enumerate((0.01, 0.05, 0.10)):
            x = S[(S.protocol == 'window') & (S.H_hours == RH) & (S.alpha == al)]
            for meth, st in [('L0 frozen', 'k:'), ('L2 emp', 'C3-'), ('L4 CP-const', 'C1-'), ('L5 CP-K', 'C2--'),
                             ('L6 CP-any', 'C0-')]:
                y = x[x.method == meth].sort_values('n_new')
                if len(y):
                    ax[k].plot(y.n_new, y.exceed_fw, st, marker='o', ms=3, label=meth)
            ax[k].axhline(0.10, color='grey', lw=0.8, ls='--'); ax[k].set_xscale('log'); ax[k].set_title(f'alpha = {al}')
            ax[k].set_xlabel('new benign sample per epoch')
        ax[0].set_ylabel('P(any epoch exceeds alpha)'); ax[-1].legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(f'{F}/fig_familywise_vs_n.pdf'); fig.savefig(f'{F}/fig_familywise_vs_n.png', dpi=150)
        fig, ax = plt.subplots(figsize=(6, 3))
        for meth, st in [('L0 frozen', 'k:'), ('L1 once-CP', 'C4-'), ('L2 emp', 'C3-'), ('L6 CP-any', 'C0-')]:
            y = per_day[(per_day.alpha == 0.05) & (per_day.method == meth)].sort_values('epoch')
            ax.plot(y.epoch, y.fpr, st, marker='o', ms=3, label=meth)
        ax.axhline(0.05, color='grey', lw=0.8, ls='--'); ax.set_xlabel('epoch (capture day)'); ax.set_ylabel('mean FPR')
        ax.legend(frameon=False, fontsize=7); fig.tight_layout()
        fig.savefig(f'{F}/fig_fpr_per_epoch.pdf'); fig.savefig(f'{F}/fig_fpr_per_epoch.png', dpi=150)

    hr = glob.glob(f'{a.res}/main/*_hourly.csv')
    if hr:
        H = pd.concat([pd.read_csv(f) for f in hr]); H = H[(H.alpha == 0.05) & (H.n_new == RN) & (H.H_hours == RH)]
        if len(H):
            g = H.groupby(['method', 'hour']).fpr.mean().unstack(0)
            g.to_csv(f'{T}/hourly_fpr_window_H{RH:g}_n{RN}_a005.csv')
            R.append(f'## K5. Within-epoch drift: mean FPR by hour after the start of the epoch (window H = {RH:g} h, n_new = {RN}, alpha = 0.05)\n')
            R.append(g.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n')

    for grid, title in [('contam', 'K6. Contaminated benign sample (attack share in the new sample)'),
                        ('split', 'K7. Calibration fraction of the new sample')]:
        d = read(f'{a.res}/{grid}/*.csv')
        if len(d):
            S2 = L.summarize(d, keys=('contam', 'cal_frac', 'alpha', 'method')); S2.to_csv(f'{T}/summary_{grid}.csv', index=False)
            x = S2[(S2.alpha == 0.05) & S2.method.isin(['L2 emp', 'L4 CP-const', 'L6 CP-any', 'L7 recal-any'])]
            R.append(f'## {title} (window, H = {d.H_hours.iloc[0]:g} h, n_new = {int(d.n_new.iloc[0])}, alpha = 0.05)\n')
            R.append(md(x, ['contam', 'cal_frac', 'method', 'exceed_epoch', 'exceed_fw', 'fpr_mean', 'tpr_mean']) + '\n')
    d = read(f'{a.res}/retrain/*.csv')
    if len(d):
        S3 = L.summarize(d, keys=('n_new', 'alpha', 'method')); S3.to_csv(f'{T}/summary_retrain.csv', index=False)
        R.append(f'## K8. Retraining baseline (Isolation Forest retrained every epoch), window H = {d.H_hours.iloc[0]:g} h\n')
        R.append(md(S3, ['n_new', 'alpha', 'method', 'exceed_epoch', 'exceed_fw', 'fpr_mean', 'tpr_mean']) + '\n')
        if 'fit_seconds' in d:
            R.append(f"Mean IF fit time per epoch: {d.fit_seconds.mean():.2f} s.\n")
    open(f'{a.out}/REPORT_TEMPORAL.md', 'w').write('\n'.join(R))
    print('report written:', f'{a.out}/REPORT_TEMPORAL.md')


if __name__ == '__main__':
    main()
