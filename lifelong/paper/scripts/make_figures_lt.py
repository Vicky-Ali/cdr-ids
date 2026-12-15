#!/usr/bin/env python3
"""Result figures of the lifelong study (vector PDF), drawn only from results_lt/.

fig_lt_fw_vs_n.pdf   family-wise breach vs new-sample size, both clouds, all alpha (summary_main.csv)
fig_lt_fpr_epoch.pdf mean FPR per epoch at alpha = 0.05, both clouds (per_epoch_window_*.csv)
fig_lt_where.pdf     where the anytime schedule breaches: per epoch (CIDDS) and per hour (both clouds)
Colours: one fixed colour per method in every figure (validated categorical slots 1-6, light mode; contrast WARN
relieved by a legend, distinct markers and line styles). Frozen is neutral grey.
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(MS, 'results_lt'); OUT = os.path.join(MS, 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
                     'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'stix',
                     'axes.edgecolor': '#444444', 'xtick.color': '#444444', 'ytick.color': '#444444'})
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
# method -> (label, colour, line style, marker, width)
ST = {'L6 CP-any': ('Anytime CP (ours)', '#257de0', '-', 'o', 1.8),
      'L4 CP-const': ('Repeated CP', '#f47230', '-', 's', 1.2),
      'L5 CP-K': ('Horizon CP', '#00b894', '--', '^', 1.2),
      'L2 emp': ('Empirical', '#f2a600', '-.', 'D', 1.2),
      'L7 recal-any': ('Anytime CP, no insertion', '#ee7fac', ':', 'v', 1.2),
      'L1 once-CP': ('Adapt once', '#008a17', '--', 'P', 1.2),
      'L0 frozen': ('Frozen', MUTED, ':', 'x', 1.2)}
DS = [('cse', 'CSE-CIC-IDS2018 (AWS)', 2.0, 1000, 'per_epoch_window_H2_n1000.csv'),
      ('cidds', 'CIDDS-001 (OpenStack)', 8.0, 2000, 'per_epoch_window_H8_n2000.csv')]


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)


def fig_fw_vs_n():
    meths = ['L0 frozen', 'L2 emp', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any']
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.7), sharey=True)
    for i, (d, title, H, _, _) in enumerate(DS):
        S = pd.read_csv(os.path.join(R, d, 'summary_main.csv'))
        S = S[(S.protocol == 'window') & (S.H_hours == H)]
        for j, a in enumerate((0.01, 0.05, 0.10)):
            ax = axes[i, j]; style(ax)
            x = S[S.alpha.round(2) == a]
            for m in meths:
                lab, c, ls, mk, lw = ST[m]
                y = x[x.method == m].sort_values('n_new')
                ax.plot(y.n_new, y.exceed_fw, ls=ls, color=c, lw=lw, marker=mk, ms=4, label=lab,
                        zorder=3 if m == 'L6 CP-any' else 2)
            ax.axhline(0.10, color=INK, lw=0.7, ls=(0, (4, 3)))
            ax.set_xscale('log'); ns = sorted(int(v) for v in x.n_new.unique()); ax.set_xticks(ns); ax.set_xticklabels([str(v) for v in ns])
            ax.minorticks_off(); ax.set_ylim(-0.03, 1.03)
            ax.set_title(f'{title}, $\\alpha = {a:g}$', loc='left')
            if j == 0:
                ax.set_ylabel('P(any epoch FPR $> \\alpha$)')
            if i == 1:
                ax.set_xlabel('new benign sample per epoch, $n_{\\mathrm{new}}$')
    axes[0, 1].text(axes[0, 1].get_xlim()[1], 0.12, r'$\delta = 0.10$', ha='right', va='bottom', fontsize=7, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, 'fig_lt_fw_vs_n.pdf')); plt.close(fig)


def fig_fpr_epoch():
    meths = ['L0 frozen', 'L1 once-CP', 'L2 emp', 'L6 CP-any']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1, 2.2]))
    for ax, (d, title, H, n, f) in zip(axes, DS):
        style(ax); P = pd.read_csv(os.path.join(R, d, f)); P = P[P.alpha.round(2) == 0.05]
        for m in meths:
            lab, c, ls, mk, lw = ST[m]
            y = P[P.method == m].sort_values('epoch')
            ax.plot(y.epoch, y.fpr, ls=ls, color=c, lw=lw, marker=mk, ms=3.5, label=lab, zorder=3 if m == 'L6 CP-any' else 2)
        ax.axhline(0.05, color=INK, lw=0.7, ls=(0, (4, 3)))
        ax.set_title(f'{title}\n$H = {H:g}$ h, $n_{{\\mathrm{{new}}}} = {n}$, $\\alpha = 0.05$', loc='left')
        ax.set_xlabel('epoch'); ax.set_ylim(0, None)
        ax.set_xticks(sorted(P.epoch.unique())[::1 if d == 'cse' else 2])
        if d == 'cidds':
            y = P[(P.method == 'L0 frozen')].set_index('day').fpr
            e7 = P[P.day.str.contains('2017-03-22')].epoch.iloc[0]
            ax.annotate('22 Mar: OpenStack\nfailure (11:00-14:00)', xy=(e7, y.filter(like='2017-03-22').iloc[0]),
                        xytext=(e7 + 2.5, 0.088), fontsize=6.5, color=INK,
                        arrowprops=dict(arrowstyle='-', lw=0.6, color=INK))
    axes[0].set_ylabel('mean FPR over seeds')
    axes[0].text(0.6, 0.0515, r'$\alpha$', fontsize=7, color=INK, va='bottom')
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, 'fig_lt_fpr_epoch.pdf')); plt.close(fig)


def fig_where():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    # (a) CIDDS: anytime-CP breaches per epoch, all window cells of the grid
    ax = axes[0]; style(ax)
    B = pd.read_csv(os.path.join(R, 'cidds', 'l5_l6_breaches_window.csv')); B = B[B.method == 'L6 CP-any']
    ep = pd.read_csv(os.path.join(R, 'cidds', 'per_epoch_window_H8_n2000.csv'))[['epoch', 'day']].drop_duplicates()
    cnt = B.groupby('epoch').size().reindex(ep.epoch, fill_value=0)
    cols = ['#257de0' if '2017-03-22' not in dname else '#f47230' for dname in ep.sort_values('epoch').day]
    ax.bar(cnt.index, cnt.values, color=cols, width=0.75)
    ax.set_xlabel('epoch'); ax.set_ylabel('breaching (run, cell) pairs')
    ax.set_title('(a) CIDDS-001: breaches of Anytime CP', loc='left')
    e7 = int(ep[ep.day.str.contains('2017-03-22')].epoch.iloc[0])
    ax.annotate('22 Mar', xy=(e7, cnt[e7]), xytext=(e7 + 2, cnt[e7] * 0.9), fontsize=6.5,
                arrowprops=dict(arrowstyle='-', lw=0.6, color=INK))
    # (b) CSE: FPR / alpha by hour after the first flow (median and max over days), anytime CP
    ax = axes[1]; style(ax)
    Hb = pd.read_csv(os.path.join(R, 'cse', 'hourly_by_day.csv'))
    Hb = Hb[(Hb.method == 'L6 CP-any') & (Hb.alpha.round(2) == 0.05) & (Hb.n >= 100)]   # same filter as the run
    Hc = Hb.pivot_table(index='hour', columns='day', values='ratio')
    ax.plot(Hc.index, Hc.median(axis=1), color='#257de0', lw=1.8, marker='o', ms=3, label='median over days')
    ax.plot(Hc.index, Hc.max(axis=1), color='#257de0', lw=1.0, ls='--', marker='o', ms=2.5, mfc='white', label='max over days')
    ax.axhline(1, color=INK, lw=0.7, ls=(0, (4, 3)))
    ax.set_xlabel('hours after the first flow of the day'); ax.set_ylabel('hourly FPR / $\\alpha$')
    ax.set_title('(b) CSE-CIC-IDS2018', loc='left'); ax.legend(frameon=False, loc='upper left')
    # (c) CIDDS: FPR / alpha by clock hour, weekday vs weekend, anytime CP
    ax = axes[2]; style(ax)
    Hk = pd.read_csv(os.path.join(R, 'cidds', 'hourly_l6_clock_a005.csv')).set_index('clock') / 0.05
    ax.plot(Hk.index, Hk.weekday, color='#257de0', lw=1.8, marker='o', ms=3, label='weekdays')
    ax.plot(Hk.index, Hk.weekend, color='#008a17', lw=1.2, ls='--', marker='P', ms=3, label='weekends')
    ax.axhline(1, color=INK, lw=0.7, ls=(0, (4, 3)))
    ax.axvspan(8, 16, color='#f0f0f0', zorder=0); ax.text(12, 0.02, 'collection\nwindow', ha='center', fontsize=6, color=MUTED)
    ax.set_xlabel('clock hour'); ax.set_xticks([0, 6, 12, 18, 23]); ax.set_ylim(0, None)
    ax.set_title('(c) CIDDS-001', loc='left'); ax.legend(frameon=False, loc='upper right')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_lt_where.pdf')); plt.close(fig)


if __name__ == '__main__':
    fig_fw_vs_n(); fig_fpr_epoch(); fig_where(); print('figures written')
