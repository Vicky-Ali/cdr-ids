#!/usr/bin/env python3
"""Numbers and table rows for the lifelong (time-ordered) study.

Reads ONLY results_lt/{cse,cidds,cidds_weekly}/ (copied unchanged from the experiment runs) and writes
  numbers_lt.tex / numbers_lt.json : every result number as \\nv{lt:...}
  tables/lt_*_rows.tex              : table bodies (one style: booktabs, rate [95% CI], 3-decimal TPR)
Run from the manuscript root:  python3 scripts/build_numbers_lt.py
"""
import json
import math
import os

import pandas as pd

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(MS, 'results_lt')
DS = {'cse': dict(dir='cse', H=2.0, n=1000, name='CSE-CIC-IDS2018'),
      'cid': dict(dir='cidds', H=8.0, n=2000, name='CIDDS-001')}
ALPHAS = (0.01, 0.05, 0.10)
CODE = {'L0 frozen': 'L0', 'L1 once-CP': 'L1', 'L2 emp': 'L2', 'L3 conformal': 'L3', 'L4 CP-const': 'L4',
        'L5 CP-K': 'L5', 'L6 CP-any': 'L6', 'L7 recal-any': 'L7', 'REF oracle': 'REF',
        'IF-retrain CP-any': 'IFcp', 'IF-retrain src-thr': 'IFsrc'}
# display names used in every table (also defined as macros in preamble.tex)
NAME = {'L0': r'\mFrozen', 'L1': r'\mOnce', 'L2': r'\mEmp', 'L3': r'\mConf', 'L4': r'\mRep', 'L5': r'\mHor',
        'L6': r'\mAny', 'L7': r'\mAnyNI', 'REF': r'\mOracle', 'IFcp': r'\mIFcp', 'IFsrc': r'\mIFsrc'}
N = {}


def put(key, val):
    assert key not in N, key
    N[key] = val


def f2(x):
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.2f}'


def f3(x):
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.3f}'


def a_key(a):
    return f'{a:.2f}'


def pfmt(p):
    """p-value as LaTeX: < 0.001 in scientific notation, else 3 decimals."""
    if p >= 0.001:
        return f'{p:.3f}'
    e = int(math.floor(math.log10(p))); m = p / 10 ** e
    return f'{m:.0f}\\times10^{{{e}}}' if round(m, 0) != 10 else f'10^{{{e + 1}}}'   # use inside math mode


def read(ds, name):
    return pd.read_csv(os.path.join(R, ds, name))


def main():
    rows = {}
    for d, cfg in DS.items():
        S = read(cfg['dir'], 'summary_main.csv'); S['code'] = S.method.map(CODE)
        info = json.load(open(os.path.join(R, cfg['dir'], 'data_info.json')))
        K = len(info['epochs']); put(f'lt:{d}:K', str(K))
        put(f'lt:{d}:H', f"{cfg['H']:g}"); put(f'lt:{d}:n', str(cfg['n'])); put(f'lt:{d}:m', str(cfg['n'] // 2))
        bpe = list(info['benign_per_epoch'].values())
        put(f'lt:{d}:benign:min', f'{min(bpe):,}'.replace(',', '{,}')); put(f'lt:{d}:benign:max', f'{max(bpe):,}'.replace(',', '{,}'))
        sp = list(info['span_h'].values()); put(f'lt:{d}:span:min', f'{min(sp):.0f}'); put(f'lt:{d}:span:max', f'{max(sp):.0f}')
        put(f'lt:{d}:nmem', f"{info['n_mem']:,}".replace(',', '{,}')); put(f'lt:{d}:nsrccal', f"{info['n_srccal']:,}".replace(',', '{,}'))
        # ---------- headline: window protocol at the pre-specified (H, n) ----------
        hl = S[(S.protocol == 'window') & (S.H_hours == cfg['H']) & (S.n_new == cfg['n'])]
        for _, r in hl.iterrows():
            k = f"lt:{d}:hl:{a_key(r.alpha)}:{r.code}"
            put(k + ':fw', f2(r.exceed_fw)); put(k + ':lo', f2(r.exceed_fw_lo)); put(k + ':hi', f2(r.exceed_fw_hi))
            put(k + ':k', str(int(round(r.exceed_fw * r.seeds)))); put(k + ':ep', f3(r.exceed_epoch))
            put(k + ':tpr', f3(r.tpr_mean)); put(k + ':fpr', f3(r.fpr_mean)); put(k + ':feas', f2(r.feasible))
        put(f'lt:{d}:seeds', str(int(hl.seeds.iloc[0])))
        # table rows: main lifelong table (one panel per dataset)
        L = []
        for c in ['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'REF']:
            cells = []
            for a in ALPHAS:
                k = f'lt:{d}:hl:{a_key(a)}:{c}'
                cells += [f'\\nv{{{k}:fw}} [\\nv{{{k}:lo}}, \\nv{{{k}:hi}}]', f'\\nv{{{k}:tpr}}']
            nm = NAME[c] if c != 'L6' else r'\textbf{' + NAME[c] + '}'
            if c == 'REF':
                L.append(r'\midrule')
            L.append(nm + ' & ' + ' & '.join(cells) + r' \\')
        rows[f'lt_main_{d}'] = L
        # ---------- figure data: fw vs n_new (window, headline H) ----------
        # (figures read summary_main.csv directly)
        # every window cell: TPR / breach per (H, n, alpha, method)
        for _, r in S[S.protocol == 'window'].iterrows():
            k = f"lt:{d}:cell:{r.H_hours:g}:{int(r.n_new)}:{a_key(r.alpha)}:{r.code}"
            put(k + ':tpr', f3(r.tpr_mean)); put(k + ':fw', f2(r.exceed_fw))
        P = read(cfg['dir'], [f for f in os.listdir(os.path.join(R, cfg['dir'])) if f.startswith('per_epoch_window')][0])
        y = P[(P.alpha.round(2) == 0.05) & (P.method == 'L0 frozen')]
        put(f'lt:{d}:frozen:epmax', f3(y.fpr.max()))
        z = P[(P.alpha.round(2) == 0.05) & (P.method == 'L6 CP-any')]
        put(f'lt:{d}:L6:epmax', f3(z.fpr.max()))
        # ---------- window vs random (headline n) ----------
        for prot, H in (('window', cfg['H']), ('random', 0.0)):
            x = S[(S.protocol == prot) & (S.H_hours == H) & (S.n_new == cfg['n'])]
            for _, r in x.iterrows():
                k = f"lt:{d}:{prot}:{a_key(r.alpha)}:{r.code}"
                put(k + ':fw', f2(r.exceed_fw)); put(k + ':lo', f2(r.exceed_fw_lo)); put(k + ':hi', f2(r.exceed_fw_hi))
                put(k + ':ep', f3(r.exceed_epoch)); put(k + ':eplo', f3(r.exceed_epoch_lo)); put(k + ':ephi', f3(r.exceed_epoch_hi))
        # ---------- grid-wide guarantee check (Holm per method, as in the run) ----------
        G = read(cfg['dir'], 'guarantee_check.csv'); G['code'] = G.method.map(CODE)
        for (c, prot), x in G.groupby(['code', 'protocol']):
            k = f'lt:{d}:grid:{prot}:{c}'
            put(k + ':cells', str(len(x))); put(k + ':pooled', f3(x.exceed_fw.mean()))
            put(k + ':point', str(int((x.exceed_fw > 0.10).sum()))); put(k + ':sig', str(int((x.p_holm_per_method < 0.05).sum())))
            put(k + ':max', f2(x.exceed_fw.max()))
        GR = []
        for c in ['L4', 'L5', 'L6', 'L7']:
            cells = []
            for prot in ('window', 'random'):
                k = f'lt:{d}:grid:{prot}:{c}'
                cells += [f'\\nv{{{k}:sig}}/\\nv{{{k}:cells}}', f'\\nv{{{k}:pooled}}', f'\\nv{{{k}:max}}']
            nm = NAME[c] if c != 'L6' else r'\textbf{' + NAME[c] + '}'
            GR.append(nm + ' & ' + ' & '.join(cells) + r' \\')
        rows[f'lt_grid_{d}'] = GR
        # ---------- tests ----------
        M = read(cfg['dir'], 'tests_mcnemar.csv')
        for _, r in M.iterrows():
            k = f"lt:{d}:mc:{a_key(r.alpha)}:{CODE[r.A]}:{CODE[r.B]}"
            put(k + ':p', pfmt(r.p_holm_all12)); put(k + ':bonly', str(int(r.B_only))); put(k + ':aonly', str(int(r.A_only)))
        W = read(cfg['dir'], 'tests_wilcoxon.csv')
        for _, r in W.iterrows():
            k = f"lt:{d}:wx:{a_key(r.alpha)}:{int(r.n_new)}:{CODE[r.A]}:{CODE[r.B]}"
            put(k + ':a', f3(r.tpr_A)); put(k + ':b', f3(r.tpr_B)); put(k + ':p', pfmt(r.p_holm))
        # ---------- contamination ----------
        C = read(cfg['dir'], 'summary_contam.csv'); C['code'] = C.method.map(CODE)
        for _, r in C[C.alpha.round(2) == 0.05].iterrows():
            k = f"lt:{d}:con:{r.contam:g}:{r.code}"
            put(k + ':fw', f2(r.exceed_fw)); put(k + ':tpr', f3(r.tpr_mean)); put(k + ':ep', f3(r.exceed_epoch))
        # ---------- retraining ----------
        T = read(cfg['dir'], 'summary_retrain.csv'); T['code'] = T.method.map(CODE)
        for _, r in T.iterrows():
            k = f"lt:{d}:ret:{int(r.n_new)}:{a_key(r.alpha)}:{r.code}"
            put(k + ':fw', f2(r.exceed_fw)); put(k + ':tpr', f3(r.tpr_mean)); put(k + ':feas', f2(r.feasible))
        put(f'lt:{d}:ret:seeds', str(int(T.seeds.iloc[0])))
        for n in sorted(T.n_new.unique()):
            x = S[(S.protocol == 'window') & (S.H_hours == cfg['H']) & (S.n_new == n) & (S.code.isin(['L6']))]
            for _, r in x.iterrows():
                k = f"lt:{d}:retL6:{int(n)}:{a_key(r.alpha)}"
                put(k + ':fw', f2(r.exceed_fw)); put(k + ':tpr', f3(r.tpr_mean))
        # ---------- shift ----------
        Sh = read(cfg['dir'], 'shift_per_epoch.csv')
        put(f'lt:{d}:ks:min', f3(Sh.ks_vs_source.min())); put(f'lt:{d}:ks:max', f3(Sh.ks_vs_source.max()))
        put(f'lt:{d}:auc:min', f3(Sh.auroc_vs_source.min())); put(f'lt:{d}:auc:max', f3(Sh.auroc_vs_source.max()))
        put(f'lt:{d}:frozen05:min', f3(Sh['frozenFPR_a0.05'].min())); put(f'lt:{d}:frozen05:max', f3(Sh['frozenFPR_a0.05'].max()))

    # ---------- robustness table rows (contamination + retraining), alpha = 0.05 ----------
    RB = []
    for d, cfg in DS.items():
        nm = DS[d]['name']
        RB.append(r'\multicolumn{5}{@{}l}{\textit{' + nm + r'} ($H = \nv{lt:' + d + r':H}$\,h, $\nnew = \nv{lt:' + d + r':n}$)} \\')
        for c in (0.01, 0.02, 0.05):
            k6, k7 = f'lt:{d}:con:{c:g}:L6', f'lt:{d}:con:{c:g}:L7'
            RB.append(f'\\quad {int(c * 100)}\\,\\% attack flows & \\nv{{{k6}:fw}} & \\nv{{{k6}:tpr}} & \\nv{{{k7}:fw}} & \\nv{{{k7}:tpr}} \\\\')
    rows['lt_contam'] = RB
    RT = []
    for d, cfg in DS.items():
        T = read(cfg['dir'], 'summary_retrain.csv')
        for n in sorted(T.n_new.unique()):
            k6, ki, ks = f'lt:{d}:retL6:{int(n)}:0.05', f'lt:{d}:ret:{int(n)}:0.05:IFcp', f'lt:{d}:ret:{int(n)}:0.05:IFsrc'
            RT.append(f"{cfg['name']} & {int(n)} & \\nv{{{k6}:fw}} & \\nv{{{k6}:tpr}} & \\nv{{{ki}:fw}} & \\nv{{{ki}:tpr}} & \\nv{{{ks}:fw}} & \\nv{{{ks}:tpr}} \\\\")
    rows['lt_retrain'] = RT

    # ---------- dataset-specific facts ----------
    cse_rep = json.load(open(os.path.join(R, 'cse', 'prep_report.json')))
    ben = [v['label_counts'].get('BENIGN', v['label_counts'].get('Benign', 0)) for v in cse_rep['days'].values()]
    put('lt:cse:rawbenign:min', f'{min(ben) / 1e6:.1f}'); put('lt:cse:rawbenign:max', f'{max(ben) / 1e6:.1f}')
    put('lt:cse:days', str(len(cse_rep['days']))); put('lt:cse:nfeat', str(cse_rep['days'][next(iter(cse_rep['days']))]['n_features']))
    put('lt:cse:nclass', str(len({k for v in cse_rep['days'].values() for k in v['label_counts'] if k.upper() != 'BENIGN' and 'ttempt' not in k})))
    put('lt:cse:pbenign', f"{cse_rep['p_benign']:g}"); put('lt:cse:attackcap', f"{cse_rep['attack_cap']:,}".replace(',', '{,}'))
    cid_rep = json.load(open(os.path.join(R, 'cidds', 'cidds_prep.npz.json')))
    tot = sum(cid_rep['class_counts'].values()); put('lt:cid:nclass', str(len(cid_rep['attack_kept_per_class'])))
    put('lt:cid:rawflows', f'{tot / 1e6:.1f}'); put('lt:cid:pbenign', f"{cid_rep['p_benign']:g}")
    put('lt:cid:benignkept', f"{cid_rep['benign_kept'] / 1e6:.2f}"); put('lt:cid:attackkept', f"{cid_rep['attack_kept']:,}".replace(',', '{,}'))
    put('lt:cid:attackcap', f"{cid_rep['attack_cap']:,}".replace(',', '{,}'))
    A = json.load(open(os.path.join(R, 'cidds', 'anomaly_numbers.json')))
    put('lt:cid:an:H2sig', str(A['L6|H2']['holm'])); put('lt:cid:an:H2cells', str(A['L6|H2']['cells']))
    put('lt:cid:an:H8sig', str(A['L6|H8']['holm'])); put('lt:cid:an:H8cells', str(A['L6|H8']['cells']))
    put('lt:cid:an:H8br', str(A['L6_H8_breaches'])); put('lt:cid:an:H8bre07', str(A['L6_H8_breaches_e07']))
    put('lt:cid:an:ratiomed', f"{A['L6_breach_ratio_median']:.2f}"); put('lt:cid:an:ratiomax', f"{A['L6_breach_ratio_max']:.2f}")
    put('lt:cid:an:brtotal', str(A['L6_breaches_total'])); put('lt:cid:an:bre07', str(A['L6_breaches_by_day']['2017-03-22']))
    put('lt:cid:an:eve0322', f"{A['evening_normal_per_h_0322'] / 1e3:.1f}"); put('lt:cid:an:evemed', f"{A['evening_normal_per_h_weekday_median'] / 1e3:.1f}")
    put('lt:cid:an:L4epH2', f"{A['L4_epoch_exceed_a005']['H2']:.3f}"); put('lt:cid:an:L4epH8', f"{A['L4_epoch_exceed_a005']['H8']:.3f}")
    put('lt:cid:an:L4e07', f"{A['L4_H8n2000_epoch_exceed_e07']:.2f}")
    put('lt:cid:an:feas001:H8n1000', f"{A['L6_feas_a001']['H8_n1000']:.2f}")
    put('lt:cid:an:restq95e07', f"{A['e07_restFPR_win8_q95']:.3f}"); put('lt:cid:an:restq95other', f"{A['median_restFPR_win8_q95_other']:.3f}")
    hp = read('cidds', 'datacheck_hour_profile.csv')
    # weekday flows per hour: working hours 08-17 vs night 00-05
    put('lt:cid:workratio', f"{hp[hp.hour.between(8, 17)].weekday.mean() / hp[hp.hour.between(0, 5)].weekday.mean():.0f}")
    put('lt:cid:weekendratio', f"{hp.weekend.sum() / hp.weekday.sum():.2f}")
    # CSE anomalies
    hs = read('cse', 'hourly_summary.csv')
    r6 = hs[(hs.method == 'L6 CP-any') & (hs.alpha.round(2) == 0.05)].iloc[0]
    put('lt:cse:an:hourmax', f'{r6.max_ratio:.2f}'); put('lt:cse:an:rhodays', str(int(r6.days_rho_pos)))
    ts = read('cse', 'tail_share.csv')
    put('lt:cse:an:tailmin', f'{100 * ts.share_hours_ge9.min():.2f}'); put('lt:cse:an:tailmax', f'{100 * ts.share_hours_ge9.max():.2f}')
    w28 = read('cse', 'wed28_exceed_a005.csv').set_index('method')
    for c, m in (('L4', 'L4 CP-const'), ('L5', 'L5 CP-K'), ('L6', 'L6 CP-any')):
        put(f'lt:cse:an:w28:{c}:H1n1000', f2(w28.loc[m, 'H1_n1000'])); put(f'lt:cse:an:w28:{c}:H4n2000', f2(w28.loc[m, 'H4_n2000']))
    # weekly CIDDS
    WK = pd.read_csv(os.path.join(R, 'cidds_weekly', 'weekly_fw.csv'))
    WK['code'] = WK.method.map(CODE)
    x = WK[(WK.study == 'weekly') & (WK.protocol == 'window') & (WK.n_new == 2000)]
    for _, r in x.iterrows():
        k = f'lt:wk:{a_key(r.alpha)}:{r.code}'
        put(k + ':fw', f2(r.exceed_fw)); put(k + ':lo', f2(r.fw_lo)); put(k + ':hi', f2(r.fw_hi)); put(k + ':tpr', f3(r.tpr_mean))
    put('lt:wk:K', str(int(x.epochs.iloc[0])))
    put('lt:wk:L6sig', str(A['weekly_L6_holm'])); put('lt:wk:L6cells', str(A['weekly_L6_cells']))

    # ---------- schedule arithmetic (closed form; delta = 0.10) ----------
    delta = 0.10
    for i in (1, 9, 26):
        di = 6 * delta / (math.pi ** 2 * i ** 2); put(f'lt:sch:d:{i}', f'{di:.5f}'.rstrip('0'))
        for a in ALPHAS:
            put(f'lt:sch:mmin:{a_key(a)}:{i}', str(int(math.ceil(math.log(di) / math.log(1 - a) - 1e-12))))
        put(f'lt:sch:mminK:{i}', str(int(math.ceil(math.log(delta / i) / math.log(1 - 0.05) - 1e-12))) if i > 1 else '')
    for K in (9, 26):
        put(f'lt:sch:fwind:{K}', f'{1 - (1 - delta) ** K:.2f}')     # 1-(1-delta)^K: independent per-epoch failures
    put('lt:sch:mmin:0.05:const', str(int(math.ceil(math.log(delta) / math.log(0.95) - 1e-12))))
    # ---------- write ----------
    with open(os.path.join(MS, 'numbers_lt.tex'), 'w') as fh:
        fh.write('% generated by scripts/build_numbers_lt.py from results_lt/ -- do not edit\n\\makeatletter\n')
        fh.write('\\providecommand{\\nv}[1]{\\@ifundefined{nv@#1}{\\textbf{??#1??}\\PackageError{numbers}{undefined number #1}{}}{\\@nameuse{nv@#1}}}\n')
        for k in sorted(N):
            fh.write(f'\\@namedef{{nv@{k}}}{{{N[k]}}}\n')
        fh.write('\\makeatother\n')
    json.dump(N, open(os.path.join(MS, 'numbers_lt.json'), 'w'), indent=0, sort_keys=True)
    for name, L in rows.items():
        open(os.path.join(MS, 'tables', name + '_rows.tex'), 'w').write(
            '% generated by scripts/build_numbers_lt.py -- do not edit\n' + '\n'.join(L) + '\n')
    print(len(N), 'numbers;', ', '.join(rows), 'tables')


if __name__ == '__main__':
    main()
