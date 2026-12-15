"""STEP 6: cross-dataset table CSE-CIC-IDS2018 vs CIDDS-001 (daily, weekly). Numbers only from result tables.
Usage (from temporal_cidds/): python src/make_cross_dataset.py
Inputs: ../temporal/reports/tables/{headline,guarantee_check}.csv, ../temporal/results/temporal/data_info.json (read only),
reports/daily/tables/{headline,guarantee_check}.csv, reports/weekly/tables/weekly_fw.csv, results/*/data_info.json.
Writes reports/CROSS_DATASET.md and reports/tables/cross_dataset_{fw,pooled}.csv."""
import json

import pandas as pd

METH = ['L0 frozen', 'L2 emp', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any', 'L7 recal-any']
AL = (0.01, 0.05, 0.10)


def main():
    cse = pd.read_csv('../temporal/reports/tables/headline.csv'); cse = cse[cse.protocol == 'window']
    cse_g = pd.read_csv('../temporal/reports/tables/guarantee_check.csv')
    cse_K = len(json.load(open('../temporal/results/temporal/data_info.json'))['epochs'])
    dh = pd.read_csv('reports/daily/tables/headline.csv'); dh = dh[dh.protocol == 'window']
    dg = pd.read_csv('reports/daily/tables/guarantee_check.csv')
    wf = pd.read_csv('reports/weekly/tables/weekly_fw.csv')
    rows = []
    for m in METH:
        for al in AL:
            x = cse[(cse.method == m) & (cse.alpha == al)].iloc[0]
            k, n = map(int, x.fw_breach.split('/'))
            rows.append(dict(dataset='CSE-CIC-IDS2018', setting='window H=2 h, n_new=1000', K=cse_K, method=m, alpha=al,
                             k=k, n=n, fw=k / n, lo=x.fw_lo, hi=x.fw_hi, tpr=x.tpr_mean))
            x = dh[(dh.method == m) & (dh.alpha == al)].iloc[0]
            k, n = map(int, x.fw_breach.split('/'))
            rows.append(dict(dataset='CIDDS-001 daily', setting=f'window H={x.H:g} h, n_new={int(x.n_new)}',
                             K=int(x.epochs), method=m, alpha=al, k=k, n=n, fw=k / n, lo=x.fw_lo, hi=x.fw_hi, tpr=x.tpr_mean))
            for lab, name in (('weekly', 'CIDDS-001 weekly'), ('weekly_kp', 'CIDDS-001 weekly (keep-partial)')):
                y = wf[(wf.study == lab) & (wf.protocol == 'window') & (wf.n_new == 2000) & (wf.method == m) & (wf.alpha == al)]
                if len(y):
                    y = y.iloc[0]
                    rows.append(dict(dataset=name, setting='window H=24 h, n_new=2000', K=int(y.epochs), method=m,
                                     alpha=al, k=int(y.k), n=int(y.seeds), fw=y.exceed_fw, lo=y.fw_lo, hi=y.fw_hi,
                                     tpr=y.tpr_mean))
    F = pd.DataFrame(rows); F.to_csv('reports/tables/cross_dataset_fw.csv', index=False)
    F['cell'] = F.apply(lambda r: f'{r.k}/{r.n} = {r.fw:.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1)
    ds = list(dict.fromkeys(F.dataset))
    md = ['# CROSS-DATASET comparison: CSE-CIC-IDS2018 (AWS) vs CIDDS-001 (OpenStack private cloud)\n',
          'Family-wise breach P(some epoch has FPR > alpha) with exact 95% Clopper-Pearson CI over 50 seeds (the '
          "operator's random subsample/split given the recorded traffic). Target for L5/L6: <= delta = 0.10. "
          'Window protocol: the new benign sample is drawn from the first H hours of each epoch and the rest of the epoch '
          'is the test period. Settings: CSE H = 2 h / n_new = 1000 (its headline); CIDDS daily H = 8 h / n_new = 2000; '
          'CIDDS weekly H = 24 h / n_new = 2000. Mean TPR is over seeds and epochs with attacks (CIDDS: weeks 1-2 '
          'only; weekly: epoch 1 only).\n']
    for al in AL:
        t = F[F.alpha == al].pivot_table(index='method', columns='dataset', values='cell', aggfunc='first')[ds].reindex(METH)
        md += [f'## alpha = {al:g}: family-wise breach\n', t.reset_index().to_markdown(index=False) + '\n']
    tp = F.pivot_table(index=['method'], columns=['dataset', 'alpha'], values='tpr').reindex(METH)
    tp = tp[[c for d in ds for c in tp.columns if c[0] == d]]
    tp.columns = [f'{d} a={a:g}' for d, a in tp.columns]
    md += ['## Mean TPR\n', tp.reset_index().to_markdown(index=False, floatfmt='.3f') + '\n']
    md += ['## Number of adapted epochs K\n',
           F.groupby('dataset').K.first().reindex(ds).reset_index().to_markdown(index=False) + '\n']
    # pooled grid breach rates
    P = []
    for name, G in (('CSE-CIC-IDS2018', cse_g), ('CIDDS-001 daily', dg)):
        for (m, p), x in G[G.method.isin(['L5 CP-K', 'L6 CP-any'])].groupby(['method', 'protocol']):
            P.append(dict(dataset=name, method=m, protocol=p, cells=len(x), pooled_fw=x.k.sum() / x.seeds.sum(),
                          cells_point_gt_delta=int((x.exceed_fw > 0.1).sum()),
                          cells_holm_sig=int((x.p_holm_per_method < 0.05).sum()), max_fw=x.exceed_fw.max()))
    for lab, name in (('weekly', 'CIDDS-001 weekly'), ('weekly_kp', 'CIDDS-001 weekly (keep-partial)')):
        x0 = wf[(wf.study == lab) & wf.method.isin(['L5 CP-K', 'L6 CP-any'])]
        for (m, p), x in x0.groupby(['method', 'protocol']):
            P.append(dict(dataset=name, method=m, protocol=p, cells=len(x), pooled_fw=x.k.sum() / x.seeds.sum(),
                          cells_point_gt_delta=int((x.exceed_fw > 0.1).sum()),
                          cells_holm_sig=int((x.p_holm_per_method < 0.05).sum()), max_fw=x.exceed_fw.max()))
    P = pd.DataFrame(P); P.to_csv('reports/tables/cross_dataset_pooled.csv', index=False)
    md += ['## Pooled family-wise breach rate over the whole main grid (L5, L6)\n',
           'Pooled = total breaching seeds / total seeds over all cells (descriptive: cells share the same traffic). '
           '`cells_holm_sig` = cells where the one-sided binomial test of H0: fw <= 0.10 is rejected after Holm '
           '(per method over all main-grid cells of that dataset: CSE 48, CIDDS daily 36, CIDDS weekly 18).\n',
           P.to_markdown(index=False, floatfmt='.3f') + '\n']
    open('reports/CROSS_DATASET.md', 'w').write('\n'.join(md)); print('\n'.join(md)[:3000])


if __name__ == '__main__':
    main()
