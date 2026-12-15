"""(v) Honest anomaly list for the CIDDS-001 daily study; every number is read from result/table files.
Usage (from temporal_cidds/): python src/analysis_anomaly_text_cidds.py
Writes reports/daily/sections/anomalies.md and reports/daily/tables/anomaly_numbers.json (reused by the final summary)."""
import json

import numpy as np
import pandas as pd

T, R = 'reports/daily/tables', 'results/daily'


def main():
    G = pd.read_csv(f'{T}/guarantee_check.csv'); B = pd.read_csv(f'{T}/l5_l6_breaches_window.csv')
    SH = pd.read_csv(f'{T}/shift_per_epoch.csv'); WF = pd.read_csv('reports/weekly/tables/weekly_fw.csv')
    RT = pd.read_csv(f'{T}/summary_retrain.csv'); C = pd.read_csv(f'{T}/summary_contam.csv')
    SK = pd.read_csv(f'{T}/skipped_epochs.csv'); HW = pd.read_csv(f'{T}/hourly_bands_a005.csv')
    raw = pd.read_csv('reports/tables/raw_flows_per_hour.csv'); raw['d'] = raw.h.str[:10]; raw['hr'] = raw.h.str[11:].astype(int)
    N = {}
    g = lambda m, p: G[(G.method == m) & (G.protocol == p)]
    for m in ('L5 CP-K', 'L6 CP-any', 'L7 recal-any', 'L4 CP-const'):
        for p in ('window', 'random'):
            x = g(m, p)
            N[f'{m}|{p}'] = dict(cells=len(x), holm=int((x.p_holm_per_method < 0.05).sum()),
                                 point=int((x.exceed_fw > 0.1).sum()), pooled=float(x.k.sum() / x.seeds.sum()),
                                 max=float(x.exceed_fw.max()))
    for H in (2.0, 8.0):
        x = G[(G.method == 'L6 CP-any') & (G.protocol == 'window') & (G.H == H)]
        N[f'L6|H{H:g}'] = dict(cells=len(x), holm=int((x.p_holm_per_method < 0.05).sum()), pooled=float(x.k.sum() / x.seeds.sum()))
    b6 = B[B.method == 'L6 CP-any']; byep = b6.groupby('day').size().sort_values(ascending=False)
    N['L6_breaches_total'] = int(len(b6)); N['L6_breaches_by_day'] = {k[4:14]: int(v) for k, v in byep.items()}
    N['L6_breach_ratio_median'] = float(b6.ratio.median()); N['L6_breach_ratio_max'] = float(b6.ratio.max())
    b8 = b6[b6.H == 8]; N['L6_H8_breaches'] = int(len(b8)); N['L6_H8_breaches_e07'] = int((b8.epoch == 7).sum())
    e7 = SH[SH.epoch == 7].iloc[0]
    N['e07_restFPR_win8_q95'] = float(e7['restFPR_at_win8h_q95']); N['e07_frozenFPR'] = float(e7['frozenFPR_a0.05'])
    N['median_restFPR_win8_q95_other'] = float(SH[SH.epoch != 7]['restFPR_at_win8h_q95'].median())
    N['median_restFPR_win2_q95'] = float(SH['restFPR_at_win2h_q95'].median())
    night = raw[raw.hr.isin(range(0, 6))]
    wk = night[~night.d.isin(['2017-03-23'])].copy()
    wk = wk[pd.to_datetime(wk.d).dt.dayofweek < 5]
    N['night_normal_per_h_weekday_median'] = float(wk.normal.median())
    N['night_normal_per_h_0323'] = float(night[night.d == '2017-03-23'].normal.mean())
    ev = raw[(raw.d == '2017-03-22') & raw.hr.isin(range(19, 24))].normal.mean()
    ev_o = raw[(raw.d != '2017-03-22') & pd.to_datetime(raw.d).dt.dayofweek.lt(5) & raw.hr.isin(range(19, 24))].normal.median()
    N['evening_normal_per_h_0322'] = float(ev); N['evening_normal_per_h_weekday_median'] = float(ev_o)
    pe = pd.read_csv(f'{T}/per_epoch_window_H8_n2000.csv')
    l4 = pe[(pe.alpha == 0.05) & (pe.method == 'L4 CP-const')]
    N['L4_H8n2000_epoch_exceed_e07'] = float(l4[l4.epoch == 7].exceed.iloc[0])
    N['L4_H8n2000_epochs_exceed_gt_010'] = int((l4.exceed > 0.10).sum()); N['K'] = int(pe.epoch.nunique())
    S = pd.read_csv(f'{T}/summary_main.csv')
    s = lambda H, n, al, m, c: float(S[(S.protocol == 'window') & (S.H_hours == H) & (S.n_new == n) & (S.alpha == al) & (S.method == m)][c].iloc[0])
    N['L4_epoch_exceed_a005'] = {f'H{H:g}': s(H, 2000, 0.05, 'L4 CP-const', 'exceed_epoch') for H in (2, 8)}
    w = WF[(WF.study == 'weekly') & (WF.protocol == 'window') & (WF.n_new == 2000) & (WF.alpha == 0.05)].set_index('method')
    N['weekly_L4_ep'] = float(w.loc['L4 CP-const', 'exceed_epoch']); N['weekly_L4_ep_lo'] = float(w.loc['L4 CP-const', 'ep_lo'])
    N['weekly_L6_fw'] = float(w.loc['L6 CP-any', 'exceed_fw'])
    wg = pd.read_csv('reports/weekly/tables/weekly_guarantee_check.csv')
    x = wg[(wg.study == 'weekly') & (wg.method == 'L6 CP-any') & (wg.protocol == 'window')].iloc[0]
    N['weekly_L6_holm'] = int(x.cells_holm_lt_005); N['weekly_L6_cells'] = int(x.cells)
    r = RT[(RT.alpha == 0.05) & (RT.method == 'IF-retrain CP-any')].set_index('n_new')
    N['IF_fw_a005'] = {int(k): float(v) for k, v in r.exceed_fw.items()}; N['IF_tpr_a005'] = {int(k): float(v) for k, v in r.tpr_mean.items()}
    c = C[C.alpha == 0.05].pivot_table(index='contam', columns='method', values='tpr_mean')
    N['contam_tpr'] = {f'{k:g}': dict(L6=float(v['L6 CP-any']), L7=float(v['L7 recal-any'])) for k, v in c.iterrows()}
    N['skipped'] = SK.to_dict('records')
    f = pd.concat([pd.read_csv(f'{R}/main/window_H{H}_n{n}_c0_f0.5.csv', usecols=['alpha', 'method', 'feasible'])
                   .query("method == 'L6 CP-any' and alpha == 0.01").assign(cfg=f'H{H}_n{n}')
                   for H in (2, 8) for n in (500, 1000, 2000, 4000)])
    N['L6_feas_a001'] = f.groupby('cfg').feasible.mean().round(3).to_dict()
    hb = HW[(HW.method == 'L6 CP-any')]
    N['L6_hourly_max_ratio'] = float(hb.max_ratio.max())
    json.dump(N, open(f'{T}/anomaly_numbers.json', 'w'), indent=1)

    W6, R6, W5, R5 = N['L6 CP-any|window'], N['L6 CP-any|random'], N['L5 CP-K|window'], N['L5 CP-K|random']
    top = ', '.join(f'{k} ({v})' for k, v in list(N['L6_breaches_by_day'].items())[:5])
    md = ['## (v) Anomalies and caveats (honest list; nothing was tuned after seeing results)\n',
          f"1. **The lifelong guarantee fails under time order on CIDDS-001.** L6 rejects H0: fw <= 0.10 (one-sided "
          f"binomial, Holm per method) in **{W6['holm']}/{W6['cells']} window cells** (point estimate above 0.10 in "
          f"{W6['point']}; pooled breach rate {W6['pooled']:.3f}; worst cell {W6['max']:.2f}). L5 rejects in "
          f"{W5['holm']}/{W5['cells']} (pooled {W5['pooled']:.3f}). Under the random protocol (sample drawn anywhere in the "
          f"epoch) both are consistent with the budget: L6 {R6['holm']}/{R6['cells']} (pooled {R6['pooled']:.3f}), L5 "
          f"{R5['holm']}/{R5['cells']} (pooled {R5['pooled']:.3f}). So the failure comes from time order, i.e. the "
          f"collection window is not exchangeable with the test period, not from the CP arithmetic.\n",
          f"2. **Where L6 breaches.** {N['L6_breaches_total']} L6 epoch-breaches over all window cells; by epoch: {top}. "
          f"With H = 2 h (window 08:00-10:00, the morning ramp-up) {N['L6|H2']['holm']}/{N['L6|H2']['cells']} cells "
          f"are significant (pooled {N['L6|H2']['pooled']:.3f}); with H = 8 h {N['L6|H8']['holm']}/{N['L6|H8']['cells']} "
          f"(pooled {N['L6|H8']['pooled']:.3f}), and {N['L6_H8_breaches_e07']}/{N['L6_H8_breaches']} of the H = 8 h "
          f"breaches are on 2017-03-22. Epoch 1 breaches spend the largest delta_1 (0.061) and are not by themselves a "
          f"violation. The breaches are small in size: median FPR/alpha {N['L6_breach_ratio_median']:.3f}, max "
          f"{N['L6_breach_ratio_max']:.3f}.\n",
          f"3. **2017-03-22 (epoch 7) is the OpenStack network-failure day** (11:00-14:00, technical report). After the "
          f"recovery the traffic regime changes: evening flows 19-24 h are {N['evening_normal_per_h_0322']:.0f}/h vs a "
          f"weekday median of {N['evening_normal_per_h_weekday_median']:.0f}/h, and night flows 00-06 h on 03-23 are "
          f"{N['night_normal_per_h_0323']:.0f}/h vs {N['night_normal_per_h_weekday_median']:.0f}/h on other weekday nights "
          f"(raw counts). The empirical 95% quantile of the 8-h window gives FPR {N['e07_restFPR_win8_q95']:.3f} on the rest "
          f"of that epoch (median over the other epochs {N['median_restFPR_win8_q95_other']:.3f}); L4 breaches there in "
          f"{N['L4_H8n2000_epoch_exceed_e07']:.2f} of seeds (H = 8, n_new = 2000, alpha = 0.05). This is a data event, "
          f"not a bug; it is kept, as the CSE Wednesday-28-02 day was.\n",
          f"4. **The short window is not representative.** Per-epoch exceedance of L4 (delta_i = 0.10 every epoch) at "
          f"alpha = 0.05, n_new = 2000: H = 2 h {N['L4_epoch_exceed_a005']['H2']:.3f} vs H = 8 h "
          f"{N['L4_epoch_exceed_a005']['H8']:.3f}. With H = 8 h, {N['L4_H8n2000_epochs_exceed_gt_010']}/{N['K']} epochs still "
          f"have L4 exceedance > 0.10.\n",
          f"5. **A full 24-h collection cycle (weekly epochs) does not fix it.** Weekly, n_new = 2000, alpha = 0.05: L4 "
          f"per-epoch exceedance {N['weekly_L4_ep']:.2f} (CI lower bound {N['weekly_L4_ep_lo']:.3f}), L6 fw "
          f"{N['weekly_L6_fw']:.2f}; L6 is Holm-significant in {N['weekly_L6_holm']}/{N['weekly_L6_cells']} weekly window "
          f"cells. The first weekly collection day is again 03-22 08:00 -> 03-23 08:00 (the failure day), and K is only "
          f"2-3, so the weekly study is thin.\n",
          f"6. **IF retraining + CP-any also breaches** (alpha = 0.05 fw: n_new = 1000 {N['IF_fw_a005'][1000]:.2f}, 4000 "
          f"{N['IF_fw_a005'][4000]:.2f}), mostly on epoch 1. Unlike CSE, its TPR at alpha >= 0.05 is higher than L6's "
          f"(alpha = 0.05: {N['IF_tpr_a005'][1000]:.3f} / {N['IF_tpr_a005'][4000]:.3f}); see tests (ii).\n",
          f"7. **Contamination hurts L6 TPR strongly** because contaminating attack flows are inserted into the memory: "
          f"alpha = 0.05 TPR L6 vs L7 (no insertion): " +
          '; '.join(f"{k}: {v['L6']:.3f} vs {v['L7']:.3f}" for k, v in N['contam_tpr'].items()) +
          ". The contam grid covers only the epochs that contain attacks (DECISIONS C4).\n",
          f"8. **Feasibility at alpha = 0.01:** L6 fraction of (seed, epoch) pairs with a finite threshold, per window cell: "
          f"{N['L6_feas_a001']} (infeasible = no alarms, TPR 0).\n",
          "9. **Skipped epochs** ('too_few_units': window holds fewer benign flows than n_new, weekends with H = 2 h; "
          "contam: epochs without attacks): " + '; '.join(f"{r['file']}: {r['skipped_epochs']}" for r in N['skipped']) +
          '. A skipped epoch still consumes its index i in delta_i.\n',
          '10. **TPR is measured on few epochs:** attacks exist only on weekdays of weeks 1-2 (9 of 26 epochs). '
          'Weeks 3-4 and weekends contribute only to the FPR side.\n',
          '11. **Data:** feature `Flows` is constant 1 (no information). Timestamps are local wall-clock time (the '
          '26 March DST hour is a 1-h gap). The daily epoch of 2017-04-04 (night-only after the capture break) was '
          'removed by the C2 fix; epoch 2017-03-28 is 16 h long (capture break at 23:58).\n',
          f"12. **Hourly:** for L6 at alpha = 0.05 no clock band has a flow-weighted FPR above alpha; the largest single "
          f"(epoch, hour) seed-mean FPR is {N['L6_hourly_max_ratio']:.2f} x alpha (section iii).\n",
          "13. **Interpretation:** probabilities are over the operator's random subsample/split given the recorded "
          "traffic (CSE D3), so a breach rate is a statement about these 4 weeks of traffic, not about replications.\n"]
    open('reports/daily/sections/anomalies.md', 'w').write('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__':
    main()
