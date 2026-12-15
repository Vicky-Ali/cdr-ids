"""DATA CHECK for CIDDS-001 (OpenStack). Usage:
  python src/analysis_datacheck_cidds.py --prep data/cidds_prep.npz --tables reports/tables --out reports/DATA_CHECK.md
Inputs: prep npz (+ .json), raw full counts from count_raw_cidds.py (reports/tables/raw_*.csv),
data/cidds_daily|cidds_weekly|cidds_weekly_kp/epochs.json."""
import argparse
import json
import os

import numpy as np
import pandas as pd

REPORT_T4 = pd.DataFrame({'portScan': [16, 8, 0, 0], 'pingScan': [10, 6, 0, 0], 'dos': [11, 7, 0, 0],
                          'bruteForce': [5, 7, 0, 0]}, index=['week1', 'week2', 'week3', 'week4'])


def md(df, **kw):
    return df.to_markdown(**kw) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prep', required=True); ap.add_argument('--tables', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); T = a.tables
    z = np.load(a.prep, allow_pickle=True); rep = json.load(open(a.prep + '.json'))
    R = ['# DATA CHECK: CIDDS-001, OpenStack (internal) traffic\n',
         f"Source zip: `{rep['zip']}`; members: {', '.join('`' + m.split('/')[-1] + '`' for m in rep['members'])}. "
         f"Prep: benign class 'normal' Bernoulli-sampled with p = {rep['p_benign']}; attacks (class attacker/victim) "
         f"per attackType with p = min(1, {rep['attack_cap']}/count); prep time {rep['seconds']} s; "
         f"unparseable timestamps: {rep['bad_timestamps']}.\n"]

    # a) class counts
    C = pd.read_csv(f'{T}/raw_class_per_week.csv', index_col=0)
    R += ['## a) Class counts per week (full raw files, no sampling)\n', md(C),
          f"OpenStack total: **{C.loc['all', 'total']:,} flows** (technical report: \"about 31 millions flows were "
          "captured within the OpenStack environment\"). Classes present: normal / attacker / victim only "
          "('suspicious'/'unknown' exist only in the external-server files, not used). Weeks 3-4 contain no attacks "
          "(report: \"Weeks three and four contain traffic with solely benign behaviour in the OpenStack environment\").\n"]
    Ty = pd.read_csv(f'{T}/raw_attacktype_per_week.csv')
    R += ['Attack flows per week, attackType and class (raw):\n', md(Ty, index=False)]
    I = pd.read_csv(f'{T}/raw_attack_ids_per_week.csv', index_col=0).reindex(REPORT_T4.index).fillna(0).astype(int)
    I = I[REPORT_T4.columns]
    R += ['Number of distinct attackIDs per week and type (raw) vs Table 4 of the technical report (OpenStack '
          'columns):\n', md(I.join(REPORT_T4, rsuffix='_report')),
          f"Mismatches: **{int((I != REPORT_T4).to_numpy().sum())}** (70 OpenStack attacks in the report; "
          f"{int(I.to_numpy().sum())} here).\n"]
    R += ['Kept after prep: benign {:,}; attack {:,}, per type {}. DoS and portScan are capped at about 30 000 flows; '
          'pingScan ({:,}) and bruteForce ({:,}) are kept in full. Attacks serve only for TPR and as contamination.\n'.format(
              rep['benign_kept'], rep['attack_kept'], rep['attack_kept_per_class'],
              rep['attack_counts']['pingScan'], rep['attack_counts']['bruteForce'])]

    # b) per day / per hour (raw full counts)
    Hr = pd.read_csv(f'{T}/raw_flows_per_hour.csv'); Hr['ts'] = pd.to_datetime(Hr.h + ':00')
    Hr['date'] = Hr.ts.dt.date; Hr['hour'] = Hr.ts.dt.hour; Hr['dow'] = Hr.ts.dt.day_name().str[:3]
    Hr['weekend'] = Hr.ts.dt.dayofweek >= 5; Hr['attack'] = Hr.attacker + Hr.victim
    D = Hr.groupby(['date', 'dow']).agg(normal=('normal', 'sum'), attack=('attack', 'sum'),
                                        hours_present=('hour', 'nunique')).reset_index()
    tb = z['tb']; days_s = pd.to_datetime(tb, unit='s').normalize()
    D['benign_kept'] = D.date.map(pd.Series(days_s).value_counts().rename(lambda x: x.date())).fillna(0).astype(int)
    D.to_csv(f'{T}/datacheck_per_day.csv', index=False)
    R += ['## b) Time profile\n', '### Flows per calendar day (raw normal / attack flows; benign rows kept by prep; '
          'hours with at least one flow)\n', md(D, index=False)]
    prof = Hr.groupby(['weekend', 'hour']).normal.mean().unstack('weekend').rename(columns={False: 'weekday', True: 'weekend'})
    prof['weekend/weekday'] = prof.weekend / prof.weekday; prof.to_csv(f'{T}/datacheck_hour_profile.csv')
    R += ['### Mean raw normal flows per clock hour, weekdays vs weekends (over the captured days)\n',
          md(prof, floatfmt=('.0f', '.0f', '.0f', '.3f')),
          'Working hours ({:.0f} flows/h on weekdays 08-17) vs night ({:.0f} flows/h, 00-05); weekend/weekday ratio over '
          'the whole day {:.2f}.\n'.format(prof.weekday.loc[8:17].mean(), prof.weekday.loc[0:5].mean(),
                                           prof.weekend.sum() / prof.weekday.sum())]
    d = np.diff(tb); idx = np.flatnonzero(d > 2 * 3600)
    G = pd.DataFrame([dict(from_=pd.to_datetime(tb[j], unit='s'), to=pd.to_datetime(tb[j + 1], unit='s'),
                           hours=d[j] / 3600) for j in idx])
    idx1 = np.flatnonzero((d > 1800) & (d <= 2 * 3600))
    G1 = pd.DataFrame([dict(from_=pd.to_datetime(tb[j], unit='s'), to=pd.to_datetime(tb[j + 1], unit='s'),
                            hours=d[j] / 3600) for j in idx1])
    R += ['### Gaps between consecutive kept benign flows\n', 'Gaps > 2 h:\n', md(G, index=False, floatfmt='.2f'),
          'Gaps between 0.5 h and 2 h:\n', md(G1, index=False, floatfmt='.2f') if len(G1) else 'none\n',
          'The 22 March gap is the OpenStack network failure 11:00-14:00 (report); the 26 March gap is the '
          'daylight-saving hour 02:00-03:00 (timestamps are local wall-clock time; naive arithmetic therefore sees one '
          'missing hour, no overlap). The 7-day gap 03-29 .. 04-04 is the break between week 2 and week 3 of the '
          'capture. Runs use --gap-hours 4, so the 3-h failure gap does not split the 22 March epoch.\n']
    ta = z['ta']; ac = z['acls'].astype(str)
    A = pd.crosstab(pd.to_datetime(ta, unit='s').date, ac); A.index.name = 'date'
    A.to_csv(f'{T}/datacheck_attacks_per_day.csv')
    R += ['### Attack flows per day and type (kept sample)\n', md(A),
          'Attacks only on weekdays of weeks 1-2 (none on 03-22, the failure day). Weekend days and weeks 3-4 have no '
          'attacks, so TPR is undefined there (DECISIONS C4).\n']

    # c) NaN / features
    F = [str(f) for f in z['features']]
    nanb = np.isnan(z['Xb']).mean(0); nana = np.isnan(z['Xa']).mean(0)
    N = pd.DataFrame(dict(feature=F, nan_benign=nanb, nan_attack=nana, mean_benign=np.nanmean(z['Xb'], 0),
                          frac_nonzero_benign=(np.nan_to_num(z['Xb']) != 0).mean(0)))
    N.to_csv(f'{T}/datacheck_features.csv', index=False)
    R += ['## c) The {} features and NaN fractions\n'.format(len(F)), md(N, index=False, floatfmt='.4g'),
          'Ports and IP addresses are not features. `bytes_per_packet` is NaN only when Packets = 0. '
          '`Flows` is constant 1 in every record (mean 1, no information; kept as pre-specified, it is constant for the '
          'QuantileTransformer). `proto_GRE`, `proto_other`, `flag_U` are always 0 in benign traffic. No NaN anywhere. '
          'NaN -> -1 after the QuantileTransformer would apply as for CSE.\n']

    # epochs
    for name in ('cidds_daily', 'cidds_weekly', 'cidds_weekly_kp'):
        f = f'data/{name}/epochs.json'
        if not os.path.exists(f):
            continue
        E = json.load(open(f)); df = pd.DataFrame(E['epochs'])
        df['dow'] = pd.to_datetime(df.start).dt.day_name().str[:3]
        df['classes'] = df.classes.astype(str)
        cols = [c for c in ('k', 'start', 'dow', 'benign', 'attacks', 'classes', 'file', 'skipped') if c in df]
        n_used = int(df.file.notna().sum()) if 'file' in df else 0
        R += [f'## Epochs: `data/{name}` (epoch length {E["epoch_hours"]:g} h, start {E["start_hour"]:g}:00)\n',
              md(df[cols].fillna(''), index=False),
              f'Files: {n_used} = SOURCE (e00) + K = {n_used - 1} adapted epochs.\n']
    R += ['Source epoch e00 (daily: 2017-03-15 08:00 - 03-16 08:00) has >= 50 000 benign rows, so the default '
          'N_MEM = 40 000 / N_CAL = 10 000 is used for all runs.\n']
    open(a.out, 'w').write('\n'.join(R)); print('\n'.join(R)[:3000])


if __name__ == '__main__':
    main()
