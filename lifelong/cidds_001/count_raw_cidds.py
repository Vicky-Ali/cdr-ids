"""Full (unsampled) counts from the CIDDS-001 OpenStack week CSVs, for the data check.
Reads only Date first seen (hour prefix), class, attackType, attackID. Outputs reports/tables/raw_*.csv.
Usage: python count_raw_cidds.py --zip <CIDDS-001.zip> --out reports/tables
"""
import argparse, re, zipfile
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--zip', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
zf = zipfile.ZipFile(a.zip)
members = sorted(m for m in zf.namelist() if re.search(r'(openstack|internal).*week\d.*\.csv$', m, re.I))
cls, typ, ids, hour = [], [], [], []
for m in members:
    wk = re.search(r'week\d', m).group(0)
    with zf.open(m) as fh:
        for ch in pd.read_csv(fh, usecols=['Date first seen', 'class', 'attackType', 'attackID'], dtype=str,
                              chunksize=4_000_000, skipinitialspace=True):
            ch['class'] = ch['class'].str.strip().str.lower(); ch['attackType'] = ch['attackType'].str.strip()
            ch['h'] = ch['Date first seen'].str.strip().str[:13]
            cls.append(ch.groupby('class').size().rename('n').reset_index().assign(week=wk))
            at = ch[ch['class'].isin(['attacker', 'victim'])]
            typ.append(at.groupby(['class', 'attackType']).size().rename('n').reset_index().assign(week=wk))
            ids.append(at[['attackType', 'attackID']].drop_duplicates().assign(week=wk))
            hour.append(ch.groupby(['h', 'class']).size().rename('n').reset_index().assign(week=wk))
    print(m, 'done', flush=True)
C = pd.concat(cls).groupby(['week', 'class'])['n'].sum().unstack(fill_value=0)
C['total'] = C.sum(1); C.loc['all'] = C.sum(0); C.to_csv(f'{a.out}/raw_class_per_week.csv')
T = pd.concat(typ).groupby(['week', 'class', 'attackType'])['n'].sum().unstack(['class'], fill_value=0)
T.to_csv(f'{a.out}/raw_attacktype_per_week.csv')
I = pd.concat(ids).drop_duplicates().groupby(['week', 'attackType']).size().unstack(fill_value=0)
I.to_csv(f'{a.out}/raw_attack_ids_per_week.csv')
Hh = pd.concat(hour).groupby(['h', 'class'])['n'].sum().unstack(fill_value=0)
Hh.to_csv(f'{a.out}/raw_flows_per_hour.csv')
print(C.to_string()); print(T.to_string()); print(I.to_string())
