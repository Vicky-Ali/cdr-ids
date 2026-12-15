"""Time-ordered CSE-CIC-IDS2018 (corrected release, Liu et al. 2022) -> one .npz per capture day, timestamps kept.

Reads the daily CSVs directly from CSECICIDS2018_improved.zip in chunks (no 36 GB extraction).
Per day it keeps:
  * BENIGN flows: a Bernoulli sample with probability P_BENIGN (seeded), in time order;
  * attack flows: per class, Bernoulli with probability min(1, ATTACK_CAP / count of that class that day)
    (counts are taken from a quick first pass over the label column only);
  * 'attempted' flows are dropped (as in the paper's earlier preparation).
Features: the 81 features of the paper (names in features_cse2018.txt, one per line) if that file is readable, otherwise
every numeric column except identifiers. Raw values are stored (float32, inf -> NaN); the quantile transform is
fitted later, on the source memory only.

Usage:
  python prep_cse_temporal.py --zip <path>/CSECICIDS2018_improved.zip \
      --out data/cse_temporal [--p-benign 0.05] [--attack-cap 30000] [--features-from features_cse2018.txt]
Outputs: <out>/<day>.npz (Xb, tb, Xa, ta, acls, features), <out>/prep_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import zipfile
import zlib

import numpy as np
import pandas as pd

ID_LIKE = {'id', 'flow id', 'src ip', 'dst ip', 'src port', 'dst port', 'timestamp', 'label', 'attempted category',
           'source ip', 'destination ip', 'source port', 'destination port'}
DAY_ORDER = ['Wednesday-14-02-2018', 'Thursday-15-02-2018', 'Friday-16-02-2018', 'Tuesday-20-02-2018',
             'Wednesday-21-02-2018', 'Thursday-22-02-2018', 'Friday-23-02-2018', 'Wednesday-28-02-2018',
             'Thursday-01-03-2018', 'Friday-02-03-2018']


def norm(c: str) -> str:
    return re.sub(r'\s+', ' ', str(c).strip().lower())


def day_of(member: str):
    for d in DAY_ORDER:
        if d.lower() in member.lower():
            return d
    return None


def parse_ts(s: pd.Series, day: str) -> np.ndarray:
    """Timestamps -> float seconds since epoch. Tries day-first and month-first; keeps the one whose date matches
    the capture day in the file name (dd-mm-yyyy)."""
    dd, mm, yy = day.split('-')[1:]
    best, best_ok = None, -1.0
    for dayfirst in (True, False):
        t = pd.to_datetime(s, errors='coerce', dayfirst=dayfirst, format='mixed')
        ok = ((t.dt.day == int(dd)) & (t.dt.month == int(mm))).mean()
        if ok > best_ok:
            best, best_ok = t, ok
    if best_ok < 0.5:   # capture can pass midnight / time zone offsets: accept and report
        print(f'  WARNING {day}: only {best_ok:.2f} of timestamps fall on the file date', flush=True)
    sec = (best - pd.Timestamp('1970-01-01')).dt.total_seconds()      # unit-safe (ns or us datetimes)
    return sec.to_numpy(np.float64), float(best_ok)


def read_features(path):
    if not path:
        return None
    try:
        if path.endswith('.txt'):                       # one feature name per line
            names = [ln.strip() for ln in open(path) if ln.strip() and not ln.startswith('#')]
            return names or None
        z = np.load(path, allow_pickle=True)            # or an .npz with a 'features' array
        return [str(f) for f in z['features']]
    except Exception as e:  # noqa: BLE001
        print('  could not read feature list from', path, ':', e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--p-benign', type=float, default=0.05)
    ap.add_argument('--attack-cap', type=int, default=30000)
    ap.add_argument('--chunksize', type=int, default=500_000)
    ap.add_argument('--features-from', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'features_cse2018.txt'))
    ap.add_argument('--max-rows', type=int, default=0, help='debug: stop each day after this many rows')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zf = zipfile.ZipFile(a.zip)
    members = {day_of(m): m for m in zf.namelist() if m.lower().endswith('.csv') and day_of(m)}
    print('days found:', sorted(members, key=DAY_ORDER.index), flush=True)
    feats_wanted = read_features(a.features_from)
    report = dict(zip=a.zip, p_benign=a.p_benign, attack_cap=a.attack_cap, days={})
    for day in [d for d in DAY_ORDER if d in members]:
        out_f = f'{a.out}/{day}.npz'
        if os.path.exists(out_f):
            print('skip (exists)', day); report['days'][day] = json.load(open(out_f + '.json')); continue
        t0 = time.time(); m = members[day]
        # pass 1: label counts only (cheap column)
        with zf.open(m) as fh:
            head = pd.read_csv(fh, nrows=5)
        cols = list(head.columns); ncol = {norm(c): c for c in cols}
        lab_c, ts_c = ncol.get('label'), ncol.get('timestamp')
        assert lab_c and ts_c, f'label/timestamp column not found in {m}: {cols}'
        if feats_wanted:
            missing = [f for f in feats_wanted if norm(f) not in ncol]
            feat_cols = [ncol[norm(f)] for f in feats_wanted if norm(f) in ncol]
            if missing:
                print(f'  {len(missing)} paper features missing in CSV (dropped):', missing[:10])
        else:
            feat_cols = [c for c in cols if norm(c) not in ID_LIKE and pd.api.types.is_numeric_dtype(head[c])]
        counts = {}
        with zf.open(m) as fh:
            for ch in pd.read_csv(fh, usecols=[lab_c], chunksize=2_000_000, nrows=a.max_rows or None):
                for k, v in ch[lab_c].astype(str).value_counts().items():
                    counts[k] = counts.get(k, 0) + int(v)
        p_att = {k: min(1.0, a.attack_cap / v) for k, v in counts.items()}
        rng = np.random.default_rng([zlib.crc32(day.encode()), 2027])
        B, A = [], []
        with zf.open(m) as fh:
            for ch in pd.read_csv(fh, usecols=feat_cols + [lab_c, ts_c], chunksize=a.chunksize, low_memory=False,
                                  nrows=a.max_rows or None):
                lab = ch[lab_c].astype(str)
                att_try = lab.str.contains('attempted', case=False)
                ben = lab.str.upper().eq('BENIGN') & ~att_try
                u = rng.random(len(ch))
                keep_b = ben & (u < a.p_benign)
                pa = lab.map(p_att).fillna(0).to_numpy()
                keep_a = (~ben) & (~att_try) & (u < pa)
                if keep_b.any():
                    B.append(ch.loc[keep_b, feat_cols + [ts_c]])
                if keep_a.any():
                    A.append(ch.loc[keep_a, feat_cols + [ts_c, lab_c]])
        Bd = pd.concat(B, ignore_index=True) if B else pd.DataFrame(columns=feat_cols + [ts_c])
        Ad = pd.concat(A, ignore_index=True) if A else pd.DataFrame(columns=feat_cols + [ts_c, lab_c])
        tb, ok_b = parse_ts(Bd[ts_c], day); ta, ok_a = parse_ts(Ad[ts_c], day) if len(Ad) else (np.zeros(0), 1.0)
        def X(df):
            v = np.array(df[feat_cols].apply(pd.to_numeric, errors='coerce').to_numpy(np.float64), copy=True)
            v[~np.isfinite(v)] = np.nan
            return v.astype(np.float32)
        ob, oa = np.argsort(tb, kind='stable'), np.argsort(ta, kind='stable')
        Xb, Xa = X(Bd)[ob], X(Ad)[oa]; tb, ta = tb[ob], ta[oa]
        acls = Ad[lab_c].astype(str).to_numpy()[oa] if len(Ad) else np.zeros(0, str)
        good_b, good_a = np.isfinite(tb), np.isfinite(ta)
        np.savez(out_f, Xb=Xb[good_b], tb=tb[good_b], Xa=Xa[good_a], ta=ta[good_a], acls=acls[good_a],
                 features=np.array(feat_cols))
        info = dict(member=m, label_counts=counts, benign_kept=int(good_b.sum()), attack_kept=int(good_a.sum()),
                    attack_kept_per_class={k: int(v) for k, v in pd.Series(acls[good_a]).value_counts().items()},
                    n_features=len(feat_cols), ts_on_file_date_benign=ok_b, ts_on_file_date_attack=ok_a,
                    benign_time_span_h=float((tb[good_b].max() - tb[good_b].min()) / 3600) if good_b.any() else 0,
                    benign_first=str(pd.to_datetime(tb[good_b].min(), unit='s')) if good_b.any() else '',
                    benign_last=str(pd.to_datetime(tb[good_b].max(), unit='s')) if good_b.any() else '',
                    seconds=round(time.time() - t0))
        json.dump(info, open(out_f + '.json', 'w'), indent=1); report['days'][day] = info
        print(day, json.dumps({k: info[k] for k in ('benign_kept', 'attack_kept', 'benign_time_span_h', 'seconds')}),
              flush=True)
    json.dump(report, open(f'{a.out}/prep_report.json', 'w'), indent=1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
