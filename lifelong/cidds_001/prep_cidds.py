"""CIDDS-001 (OpenStack private-cloud traffic, Ring et al. 2017) -> one time-ordered .npz, timestamps kept.

Reads the OpenStack ("internal") week CSVs directly from CIDDS-001.zip in chunks (no extraction).
  * benign  = class 'normal'                -> Bernoulli sample with probability P_BENIGN (seeded)
  * attack  = class 'attacker' or 'victim'  -> per attackType, Bernoulli with min(1, ATTACK_CAP / count)
  * other classes ('suspicious', 'unknown': external server only) are dropped
Features (NetFlow; ports and IP addresses are NOT used, as in the paper):
  Duration, Packets, Bytes, Flows, Tos, bytes_per_packet, proto one-hot (TCP, UDP, ICMP, IGMP, GRE, other),
  TCP flag bits (U, A, P, R, S, F).
Bytes values such as '1.2 M' are expanded (K, M, G).
Usage:
  python prep_cidds.py --zip <CIDDS-001.zip> --out data/cidds_prep.npz [--p-benign 0.1] [--attack-cap 30000]
Outputs: <out> (Xb, tb, Xa, ta, acls, features) and <out>.json (counts, per-day benign counts, time span).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
import zlib

import numpy as np
import pandas as pd

PROTOS = ['TCP', 'UDP', 'ICMP', 'IGMP', 'GRE']
FLAGS = ['U', 'A', 'P', 'R', 'S', 'F']
FEATURES = (['Duration', 'Packets', 'Bytes', 'Flows', 'Tos', 'bytes_per_packet'] + [f'proto_{p}' for p in PROTOS] +
            ['proto_other'] + [f'flag_{f}' for f in FLAGS])


def norm(c):
    return re.sub(r'[^a-z]', '', str(c).lower())


# canonical name -> accepted normalised header spellings
COLS = {'date': ['datefirstseen'], 'duration': ['duration'], 'proto': ['proto'], 'packets': ['packets'],
        'bytes': ['bytes'], 'flows': ['flows'], 'flags': ['flags'], 'tos': ['tos'], 'class': ['class'],
        'attacktype': ['attacktype']}


def parse_bytes(s: pd.Series) -> np.ndarray:
    s = s.astype(str).str.strip()
    mult = np.ones(len(s))
    for suf, m in (('K', 1e3), ('M', 1e6), ('G', 1e9)):
        hit = s.str.upper().str.endswith(suf).to_numpy()
        mult[hit] = m
    num = pd.to_numeric(s.str.replace(r'[KMGkmg]\s*$', '', regex=True).str.strip(), errors='coerce').to_numpy(np.float64)
    return num * mult


def features(df: pd.DataFrame, c: dict) -> np.ndarray:
    n = len(df)
    dur = pd.to_numeric(df[c['duration']], errors='coerce').to_numpy(np.float64)
    pk = pd.to_numeric(df[c['packets']], errors='coerce').to_numpy(np.float64)
    by = parse_bytes(df[c['bytes']])
    fl = pd.to_numeric(df[c['flows']], errors='coerce').to_numpy(np.float64) if c.get('flows') else np.ones(n)
    tos = pd.to_numeric(df[c['tos']], errors='coerce').to_numpy(np.float64) if c.get('tos') else np.zeros(n)
    bpp = np.where(pk > 0, by / np.maximum(pk, 1), np.nan)
    pr = df[c['proto']].astype(str).str.strip().str.upper()
    P = np.stack([(pr == p).to_numpy(np.float64) for p in PROTOS], 1)
    other = (P.sum(1) == 0).astype(np.float64)[:, None]
    fg = df[c['flags']].astype(str).str.upper()
    F = np.stack([fg.str.contains(f, regex=False).to_numpy(np.float64) for f in FLAGS], 1)
    X = np.column_stack([dur, pk, by, fl, tos, bpp, P, other, F])
    X[~np.isfinite(X)] = np.nan
    return X.astype(np.float32)


def to_seconds(s: pd.Series) -> np.ndarray:
    t = pd.to_datetime(s.astype(str).str.strip(), errors='coerce', format='mixed')
    return (t - pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--p-benign', type=float, default=0.10)
    ap.add_argument('--attack-cap', type=int, default=30000)
    ap.add_argument('--chunksize', type=int, default=1_000_000)
    ap.add_argument('--member-regex', default=r'(openstack|internal).*week\d.*\.csv$')
    a = ap.parse_args(); t0 = time.time()
    zf = zipfile.ZipFile(a.zip)
    members = sorted(m for m in zf.namelist() if re.search(a.member_regex, m, re.I))
    assert members, f'no OpenStack week CSVs matched {a.member_regex}; members: {zf.namelist()[:40]}'
    print('members:', members, flush=True)
    rep = dict(zip=a.zip, members=members, p_benign=a.p_benign, attack_cap=a.attack_cap, class_counts={},
               attack_counts={}, columns={})
    # pass 1: class / attackType counts
    for m in members:
        with zf.open(m) as fh:
            head = pd.read_csv(fh, nrows=3, skipinitialspace=True)
        nmap = {norm(h): h for h in head.columns}
        c = {k: next((nmap[v] for v in vs if v in nmap), None) for k, vs in COLS.items()}
        missing = [k for k in ('date', 'duration', 'proto', 'packets', 'bytes', 'flags', 'class') if c[k] is None]
        assert not missing, f'{m}: columns {missing} not found in header {list(head.columns)}'
        rep['columns'][m] = c
        use = [c['class']] + ([c['attacktype']] if c['attacktype'] else [])
        with zf.open(m) as fh:
            for ch in pd.read_csv(fh, usecols=use, chunksize=4_000_000, skipinitialspace=True, dtype=str):
                cl = ch[c['class']].str.strip().str.lower()
                for k, v in cl.value_counts().items():
                    rep['class_counts'][k] = rep['class_counts'].get(k, 0) + int(v)
                if c['attacktype']:
                    at = ch.loc[cl.isin(['attacker', 'victim']), c['attacktype']].str.strip()
                    for k, v in at.value_counts().items():
                        rep['attack_counts'][k] = rep['attack_counts'].get(k, 0) + int(v)
    p_att = {k: min(1.0, a.attack_cap / v) for k, v in rep['attack_counts'].items()}
    print('class counts:', rep['class_counts'], '| attack counts:', rep['attack_counts'], flush=True)
    rng = np.random.default_rng([zlib.crc32(b'cidds'), 2027])
    Xb, tb, Xa, ta, ac = [], [], [], [], []
    for m in members:
        c = rep['columns'][m]
        use = [v for v in c.values() if v]
        with zf.open(m) as fh:
            for ch in pd.read_csv(fh, usecols=use, chunksize=a.chunksize, skipinitialspace=True, dtype=str):
                cl = ch[c['class']].str.strip().str.lower()
                u = rng.random(len(ch))
                kb = (cl == 'normal').to_numpy() & (u < a.p_benign)
                atk = cl.isin(['attacker', 'victim']).to_numpy()
                at = ch[c['attacktype']].str.strip() if c['attacktype'] else pd.Series(['attack'] * len(ch), index=ch.index)
                ka = atk & (u < at.map(p_att).fillna(1.0).to_numpy())
                if kb.any():
                    d = ch[kb]; Xb.append(features(d, c)); tb.append(to_seconds(d[c['date']]))
                if ka.any():
                    d = ch[ka]; Xa.append(features(d, c)); ta.append(to_seconds(d[c['date']]))
                    ac.append(at[ka].to_numpy().astype(str))
        print(m, 'read', round(time.time() - t0), 's', flush=True)
    cat = lambda L, w: np.concatenate(L) if L else np.zeros((0, w) if w else 0, np.float32)
    Xb, tb, Xa, ta = cat(Xb, len(FEATURES)), cat(tb, 0), cat(Xa, len(FEATURES)), cat(ta, 0)
    ac = np.concatenate(ac) if ac else np.zeros(0, str)
    gb, ga = np.isfinite(tb), np.isfinite(ta)
    Xb, tb, Xa, ta, ac = Xb[gb], tb[gb], Xa[ga], ta[ga], ac[ga]
    ob, oa = np.argsort(tb, kind='stable'), np.argsort(ta, kind='stable')
    Xb, tb, Xa, ta, ac = Xb[ob], tb[ob], Xa[oa], ta[oa], ac[oa]
    np.savez(a.out, Xb=Xb, tb=tb, Xa=Xa, ta=ta, acls=ac, features=np.array(FEATURES))
    day = lambda t: pd.to_datetime(t, unit='s').strftime('%Y-%m-%d %a')
    rep.update(benign_kept=len(tb), attack_kept=len(ta), bad_timestamps=int((~gb).sum() + (~ga).sum()),
               first=str(pd.to_datetime(tb.min(), unit='s')) if len(tb) else '',
               last=str(pd.to_datetime(tb.max(), unit='s')) if len(tb) else '',
               benign_per_day=pd.Series(day(tb)).value_counts().sort_index().to_dict() if len(tb) else {},
               attack_per_day=pd.Series(day(ta)).value_counts().sort_index().to_dict() if len(ta) else {},
               attack_kept_per_class=pd.Series(ac).value_counts().to_dict(), seconds=round(time.time() - t0))
    json.dump(rep, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps({k: rep[k] for k in ('benign_kept', 'attack_kept', 'first', 'last', 'seconds')}), flush=True)


if __name__ == '__main__':
    main()
