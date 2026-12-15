"""Cut a time-ordered prep file (Xb, tb, Xa, ta, acls, features) into fixed-length epochs.

Epoch k covers [T0 + k*E, T0 + (k+1)*E), where T0 = first benign timestamp floored to the day plus --start-hour.
Rows before T0 are dropped. Epoch 0 is the SOURCE. Epochs with fewer than --min-benign benign rows are skipped
(and listed). Files are named e<kk>_<start>.npz so that sorted() gives time order.
Usage: python make_epochs.py --in data/cidds_prep.npz --out data/cidds_daily --epoch-hours 24 --start-hour 8
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epoch-hours', type=float, default=24.0); ap.add_argument('--start-hour', type=float, default=8.0)
    ap.add_argument('--min-benign', type=int, default=5000)
    ap.add_argument('--min-benign-source', type=int, default=60000)
    ap.add_argument('--keep-partial', action='store_true', help='keep a last epoch that ends after the data')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    z = np.load(a.inp, allow_pickle=True)
    tb, ta = z['tb'], z['ta']
    day0 = pd.Timestamp(pd.to_datetime(tb.min(), unit='s').date())
    T0 = (day0 - pd.Timestamp('1970-01-01')).total_seconds() + a.start_hour * 3600
    if T0 > tb.min() + a.epoch_hours * 3600:
        T0 -= 86400
    E = a.epoch_hours * 3600
    kb = np.floor((tb - T0) / E).astype(int); ka = np.floor((ta - T0) / E).astype(int)
    info, k_out = [], 0
    for k in range(0, int(kb.max()) + 1):
        sb, sa = kb == k, ka == k
        need = a.min_benign_source if k_out == 0 else a.min_benign
        start = pd.to_datetime(T0 + k * E, unit='s')
        row = dict(k=k, start=str(start), benign=int(sb.sum()), attacks=int(sa.sum()),
                   classes=pd.Series(z['acls'][sa]).value_counts().to_dict())
        if T0 + (k + 1) * E > tb.max() + 3600 and not a.keep_partial:
            row['skipped'] = 'partial (data end before epoch end)'; info.append(row); continue
        if sb.any() and tb[sb].min() > T0 + k * E + 3600:     # C2: epoch starts inside a data gap (symmetric rule)
            row['skipped'] = 'partial (data start after epoch start)'; info.append(row); continue
        if sb.sum() < need:
            row['skipped'] = f'benign < {need}'; info.append(row); continue
        name = f"e{k_out:02d}_{start.strftime('%Y-%m-%dT%H')}"
        np.savez(f'{a.out}/{name}.npz', Xb=z['Xb'][sb], tb=tb[sb], Xa=z['Xa'][sa], ta=ta[sa], acls=z['acls'][sa],
                 features=z['features'])
        row['file'] = name; info.append(row); k_out += 1
    json.dump(dict(epoch_hours=a.epoch_hours, start_hour=a.start_hour, epochs=info), open(f'{a.out}/epochs.json', 'w'),
              indent=1)
    print(pd.DataFrame(info).to_string(index=False))


if __name__ == '__main__':
    main()
