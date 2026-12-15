"""Run the time-ordered, repeated-adaptation study on CSE-CIC-IDS2018 (one epoch per later capture day).

Source = day 1 (Wednesday-14-02-2018): MEMORY = N_MEM random benign flows of day 1, SOURCE-CAL = N_CAL other random
benign flows of day 1. QuantileTransformer (uniform, NaN -> -1 after the transform) fitted on MEMORY only.
Epochs = the 9 later days in calendar order. Attacks are used for TPR only, never for any choice.

Grids (each writes results/temporal/<grid>/<config>.csv, resumable: finished configs are skipped):
  main       protocol window (H in 1, 2, 4 h) and random (old protocol), n_new in 200, 500, 1000, 2000, 0% contamination
  contam     window H=2, n_new=1000, contamination 1%, 2%, 5% (attack flows in the 'benign' sample)
  split      window H=2, n_new=1000, calibration fraction 0.25 and 0.75
  retrain    Isolation Forest retrained each epoch on memory (source + accumulated INSERT) with CP-any and with the
             source-threshold rule; window H=2, n_new in 500, 2000; fewer seeds
Usage: python run_temporal.py --data data/cse_temporal --out results/temporal --grid main --seeds 50
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifelong as L  # noqa: E402

N_MEM, N_CAL = 40000, 10000
ALPHAS = (0.01, 0.05, 0.10)
GRID_H = tuple(float(x) for x in os.environ.get('GRID_H', '1,2,4').split(','))
GRID_N = tuple(int(x) for x in os.environ.get('GRID_N', '200,500,1000,2000').split(','))
H_ABL = float(os.environ.get('H_ABL', '2'))          # window length used by the contam / split / retrain grids
N_ABL = int(os.environ.get('N_ABL', '1000'))         # n_new used by the contam / split grids
N_RETRAIN = tuple(int(x) for x in os.environ.get('N_RETRAIN', '500,2000').split(','))
HOURLY_H = float(os.environ.get('HOURLY_H', '2'))    # main-grid window length for which hourly FPR is stored


def main_block(t: np.ndarray, gap_s: float):
    """[start, end] of the largest contiguous block of sorted timestamps t (blocks split at gaps > gap_s)."""
    if len(t) == 0:
        return -np.inf, np.inf
    cut = np.flatnonzero(np.diff(t) > gap_s)
    starts = np.r_[0, cut + 1]; ends = np.r_[cut, len(t) - 1]
    j = int(np.argmax(ends - starts))
    return t[starts[j]], t[ends[j]]


def load(data_dir, n_mem=N_MEM, n_cal=N_CAL, gap_hours=2.0):
    """Epoch files: CSE day names in calendar order if present, otherwise sorted file names (e00_..., e01_...).
    The first file is the SOURCE. In every later epoch only the largest contiguous block of benign timestamps
    (split at gaps > gap_hours) and the attacks inside it are kept (stray rows; cf. DECISIONS D4)."""
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{data_dir}/*.npz')}
    order = [d for d in L_DAY_ORDER if d in files] or sorted(files)
    raw = {d: np.load(files[d], allow_pickle=True) for d in order}
    src = raw[order[0]]
    rng = np.random.default_rng(0); idx = rng.permutation(len(src['Xb']))
    assert len(idx) >= n_mem + n_cal, f'source epoch has {len(idx)} benign rows < {n_mem + n_cal}'
    mem_i, cal_i = idx[:n_mem], idx[n_mem:n_mem + n_cal]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=10 ** 9, random_state=0)
    qt.fit(src['Xb'][mem_i].astype(np.float64))
    tr = lambda X: np.nan_to_num(qt.transform(X.astype(np.float64)), nan=-1.0).astype(np.float32) if len(X) else \
        np.zeros((0, src['Xb'].shape[1]), np.float32)
    X_mem, X_cal = tr(src['Xb'][mem_i]), tr(src['Xb'][cal_i])
    days, dropped = [], {}
    for d in order[1:]:
        z = raw[d]; tb = z['tb'].astype(np.float64); ta = z['ta'].astype(np.float64)
        lo, hi = main_block(tb, gap_hours * 3600)
        kb = (tb >= lo) & (tb <= hi); ka = (ta >= lo) & (ta <= hi)
        dropped[d] = dict(benign=int((~kb).sum()), attacks=int((~ka).sum()))
        days.append(L.DayData(d, tr(z['Xb'][kb]), tb[kb], tr(z['Xa'][ka]), ta[ka], z['acls'][ka].astype(str)))
    info = dict(source_day=order[0], epochs=[d.name for d in days], n_mem=len(X_mem), n_srccal=len(X_cal),
                gap_hours=gap_hours, dropped_outside_main_block=dropped,
                benign_per_epoch={d.name: len(d.tb) for d in days}, attack_per_epoch={d.name: len(d.ta) for d in days},
                span_h={d.name: float((d.tb.max() - d.tb.min()) / 3600) for d in days})
    return days, X_mem, X_cal, info


L_DAY_ORDER = ['Wednesday-14-02-2018', 'Thursday-15-02-2018', 'Friday-16-02-2018', 'Tuesday-20-02-2018',
               'Wednesday-21-02-2018', 'Thursday-22-02-2018', 'Friday-23-02-2018', 'Wednesday-28-02-2018',
               'Thursday-01-03-2018', 'Friday-02-03-2018']


def configs(grid):
    C = []
    if grid == 'main':
        for H in GRID_H:
            for n in GRID_N:
                C.append(dict(protocol='window', H_hours=H, n_new=n, contam=0.0, cal_frac=0.5, hourly=(H == HOURLY_H)))
        for n in GRID_N:
            C.append(dict(protocol='random', H_hours=0.0, n_new=n, contam=0.0, cal_frac=0.5, hourly=False))
    elif grid == 'contam':
        for c in (0.01, 0.02, 0.05):
            C.append(dict(protocol='window', H_hours=H_ABL, n_new=N_ABL, contam=c, cal_frac=0.5, hourly=False))
    elif grid == 'split':
        for f in (0.25, 0.75):
            C.append(dict(protocol='window', H_hours=H_ABL, n_new=N_ABL, contam=0.0, cal_frac=f, hourly=False))
    return C


def cname(c):
    return f"{c['protocol']}_H{c['H_hours']:g}_n{c['n_new']}_c{c['contam']:g}_f{c['cal_frac']:g}"


def run_grid(days, X_mem, X_cal, grid, out, seeds):
    od = f'{out}/{grid}'; os.makedirs(od, exist_ok=True)
    for c in configs(grid):
        f = f'{od}/{cname(c)}.csv'
        if os.path.exists(f):
            print('skip', f, flush=True); continue
        t0 = time.time(); rows, hrows = [], []
        for s in range(seeds):
            r, h = L.run_seed(days, X_mem, X_cal, s, c['n_new'], ALPHAS, 0.10, c['cal_frac'], c['protocol'],
                              c['H_hours'], c['contam'], tag='cse', hourly=c['hourly'])
            rows += r; hrows += h
        pd.DataFrame(rows).to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)
        if hrows:
            pd.DataFrame(hrows).to_csv(f.replace('.csv', '_hourly.csv'), index=False)
        print(f'{cname(c)} done in {time.time() - t0:.0f}s', flush=True)


def run_retrain(days, X_mem, X_cal, out, seeds):
    """Isolation Forest retrained per epoch on (source memory + accumulated INSERT); thresholds: CP-any on CALIB_i,
    and the source rule (empirical quantile of source-cal scores under the retrained model)."""
    from sklearn.ensemble import IsolationForest
    od = f'{out}/retrain'; os.makedirs(od, exist_ok=True)
    for n in N_RETRAIN:
        f = f'{od}/window_H{H_ABL:g}_n{n}.csv'
        if os.path.exists(f):
            print('skip', f); continue
        rows = []; K = len(days)
        for s in range(seeds):
            rng = np.random.default_rng([s, n, 99]); ins_acc = np.zeros((0, X_mem.shape[1]), np.float32)
            for i, day in enumerate(days, start=1):
                smp = L._sample(day, rng, n, 'window', H_ABL, 0.0)
                if smp is None:
                    continue
                new_b, test_b, test_a, _ = smp
                perm = rng.permutation(len(new_b)); m = len(new_b) // 2
                cal, ins = new_b[perm[:m]], new_b[perm[m:]]
                ins_acc = np.concatenate([ins_acc, day.Xb[ins]])
                t0 = time.time()
                IF = IsolationForest(n_estimators=100, random_state=s, n_jobs=4).fit(np.concatenate([X_mem, ins_acc]))
                fit_s = time.time() - t0
                sc = lambda X: -IF.score_samples(X) if len(X) else np.zeros(0)   # C7: epoch without attacks
                s_cal, s_b, s_a, s_src = sc(day.Xb[cal]), sc(day.Xb[test_b]), sc(day.Xa[test_a]), sc(X_cal)
                for a in ALPHAS:
                    for meth, (thr, feas, d_i) in {
                        'IF-retrain CP-any': (*L.cp_threshold(s_cal, a, L.delta_schedule('any', i, K, 0.1)),
                                              L.delta_schedule('any', i, K, 0.1)),
                        'IF-retrain src-thr': (L.empirical_threshold(s_src, a), True, np.nan)}.items():
                        fpr = float((s_b > thr).mean()); tpr = float((s_a > thr).mean()) if len(s_a) else np.nan
                        rows.append(dict(seed=s, epoch=i, day=day.name, status='ok', n_new=n, alpha=a, method=meth,
                                         delta_i=d_i, feasible=int(feas), thr=thr, fpr=fpr,
                                         exceed=int(fpr > a) if feas else 0, tpr=tpr, protocol='window', H_hours=H_ABL,
                                         contam=0.0, fit_seconds=fit_s))
        pd.DataFrame(rows).to_csv(f, index=False); print('retrain', n, 'done', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--grid', default='main', choices=['main', 'contam', 'split', 'retrain', 'all'])
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--n-mem', type=int, default=N_MEM); ap.add_argument('--n-cal', type=int, default=N_CAL)
    ap.add_argument('--gap-hours', type=float, default=2.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); days, X_mem, X_cal, info = load(a.data, a.n_mem, a.n_cal, a.gap_hours)
    print(json.dumps(info, indent=1), flush=True)
    json.dump(info, open(f'{a.out}/data_info.json', 'w'), indent=1)
    for d in days:
        L.prepare_day(d, X_mem)
    print(f'loaded + cached source distances in {time.time() - t0:.0f}s (device {L._DEV})', flush=True)
    grids = ['main', 'contam', 'split', 'retrain'] if a.grid == 'all' else [a.grid]
    for g in grids:
        if g == 'retrain':
            run_retrain(days, X_mem, X_cal, a.out, min(a.seeds, 20))
        else:
            run_grid(days, X_mem, X_cal, g, a.out, a.seeds)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
