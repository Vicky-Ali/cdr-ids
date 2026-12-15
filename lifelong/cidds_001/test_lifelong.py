"""Checks of lifelong.py on synthetic data (no GPU needed). Run: python -m pytest -q src/test_lifelong.py"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import lifelong as L  # noqa: E402


def test_schedules_sum_to_delta():
    d = 0.1
    assert abs(sum(L.delta_schedule('K', i, 9, d) for i in range(1, 10)) - d) < 1e-12
    assert sum(L.delta_schedule('any', i, 9, d) for i in range(1, 10_000)) <= d + 1e-12
    assert L.delta_schedule('const', 5, 9, d) == d


def test_cp_matches_closed_form():
    assert L.m_min(0.05, 0.1) == 45 and L.m_min(0.01, 0.1) == 230
    for m in (45, 100, 500):
        j = L.cp_rank(m, 0.05, 0.1)
        tail = lambda jj: sum(math.comb(m, i) * 0.95 ** i * 0.05 ** (m - i) for i in range(jj, m + 1))
        assert tail(j) <= 0.1 + 1e-12 and (j == 1 or tail(j - 1) > 0.1)


def test_topk_numpy_matches_bruteforce():
    rng = np.random.default_rng(0); Q = rng.normal(size=(50, 4)).astype(np.float32); M = rng.normal(size=(300, 4)).astype(np.float32)
    D = L.topk_dist(Q, M, 10)
    ref = np.sort(np.sqrt(((Q[:, None] - M[None]) ** 2).sum(-1)), axis=1)[:, :10]
    assert np.allclose(D, ref, atol=1e-4)
    E = rng.normal(size=(20, 4)).astype(np.float32)
    k = L.merged_kth(D, Q, E)
    ref2 = np.sort(np.sqrt(((Q[:, None] - np.r_[M, E][None]) ** 2).sum(-1)), axis=1)[:, 9]
    assert np.allclose(k, ref2, atol=1e-4)


def make_days(K=6, n_b=4000, n_a=400, shift=0.35, seed=0, stationary=True):
    """Each day: benign ~ N(mu_d, 1), drifting mean; attacks ~ N(mu_d + 3, 1). Timestamps over 10 hours."""
    rng = np.random.default_rng(seed); d = 3; days = []
    for i in range(K):
        mu = shift * (i + 1)
        tb = np.sort(rng.uniform(0, 36000, n_b)); ta = np.sort(rng.uniform(0, 36000, n_a))
        drift = 0 if stationary else (tb / 36000 * 0.8)[:, None]       # within-day drift breaks exchangeability
        Xb = (rng.normal(mu, 1, (n_b, d)) + drift).astype(np.float32)
        Xa = rng.normal(mu + 3, 1, (n_a, d)).astype(np.float32)
        days.append(L.DayData(f'day{i + 1}', Xb, tb, Xa, ta, np.array(['att'] * n_a)))
    X_mem = rng.normal(0, 1, (3000, d)).astype(np.float32); X_cal = rng.normal(0, 1, (1000, d)).astype(np.float32)
    for day in days:
        L.prepare_day(day, X_mem)
    return days, X_mem, X_cal


def run(days, X_mem, X_cal, seeds=60, **kw):
    rows = []
    for s in range(seeds):
        r, _ = L.run_seed(days, X_mem, X_cal, s, alphas=(0.05,), **kw); rows += r
    return L.summarize(pd.DataFrame(rows)).set_index('method')


def test_lifelong_guarantee_when_exchangeable():
    days, X_mem, X_cal = make_days(stationary=True)
    S = run(days, X_mem, X_cal, n_new=600, protocol='window', H_hours=2.0)
    print(S[['exceed_epoch', 'exceed_fw', 'tpr_mean', 'feasible']])
    assert S.loc['L0 frozen', 'exceed_fw'] == 1.0                    # drift breaks the source budget
    assert S.loc['L6 CP-any', 'exceed_fw'] <= 0.10 + 0.12             # lifelong guarantee (+ MC noise, 60 seeds)
    assert S.loc['L5 CP-K', 'exceed_fw'] <= 0.10 + 0.12
    assert S.loc['L4 CP-const', 'exceed_fw'] >= S.loc['L6 CP-any', 'exceed_fw']
    assert S.loc['L2 emp', 'exceed_fw'] > 0.5                         # no guarantee: fails family-wise


def test_contamination_and_random_protocol_run():
    days, X_mem, X_cal = make_days(K=3, stationary=False)
    S = run(days, X_mem, X_cal, seeds=5, n_new=400, protocol='random', contam=0.02)
    assert set(L.METHODS) <= set(S.index)
    r, h = L.run_seed(days, X_mem, X_cal, 0, n_new=400, alphas=(0.05,), hourly=True)
    assert len(h) > 0 and all(row['status'] == 'ok' for row in r)


def test_main_block_drops_stray_timestamps():
    """D4 rule (ported from the CSE test to this file's main_block API): stray rows before a long gap are dropped."""
    import run_temporal as RT
    rng = np.random.default_rng(0)
    stray = np.sort(rng.uniform(0, 86000, 100))
    main = np.sort(rng.uniform(172800, 172800 + 11 * 3600, 5000))
    t = np.concatenate([stray, main])
    lo, hi = RT.main_block(t, 4 * 3600)
    assert lo == main.min() and hi == main.max()
    t2 = np.sort(np.r_[rng.uniform(0, 11 * 3600, 3000), rng.uniform(14 * 3600, 24 * 3600, 3000)])  # 3-h outage
    lo2, hi2 = RT.main_block(t2, 4 * 3600)
    assert lo2 == t2.min() and hi2 == t2.max()                    # gap 3 h < 4 h: the whole day is kept


def test_make_epochs_skips_epoch_starting_in_data_gap():
    """C2: a calendar epoch that starts inside a multi-day data gap (data resume hours later) is partial, like an
    epoch that ends after the data; it must be skipped, not kept with only its last hours (CIDDS-001 04-04 08:00)."""
    import json, subprocess, tempfile
    rng = np.random.default_rng(0); d = tempfile.mkdtemp()
    day = 86400.0; base = 1489536000.0                                    # 2017-03-15 00:00 UTC-naive
    tb = np.sort(np.r_[rng.uniform(base, base + 3 * day, 30000),          # days 0-2
                       rng.uniform(base + 6 * day, base + 9 * day, 30000)])  # gap, data resume at day 6 00:00
    np.savez(f'{d}/p.npz', Xb=rng.normal(size=(len(tb), 2)).astype(np.float32), tb=tb,
             Xa=np.zeros((0, 2), np.float32), ta=np.zeros(0), acls=np.zeros(0, str), features=np.array(['a', 'b']))
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'make_epochs.py'),
                    '--in', f'{d}/p.npz', '--out', f'{d}/ep', '--epoch-hours', '24', '--start-hour', '8',
                    '--min-benign', '100', '--min-benign-source', '100'], check=True, capture_output=True)
    E = json.load(open(f'{d}/ep/epochs.json'))['epochs']
    kept = [e for e in E if 'file' in e]
    for e in kept:
        z = np.load(f"{d}/ep/{e['file']}.npz")
        start = (pd.Timestamp(e['start']) - pd.Timestamp('1970-01-01')).total_seconds()
        assert z['tb'].min() <= start + 3600, e                            # data cover the start of every epoch
    assert any('start' in str(e.get('skipped', '')) for e in E)


def test_retrain_handles_epoch_without_attacks():
    """C7: CIDDS-001 epochs without attack flows (weeks 3-4, weekends) must not crash the IF-retrain baseline;
    TPR is NaN there, FPR is still computed."""
    import tempfile
    import run_temporal as RT
    days, X_mem, X_cal = make_days(K=3, n_b=1500, n_a=100)
    d = days[1]; days[1] = L.DayData(d.name, d.Xb, d.tb, d.Xa[:0], d.ta[:0], d.acls[:0])
    RT.N_RETRAIN, RT.H_ABL = (200,), 2.0
    out = tempfile.mkdtemp(); RT.run_retrain(days, X_mem, X_cal, out, 1)
    R = pd.read_csv(f'{out}/retrain/window_H2_n200.csv')
    assert set(R.epoch) == {1, 2, 3} and R[R.epoch == 2].tpr.isna().all() and R.fpr.notna().all()


if __name__ == '__main__':
    for f in [test_schedules_sum_to_delta, test_cp_matches_closed_form, test_topk_numpy_matches_bruteforce,
              test_lifelong_guarantee_when_exchangeable, test_contamination_and_random_protocol_run,
              test_main_block_drops_stray_timestamps,
              test_make_epochs_skips_epoch_starting_in_data_gap,
              test_retrain_handles_epoch_without_attacks]:
        f(); print('ok', f.__name__)
