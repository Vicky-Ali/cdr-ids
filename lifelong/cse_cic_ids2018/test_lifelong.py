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
    """Bug fix D4: a day file with a few stray flows a day earlier (Friday-23-02-2018) must not move the window start."""
    import run_temporal as RT
    rng = np.random.default_rng(0)
    stray = np.sort(rng.uniform(0, 86000, 100))                  # ~5/hour on the previous day
    main = np.sort(rng.uniform(172800, 172800 + 11 * 3600, 5000))  # 11-h contiguous capture two days later
    t = np.concatenate([stray, main])
    m = RT.main_block_mask(t)
    assert m.sum() == 5000 and not m[:100].any()
    lo, hi = RT.main_block_range(t)
    assert lo == main.min() and hi == main.max()


if __name__ == '__main__':
    for f in [test_schedules_sum_to_delta, test_cp_matches_closed_form, test_topk_numpy_matches_bruteforce,
              test_lifelong_guarantee_when_exchangeable, test_contamination_and_random_protocol_run,
              test_main_block_drops_stray_timestamps]:
        f(); print('ok', f.__name__)
