"""Lifelong alert-budget control under repeated normality shift (new study, CSE-CIC-IDS2018 by capture day).

Setting
-------
A kNN-memory detector is built on a SOURCE deployment (capture day 1). The deployment then changes K times
(epochs i = 1..K, one per later capture day). At the start of every epoch the operator collects a small benign
sample from the first H hours of that epoch, inserts part of it into the memory (INSERT) and recalibrates the
threshold on the rest (CALIB). The detector then runs on the remaining traffic of the epoch, IN TIME ORDER.

Lifelong guarantee (the new contribution)
-----------------------------------------
Epoch i uses the Clopper-Pearson (CP) threshold at failure level delta_i. If, conditional on everything before
epoch i, the epoch's CALIB units and its later benign units are exchangeable, then P(FPR_i > alpha | past) <=
delta_i, and by the union bound
        P(there is an epoch i with FPR_i > alpha) <= sum_i delta_i <= delta.
Schedules:  'const' delta_i = delta            (per-epoch only; family-wise error grows with K)
            'K'     delta_i = delta / K         (horizon K known in advance)
            'any'   delta_i = 6 delta / (pi^2 i^2)  (anytime: valid for an unbounded number of re-adaptations)
The collection window ends before the test traffic starts, so the trigger time (start of the epoch) does not
depend on the calibration data. Whether the in-epoch exchangeability assumption holds in time-ordered traffic
is exactly what the experiments test.

Methods (all share the same sample, split and test data within one seed)
------------------------------------------------------------------------
  L0 frozen          source memory, empirical (1-alpha) quantile of source calibration scores (never adapted)
  L1 once-CP         adapt at epoch 1 only (insert + CP at delta), then keep memory and threshold
  L2 emp             accumulated memory, empirical (1-alpha) quantile of CALIB_i (common practice, no guarantee)
  L3 conformal       accumulated memory, marginal split-conformal threshold on CALIB_i
  L4 CP-const        accumulated memory, CP at delta every epoch (per-epoch guarantee only)
  L5 CP-K            accumulated memory, CP at delta/K             (OURS, known horizon)
  L6 CP-any          accumulated memory, CP at 6 delta/(pi^2 i^2)  (OURS, anytime)
  L7 recal-any       source memory (no insertion), CP-any           (ablation: insertion off)
  REF oracle         accumulated memory, (1-alpha) quantile of the epoch's TEST benign scores (reference only)
'accumulated memory' = source memory + INSERT parts of epochs 1..i.

Inputs are plain numpy arrays (see DayData); features must already be transformed (fit on source memory only).
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

K_NN = 10
METHODS = ['L0 frozen', 'L1 once-CP', 'L2 emp', 'L3 conformal', 'L4 CP-const', 'L5 CP-K', 'L6 CP-any',
           'L7 recal-any', 'REF oracle']


# ----------------------------------------------------------------------------------------------------------------
# thresholds (identical maths to cdr.threshold; duplicated so this file is self-contained)
# ----------------------------------------------------------------------------------------------------------------
def m_min(alpha: float, delta: float) -> int:
    return int(math.ceil(math.log(delta) / math.log(1 - alpha) - 1e-12))


def cp_rank(m: int, alpha: float, delta: float):
    if m <= 0:
        return None
    j = np.arange(1, m + 1)
    ok = np.flatnonzero(stats.binom.sf(j - 1, m, 1 - alpha) <= delta)
    return int(j[ok[0]]) if len(ok) else None


def cp_threshold(cal, alpha, delta):
    cal = np.sort(np.asarray(cal, float)); j = cp_rank(len(cal), alpha, delta)
    return (float('inf'), False) if j is None else (float(cal[j - 1]), True)


def conformal_threshold(cal, alpha):
    cal = np.sort(np.asarray(cal, float)); n = len(cal); k = int(math.ceil((n + 1) * (1 - alpha)))
    return float('inf') if k > n else float(cal[k - 1])


def empirical_threshold(cal, alpha):
    return float(np.quantile(np.asarray(cal, float), 1 - alpha, method='higher'))


def delta_schedule(kind: str, i: int, K: int, delta: float) -> float:
    """Failure level of epoch i (1-based)."""
    if kind == 'const':
        return delta
    if kind == 'K':
        return delta / K
    if kind == 'any':
        return 6 * delta / (math.pi ** 2 * i ** 2)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------------------------
# kNN distances (torch on GPU if available, numpy otherwise)
# ----------------------------------------------------------------------------------------------------------------
try:
    import torch
    _DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
except Exception:  # torch not installed
    torch = None
    _DEV = 'numpy'


def topk_dist(Q: np.ndarray, M: np.ndarray, k: int = K_NN, bs: int = 8192) -> np.ndarray:
    """(len(Q), min(k, len(M))) ascending Euclidean distances from each row of Q to its k nearest rows of M."""
    kk = min(k, len(M))
    if len(Q) == 0:
        return np.zeros((0, kk), np.float32)
    if torch is not None:
        Mt = torch.as_tensor(np.ascontiguousarray(M, np.float32), device=_DEV); m2 = (Mt * Mt).sum(1)
        out = []
        for s in range(0, len(Q), bs):
            q = torch.as_tensor(np.ascontiguousarray(Q[s:s + bs], np.float32), device=_DEV)
            d2 = (q * q).sum(1, keepdim=True) + m2[None] - 2 * q @ Mt.T
            out.append(torch.topk(d2.clamp_min(0), kk, dim=1, largest=False).values.sqrt().cpu().numpy())
        return np.concatenate(out)
    M = np.asarray(M, np.float32); m2 = (M * M).sum(1); out = []
    for s in range(0, len(Q), bs):
        q = np.asarray(Q[s:s + bs], np.float32)
        d2 = np.maximum((q * q).sum(1, keepdims=True) + m2[None] - 2 * q @ M.T, 0)
        part = np.partition(d2, kk - 1, axis=1)[:, :kk] if kk < d2.shape[1] else d2
        out.append(np.sqrt(np.sort(part, axis=1)))
    return np.concatenate(out)


def merged_kth(D_src: np.ndarray, Q: np.ndarray, extra: np.ndarray, k: int = K_NN) -> np.ndarray:
    """k-th NN distance against (source memory U extra) given the cached source top-k distances D_src of Q."""
    if extra is None or len(extra) == 0:
        return D_src[:, min(k, D_src.shape[1]) - 1].astype(np.float64)
    D = np.concatenate([D_src, topk_dist(Q, extra, k)], axis=1)
    return np.partition(D, k - 1, axis=1)[:, k - 1].astype(np.float64)


# ----------------------------------------------------------------------------------------------------------------
# data containers
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class DayData:
    """One epoch (capture day). Rows of each array are sorted by time. Features already transformed."""
    name: str
    Xb: np.ndarray            # benign features
    tb: np.ndarray            # benign timestamps (seconds, float)
    Xa: np.ndarray            # attack features
    ta: np.ndarray            # attack timestamps
    acls: np.ndarray          # attack class names
    cache: dict = field(default_factory=dict)   # cached source top-k distances (filled by prepare_day)


def prepare_day(day: DayData, X_mem: np.ndarray, k: int = K_NN):
    """Cache the top-k distances of every benign and attack row to the SOURCE memory (shared by all seeds)."""
    day.cache['Db'] = topk_dist(day.Xb, X_mem, k)
    day.cache['Da'] = topk_dist(day.Xa, X_mem, k)
    return day


# ----------------------------------------------------------------------------------------------------------------
# one seed = one pass through all epochs
# ----------------------------------------------------------------------------------------------------------------
def _sample(day: DayData, rng, n_new: int, protocol: str, H_hours: float, contam: float):
    """Indices of the new sample (benign rows), benign test rows, attack test rows, contamination rows (attack)."""
    t0 = day.tb.min() if len(day.tb) else 0.0
    if protocol == 'window':                 # realistic: collect in the first H hours, test afterwards
        win = np.flatnonzero(day.tb < t0 + H_hours * 3600)
        test_b = np.flatnonzero(day.tb >= t0 + H_hours * 3600)
        att_win = np.flatnonzero(day.ta < t0 + H_hours * 3600)
        test_a = np.flatnonzero(day.ta >= t0 + H_hours * 3600)
    elif protocol == 'random':               # old protocol: sample anywhere in the day, test on the rest
        win = np.arange(len(day.tb)); test_b = None
        att_win = np.arange(len(day.ta)); test_a = np.arange(len(day.ta))
    else:
        raise ValueError(protocol)
    n_c = int(round(contam * n_new)); n_b = n_new - n_c
    if len(win) < n_b:
        return None
    new_b = rng.choice(win, n_b, replace=False)
    if protocol == 'random':
        mask = np.ones(len(day.tb), bool); mask[new_b] = False; test_b = np.flatnonzero(mask)
    cont = np.zeros(0, int)
    if n_c > 0:
        pool = att_win if len(att_win) >= n_c else np.arange(len(day.ta))
        if len(pool) < n_c:
            return None
        cont = rng.choice(pool, n_c, replace=False)
        test_a = np.setdiff1d(test_a, cont)    # a contaminating attack row is never also a test row
    return new_b, test_b, test_a, cont


def run_seed(days: list, X_mem: np.ndarray, X_srccal: np.ndarray, seed: int, n_new: int, alphas=(0.01, 0.05, 0.10),
             delta: float = 0.10, cal_frac: float = 0.5, protocol: str = 'window', H_hours: float = 2.0,
             contam: float = 0.0, tag: str = '', hourly: bool = False):
    """Run all methods through all epochs for one seed. Returns (rows, hourly_rows).
    rows: one dict per (epoch, alpha, method). Requires prepare_day() on every day."""
    K = len(days)
    rng = np.random.default_rng([seed, n_new, zlib.crc32(f'{tag}|{protocol}|{H_hours}|{contam}'.encode()), 2027])
    s_srccal = topk_dist(X_srccal, X_mem)[:, K_NN - 1].astype(np.float64)
    ins_acc = np.zeros((0, X_mem.shape[1]), np.float32)   # accumulated INSERT features
    ins_once = None                                        # INSERT of epoch 1 (L1)
    thr_once = {}                                          # L1 thresholds fixed at epoch 1
    rows, hrows = [], []
    for i, day in enumerate(days, start=1):
        smp = _sample(day, rng, n_new, protocol, H_hours, contam)
        if smp is None:
            rows.append(dict(seed=seed, epoch=i, day=day.name, status='too_few_units')); continue
        new_b, test_b, test_a, cont = smp
        # new sample = benign rows (+ contaminating attack rows), shuffled, split into CALIB / INSERT
        Xnew = np.concatenate([day.Xb[new_b], day.Xa[cont]]) if len(cont) else day.Xb[new_b]
        Dnew = np.concatenate([day.cache['Db'][new_b], day.cache['Da'][cont]]) if len(cont) else day.cache['Db'][new_b]
        perm = rng.permutation(len(Xnew)); m = int(round(cal_frac * len(Xnew)))
        cal_i, ins_i = perm[:m], perm[m:]
        ins_acc = np.concatenate([ins_acc, Xnew[ins_i]])
        if i == 1:
            ins_once = Xnew[ins_i].copy()
        # scores under the three memories
        Db_t, Da_t = day.cache['Db'][test_b], day.cache['Da'][test_a]
        Xb_t, Xa_t = day.Xb[test_b], day.Xa[test_a]
        S = {}
        S['src'] = (Dnew[cal_i, K_NN - 1].astype(np.float64), Db_t[:, K_NN - 1].astype(np.float64),
                    Da_t[:, K_NN - 1].astype(np.float64))
        S['acc'] = (merged_kth(Dnew[cal_i], Xnew[cal_i], ins_acc), merged_kth(Db_t, Xb_t, ins_acc),
                    merged_kth(Da_t, Xa_t, ins_acc))
        S['once'] = S['acc'] if i == 1 else (None, merged_kth(Db_t, Xb_t, ins_once), merged_kth(Da_t, Xa_t, ins_once))
        n_cont_cal = int(np.isin(cal_i, np.arange(len(new_b), len(Xnew))).sum())
        for a in alphas:
            for meth in METHODS:
                feas, d_i = 1, np.nan
                if meth == 'L0 frozen':
                    mem = 'src'; thr = empirical_threshold(s_srccal, a)
                elif meth == 'L1 once-CP':
                    mem = 'once'
                    if i == 1:
                        thr_once[a] = cp_threshold(S['acc'][0], a, delta)
                    thr, feas = thr_once.get(a, (float('inf'), False)); d_i = delta
                    if ins_once is None:
                        continue                                  # epoch 1 had too few units: L1 undefined
                elif meth == 'L2 emp':
                    mem = 'acc'; thr = empirical_threshold(S['acc'][0], a)
                elif meth == 'L3 conformal':
                    mem = 'acc'; thr = conformal_threshold(S['acc'][0], a); feas = int(np.isfinite(thr))
                elif meth in ('L4 CP-const', 'L5 CP-K', 'L6 CP-any'):
                    mem = 'acc'; kind = {'L4 CP-const': 'const', 'L5 CP-K': 'K', 'L6 CP-any': 'any'}[meth]
                    d_i = delta_schedule(kind, i, K, delta); thr, feas = cp_threshold(S['acc'][0], a, d_i)
                elif meth == 'L7 recal-any':
                    mem = 'src'; d_i = delta_schedule('any', i, K, delta); thr, feas = cp_threshold(S['src'][0], a, d_i)
                elif meth == 'REF oracle':
                    mem = 'acc'; thr = float(np.quantile(S['acc'][1], 1 - a, method='higher'))
                sb, sa = S[mem][1], S[mem][2]
                fpr = float((sb > thr).mean()) if len(sb) else np.nan
                tpr = float((sa > thr).mean()) if len(sa) else np.nan
                rows.append(dict(seed=seed, epoch=i, day=day.name, status='ok', n_new=n_new, m_cal=len(cal_i),
                                 n_insert=len(ins_i), memory_size=len(X_mem) + (len(ins_acc) if mem == 'acc' else
                                 (len(ins_once) if mem == 'once' else 0)), alpha=a, method=meth, delta_i=d_i,
                                 feasible=int(feas), thr=thr, fpr=fpr, exceed=int(fpr > a) if feas else 0, tpr=tpr,
                                 n_test_benign=len(sb), n_test_attack=len(sa), protocol=protocol, H_hours=H_hours,
                                 contam=contam, n_contam_in_cal=n_cont_cal, cal_frac=cal_frac))
                if hourly and meth in ('L0 frozen', 'L2 emp', 'L6 CP-any'):
                    tt = day.tb[test_b]; t0 = day.tb.min(); hb = ((tt - t0) // 3600).astype(int)
                    for h in np.unique(hb):
                        sel = hb == h
                        hrows.append(dict(seed=seed, epoch=i, day=day.name, alpha=a, method=meth, hour=int(h),
                                          n=int(sel.sum()), fpr=float((sb[sel] > thr).mean()), protocol=protocol,
                                          H_hours=H_hours, n_new=n_new))
    return rows, hrows


# ----------------------------------------------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------------------------------------------
def binom_ci(k, n, conf=0.95):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else stats.beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return float(lo), float(hi)


def summarize(df, keys=('protocol', 'H_hours', 'n_new', 'contam', 'alpha', 'method')):
    """Per-epoch exceedance, FAMILY-WISE exceedance (any epoch of a seed exceeds alpha), mean FPR/TPR."""
    import pandas as pd
    d = df[df.status == 'ok'].copy()
    keys = [k for k in keys if k in d]
    fw = d.groupby(keys + ['seed']).exceed.max().reset_index(name='fw')
    out = []
    for g, x in d.groupby(keys):
        f = fw.merge(pd.DataFrame([dict(zip(keys, g if isinstance(g, tuple) else (g,)))]), on=keys)
        k_ep, n_ep = int(x.exceed.sum()), len(x); k_fw, n_fw = int(f.fw.sum()), len(f)
        out.append(dict(zip(keys, g if isinstance(g, tuple) else (g,)), epochs=n_ep,
                        exceed_epoch=k_ep / n_ep, exceed_epoch_lo=binom_ci(k_ep, n_ep)[0],
                        exceed_epoch_hi=binom_ci(k_ep, n_ep)[1], seeds=n_fw, exceed_fw=k_fw / n_fw,
                        exceed_fw_lo=binom_ci(k_fw, n_fw)[0], exceed_fw_hi=binom_ci(k_fw, n_fw)[1],
                        feasible=x.feasible.mean(), fpr_mean=x.fpr.mean(), tpr_mean=x.tpr.mean()))
    return pd.DataFrame(out)
