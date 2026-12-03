"""Leakage-safe splitters for the transfer ladder.

T0  random windows                (old protocol; same recordings in train and test)
T1  held-out operating condition  (same bearings, different condition)
T2  held-out physical bearing     (test bearings never seen in training)

Every splitter returns (train, test) window tables and runs check() before returning.
"""
import numpy as np
import pandas as pd


def describe(w):
    """Counts that must be reported with every test set."""
    b = w.groupby("bearing_id").label.first()
    return dict(windows=len(w), healthy_windows=int((w.label == 0).sum()), faulty_windows=int((w.label == 1).sum()),
                healthy_bearings=int((b == 0).sum()), faulty_bearings=int((b == 1).sum()),
                recordings=w.rec_id.nunique(), conditions=sorted(w.condition.unique()))


def _overlapping_samples(train, test):
    """Windows on opposite sides that share any sample of the same recording."""
    a = pd.concat([train[["rec_id", "start", "length"]].assign(side=0),
                   test[["rec_id", "start", "length"]].assign(side=1)])
    a = a[a.rec_id.isin(set(train.rec_id) & set(test.rec_id))].sort_values(["rec_id", "start"])
    if a.empty:
        return 0
    end = a.start + a.length
    same_rec = a.rec_id.eq(a.rec_id.shift())
    overlap = same_rec & (a.start < end.shift()) & a.side.ne(a.side.shift())
    return int(overlap.sum())


def check(train, test, rung):
    """Raise if the split leaks more than its rung allows; return a leakage summary."""
    shared_b = set(train.bearing_id) & set(test.bearing_id)
    shared_r = set(train.rec_id) & set(test.rec_id)
    shared_c = set(train.condition) & set(test.condition)
    ov = _overlapping_samples(train, test)
    rep = dict(rung=rung, shared_bearings=len(shared_b), shared_recordings=len(shared_r),
               shared_conditions=len(shared_c), overlapping_windows=ov)
    if ov:
        raise AssertionError(f"{ov} train/test windows share samples")
    if rung == "T1" and (shared_c or shared_r):
        raise AssertionError(f"T1 leak: conditions {shared_c}, recordings {len(shared_r)}")
    if rung == "T2" and shared_b:
        raise AssertionError(f"T2 leak: bearings {sorted(shared_b)}")
    return rep


def t0_random(w, test_frac=0.2, seed=0):
    """Random window split, stratified by label (as ML_V3.m: 80/20 per class)."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, g in w.groupby("label"):
        idx = rng.permutation(g.index.values)
        test_idx += list(idx[len(idx) - int(round(test_frac * len(idx))):])
    test = w.loc[sorted(test_idx)]
    train = w.drop(test.index)
    check(train, test, "T0")
    return train, test


def t1_condition(w, train_conditions, test_conditions):
    """Train on some operating conditions, test on others; bearings are shared by design."""
    train = w[w.condition.isin(train_conditions)]
    test = w[w.condition.isin(test_conditions)]
    check(train, test, "T1")
    return train, test


def t2_bearing(w, test_bearings):
    """Hold out the listed physical bearings entirely."""
    test = w[w.bearing_id.isin(test_bearings)]
    train = w[~w.bearing_id.isin(test_bearings)]
    check(train, test, "T2")
    return train, test


def t2_folds(w, n_folds, seed=0, strata=("label", "origin", "fault_location")):
    """Grouped folds by bearing: every bearing is tested exactly once.

    Bearings are dealt round-robin within strata (healthy, artificial IR, natural OR, ...),
    so each fold gets a spread of healthy and faulty bearings. Yields (fold, train, test).
    """
    rng = np.random.default_rng(seed)
    b = w.groupby("bearing_id")[list(strata)].first().reset_index()
    fold_of, k = {}, 0
    for _, g in b.groupby(list(strata)):
        for bid in rng.permutation(g.bearing_id.values):
            fold_of[bid] = k % n_folds
            k += 1
    f = w.bearing_id.map(fold_of)
    for i in range(n_folds):
        test, train = w[f == i], w[f != i]
        check(train, test, "T2")
        yield i, train, test


def validation_split(train, frac=0.2, seed=0):
    """Validation windows from training data only, held out by bearing when each class has
    at least two training bearings, otherwise by recording. Returns (fit, val, level)."""
    rng = np.random.default_rng(seed)
    per_class = train.groupby("label").bearing_id.nunique()
    level = "bearing_id" if (per_class >= 2).all() else "rec_id"
    val_groups = []
    for _, g in train.groupby("label"):
        groups = rng.permutation(g[level].unique())
        val_groups += list(groups[:max(1, int(round(frac * len(groups))))])
    val = train[train[level].isin(val_groups)]
    return train.drop(val.index), val, level
