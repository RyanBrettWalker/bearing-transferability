"""Window-level metrics with bootstrap CIs resampled by physical bearing.

Healthy and faulty bearings are resampled separately (stratified), so every bootstrap
replicate contains both classes. With a single healthy bearing (CWRU) the healthy side
cannot vary, and the CI covers faulty-bearing variability only; this is flagged.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


def fpr_at_tpr(y, s, tpr_target=0.95):
    """Lowest false-positive rate achieving at least tpr_target detection of faulty windows."""
    fpr, tpr, _ = roc_curve(y, s)
    ok = tpr >= tpr_target
    return float(fpr[ok].min()) if ok.any() else 1.0


def _point(y, s, pred, tpr_target):
    both = len(np.unique(y)) == 2
    return dict(bal_acc=balanced_accuracy_score(y, pred) if both else np.nan,
                acc=float((pred == y).mean()),
                auc=roc_auc_score(y, s) if both else np.nan,
                fpr_at_tpr=fpr_at_tpr(y, s, tpr_target) if both else np.nan,
                fpr=float(pred[y == 0].mean()) if (y == 0).any() else np.nan,
                tpr=float(pred[y == 1].mean()) if (y == 1).any() else np.nan)


def evaluate(y, score, bearing, threshold=0.5, tpr_target=0.95, n_boot=2000, seed=0):
    """y: 0 healthy / 1 faulty per window; score: higher = more faulty; bearing: bearing id per window."""
    y, s, bearing = np.asarray(y), np.asarray(score, float), np.asarray(bearing)
    pred = (s >= threshold).astype(int)
    out = _point(y, s, pred, tpr_target)
    out["all_faulty_acc"] = float(y.mean())  # accuracy of predicting 'faulty' for everything
    out["pred_faulty_frac"] = float(pred.mean())
    g = pd.Series(y).groupby(bearing)
    mixed = bool((g.nunique() > 1).any())  # bearings recorded in both states (e.g. UORED run-to-failure)
    if mixed:
        allb = g.size().index.values
        hb = g.min().index[g.min() == 0].values  # bearings with any healthy window
        fb = g.max().index[g.max() == 1].values  # bearings with any faulty window
    else:
        bl = g.first()
        hb, fb = bl.index[bl == 0].values, bl.index[bl == 1].values
    out.update(n_windows=len(y), healthy_bearings=len(hb), faulty_bearings=len(fb),
               ci_note="healthy side fixed (1 healthy bearing)" if (len(hb) == 1 and not mixed)
               else ("bearings resampled as units (both states per bearing)" if mixed else ""))
    idx = {b: np.flatnonzero(bearing == b) for b in np.unique(bearing)}
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        if mixed:
            pick = list(rng.choice(allb, len(allb)))
        else:
            pick = list(rng.choice(hb, len(hb))) if len(hb) else []
            pick += list(rng.choice(fb, len(fb))) if len(fb) else []
        ii = np.concatenate([idx[b] for b in pick])
        reps.append(_point(y[ii], s[ii], pred[ii], tpr_target))
    r = pd.DataFrame(reps)
    for k in ["bal_acc", "auc", "fpr_at_tpr", "fpr", "tpr"]:
        lo, hi = np.nanpercentile(r[k], [2.5, 97.5]) if r[k].notna().any() else (np.nan, np.nan)
        out[f"{k}_lo"], out[f"{k}_hi"] = float(lo), float(hi)
    return out


def per_bearing(w, score, threshold=0.5):
    """Fraction of each bearing's windows called faulty, and the majority decision."""
    d = w[["bearing_id", "label", "origin", "fault_location", "extent"]].copy()
    d["pred"] = (np.asarray(score) >= threshold).astype(int)
    t = d.groupby("bearing_id").agg(label=("label", "first"), origin=("origin", "first"),
                                    location=("fault_location", "first"), extent=("extent", "first"),
                                    windows=("pred", "size"), frac_called_faulty=("pred", "mean"))
    t["bearing_correct"] = (t.frac_called_faulty >= 0.5).astype(int) == t.label
    return t


def fmt(m):
    """One-line summary for terminal output."""
    def ci(k):
        return f"{m[k]:.3f} [{m[k + '_lo']:.3f}, {m[k + '_hi']:.3f}]"
    return (f"bal_acc {ci('bal_acc')} | AUC {ci('auc')} | FPR@TPR95 {ci('fpr_at_tpr')} | "
            f"acc {m['acc']:.3f} (all-faulty {m['all_faulty_acc']:.3f}) | "
            f"bearings H{m['healthy_bearings']}/F{m['faulty_bearings']}, {m['n_windows']} win"
            + (f" | {m['ci_note']}" if m["ci_note"] else ""))
