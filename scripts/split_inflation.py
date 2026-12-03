"""Section 5.1: split inflation. Same features, same classifiers, only the test design changes.

Features: frozen SqueezeNet scalogram embedding (logistic regression) and spectral entropy (RBF SVM).
Paderborn (all 32 bearings):
  T0      random windows, N15_M07_F10
  T1      train N15_M07_F10, test each other setting (same bearings)
  T2      6 bearing folds, N15_M07_F10
  T1+T2   bearing folds AND other setting: train N15_M07_F10 on training bearings, test held-out
          bearings at the other settings
CWRU (drive end, IR/OR + normal; 1 healthy bearing):
  T0      random windows, all loads
  T1      leave one load out (4 folds, pooled)
  T2f     hold out faulty bearings by fault size (3 folds: 7, 14, 21 mil); the single healthy
          bearing is split by load (train loads 0-2, test load 3), so its side is T1 only.

Output: results/split_inflation/summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from data import iter_window_data  # noqa: E402
from features import spectral_entropy  # noqa: E402
from metrics import evaluate, fmt  # noqa: E402

OUT = ROOT / "results" / "split_inflation"
OUT.mkdir(parents=True, exist_ok=True)
EMB = ROOT / "results" / "embeddings"
SEED = 0
rows = []


def load(tag):
    w = pd.read_csv(EMB / f"{tag}_sqz_index.csv")
    return w, np.load(EMB / f"{tag}_sqz.npy")


def model(feat):
    if feat == "sqz_emb":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


def record(ds, feat, rung, note, te_w, s):
    m = evaluate(te_w.label.values, s, te_w.bearing_id.values, threshold=0.0, seed=SEED)
    rows.append(dict(dataset=ds, feature=feat, rung=rung, note=note, **m))
    print(f"[{ds} {feat} {rung} {note}] {fmt(m)}", flush=True)


# ---------------------------------------------------------------- Paderborn
parts = [load(f"pb_{c}") for c in ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]]
w = pd.concat([p[0] for p in parts], ignore_index=True)
X = {"sqz_emb": np.concatenate([p[1] for p in parts])}
se = pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")[["rec_id", "win", "se"]]
w = w.merge(se, on=["rec_id", "win"], how="left")
assert w.se.notna().all() and len(w) == len(X["sqz_emb"])
X["spec_entropy"] = w[["se"]].values
base = w[w.condition == "N15_M07_F10"]
others = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]

for feat in X:
    fit = lambda tr: model(feat).fit(X[feat][tr.index], tr.label)  # noqa: E731
    tr, te = splits.t0_random(base, seed=SEED)
    record("PB", feat, "T0", "N15_M07_F10", te, fit(tr).decision_function(X[feat][te.index]))
    m_all = fit(base)
    for c in others:
        tr, te = splits.t1_condition(w, ["N15_M07_F10"], [c])
        record("PB", feat, "T1", c, te, m_all.decision_function(X[feat][te.index]))
    oof = pd.Series(np.nan, index=w.index)
    folds = list(splits.t2_folds(base, 6, seed=SEED))
    for f, tr, te in folds:
        oof[te.index] = fit(tr).decision_function(X[feat][te.index])
        held = w[w.bearing_id.isin(te.bearing_id.unique()) & w.condition.isin(others)]
        splits.check(tr, held, "T2")
        splits.check(tr, held, "T1")
        oof[held.index] = fit(tr).decision_function(X[feat][held.index])
    record("PB", feat, "T2", "N15_M07_F10, 6 bearing folds", base, oof[base.index].values)
    for c in others:
        te = w[w.condition == c]
        record("PB", feat, "T1+T2", c, te, oof[te.index].values)

# ---------------------------------------------------------------- CWRU
wc, Ec = load("cwru")
wc["se"] = [spectral_entropy(x, r.fs_hz) for r, x in iter_window_data(wc, "DE")]
Xc = {"sqz_emb": Ec, "spec_entropy": wc[["se"]].values}
for feat in Xc:
    fit = lambda tr: model(feat).fit(Xc[feat][tr.index], tr.label)  # noqa: E731
    tr, te = splits.t0_random(wc, seed=SEED)
    record("CWRU", feat, "T0", "all loads", te, fit(tr).decision_function(Xc[feat][te.index]))
    oof = pd.Series(np.nan, index=wc.index)
    for c in sorted(wc.condition.unique()):
        tr, te = splits.t1_condition(wc, [x for x in wc.condition.unique() if x != c], [c])
        oof[te.index] = fit(tr).decision_function(Xc[feat][te.index])
    record("CWRU", feat, "T1", "leave one load out", wc, oof.values)
    oof = pd.Series(np.nan, index=wc.index)
    healthy = wc[wc.label == 0]
    h3 = healthy[healthy.condition == "load3"].index
    h_scores = []
    for size in [7, 14, 21]:
        test_f = wc[(wc.label == 1) & (wc.extent == size)]
        tr = pd.concat([wc[(wc.label == 1) & (wc.extent != size)], healthy[healthy.condition != "load3"]])
        te = pd.concat([test_f, healthy[healthy.condition == "load3"]])
        splits.check(tr, te, "T0")
        assert not set(tr[tr.label == 1].bearing_id) & set(te[te.label == 1].bearing_id)
        s = fit(tr).decision_function(Xc[feat][te.index])
        oof[test_f.index] = s[:len(test_f)]
        h_scores.append(s[len(test_f):])
    oof[h3] = np.mean(h_scores, axis=0)  # healthy load-3 windows are tested in every fold; average their scores
    sub = wc[oof.notna()]
    record("CWRU", feat, "T2f", "faulty held out by size; healthy = load 3 only", sub, oof[sub.index].values)

pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
t = pd.DataFrame(rows)
print("\n" + t.pivot_table(index=["dataset", "rung", "note"], columns="feature", values="bal_acc", sort=False).round(3).to_string())
print(f"saved {OUT.relative_to(ROOT)}")
