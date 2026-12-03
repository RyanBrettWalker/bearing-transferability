"""Section 5.4: seeded-to-natural transfer, rebuilt without leakage, plus mechanism tests.
Paderborn N15_M07_F10, frozen SqueezeNet embedding + logistic regression (balanced), and
spectral entropy + noise floor for comparison.

Healthy bearings are split 3 train / 3 test over all 20 combinations (6 choose 3), so no
healthy bearing is ever on both sides, and results are averaged over the 20 splits.

A  seeded -> natural    train 12 artificial + 3 healthy, test 14 natural + other 3 healthy
B  natural -> seeded    train 14 natural + 3 healthy,   test 12 artificial + other 3 healthy
C  natural -> natural   train 7 natural + 3 healthy,     test other 7 natural + other 3 healthy (20 random halves)
D  training-size curve  train k artificial (k = 1, 2, 4, 8, 12; 10 random draws each) + 3 healthy, test as A
E  impulsiveness        envelope kurtosis and raw kurtosis per bearing by origin and damage level

Output: results/seeded_natural/
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from data import iter_window_data  # noqa: E402
from metrics import evaluate  # noqa: E402

OUT = ROOT / "results" / "seeded_natural"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
w = pd.read_csv(ROOT / "results/embeddings/pb_N15_M07_F10_sqz_index.csv")
E = np.load(ROOT / "results/embeddings/pb_N15_M07_F10_sqz.npy")
nf = ROOT / "results/noise_floor/features_pb_all_settings.csv"
extra = pd.read_csv(nf) if nf.exists() else pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")
cols = ["rec_id", "win", "se"] + (["log_floor"] if "log_floor" in extra else [])
n0 = len(w)
w = w.merge(extra[cols], on=["rec_id", "win"], how="left")
assert len(w) == n0 == len(E) and w[cols[2:]].notna().all().all(), "feature table does not align with the embeddings"
X = {"sqz_emb": E, "spec_entropy": w[["se"]].values}
if "log_floor" in w:
    X["noise_floor"] = w[["log_floor"]].values
H = sorted(w[w.origin == "healthy"].bearing_id.unique())
ART = sorted(w[w.origin == "artificial"].bearing_id.unique())
NAT = sorted(w[w.origin == "natural"].bearing_id.unique())
HSPLITS = [list(c) for c in itertools.combinations(H, 3)]


def model(feat):
    if feat == "sqz_emb":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


def run(feat, train_b, test_b):
    tr, te = w[w.bearing_id.isin(train_b)], w[w.bearing_id.isin(test_b)]
    splits.check(tr, te, "T2")
    s = model(feat).fit(X[feat][tr.index], tr.label).decision_function(X[feat][te.index])
    m = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, n_boot=200)
    det = pd.Series(s >= 0).groupby(te.bearing_id.values).mean()  # fraction of windows called faulty
    return m, det


rows, det_rows = [], []
for feat in X:
    for exp, fault_tr, fault_te in [("A_seeded_to_natural", ART, NAT), ("B_natural_to_seeded", NAT, ART)]:
        for i, htr in enumerate(HSPLITS):
            hte = [h for h in H if h not in htr]
            m, det = run(feat, fault_tr + htr, fault_te + hte)
            rows.append(dict(feature=feat, exp=exp, rep=i, healthy_train=" ".join(htr), **m))
            det_rows += [dict(feature=feat, exp=exp, rep=i, bearing_id=b, frac_called_faulty=v) for b, v in det.items()]
    for i, htr in enumerate(HSPLITS):
        hte = [h for h in H if h not in htr]
        half = list(rng.permutation(NAT))
        m, _ = run(feat, half[:7] + htr, half[7:] + hte)
        rows.append(dict(feature=feat, exp="C_natural_to_natural", rep=i, **m))
    if feat == "sqz_emb":
        for k in [1, 2, 4, 8, 12]:
            for i in range(10):
                htr = HSPLITS[rng.integers(len(HSPLITS))]
                hte = [h for h in H if h not in htr]
                art = list(rng.choice(ART, k, replace=False))
                m, _ = run(feat, art + htr, NAT + hte)
                rows.append(dict(feature=feat, exp=f"D_size_{k:02d}", rep=i, **m))
    print(f"done {feat}", flush=True)

r = pd.DataFrame(rows)
r.to_csv(OUT / "runs.csv", index=False)
pd.DataFrame(det_rows).to_csv(OUT / "detection_per_bearing.csv", index=False)
s = r.groupby(["exp", "feature"]).agg(bal_acc=("bal_acc", "mean"), bal_min=("bal_acc", "min"), bal_max=("bal_acc", "max"),
                                      auc=("auc", "mean"), fpr=("fpr", "mean"), tpr=("tpr", "mean"), n=("rep", "size"))
s.to_csv(OUT / "summary.csv")
print(s.round(3).to_string())

# per natural bearing detection in A (embedding)
d = pd.DataFrame(det_rows)
a = d[(d.exp == "A_seeded_to_natural") & d.bearing_id.isin(NAT)].groupby(["feature", "bearing_id"]).frac_called_faulty.mean().unstack(0)
print("\nA: fraction of natural-bearing windows called faulty (mean over 20 healthy splits)\n" + a.round(2).to_string())
hh = d[d.bearing_id.isin(H)].groupby(["exp", "feature", "bearing_id"]).frac_called_faulty.mean().unstack(2)
print("\nfalse-alarm fraction per healthy bearing (when in test)\n" + hh.round(2).to_string())

# E: impulsiveness
imp = []
for row, x in iter_window_data(w, "V1"):
    env = np.abs(hilbert(x - x.mean()))
    imp.append((kurtosis(x, fisher=False), kurtosis(env, fisher=False)))
w["kurt"], w["env_kurt"] = np.array(imp).T
e = w.groupby("bearing_id").agg(origin=("origin", "first"), extent=("extent", "first"),
                                kurt=("kurt", "median"), env_kurt=("env_kurt", "median"))
e.to_csv(OUT / "impulsiveness_per_bearing.csv")
print("\nimpulsiveness (median of bearing medians) by origin and damage level\n"
      + e.groupby(["origin", "extent"])[["kurt", "env_kurt"]].median().round(2).to_string())
