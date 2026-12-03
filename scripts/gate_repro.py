"""Gate: reproduce two old results with the new pipeline, then rerun one of them up the ladder.

A  Spectral entropy on Paderborn, old protocol (ML_V3.m): 7 bearings, N15_M07_F10, first
   250,000 samples cut into 15 chunks, random 80/20 split per class, SVM. Old claim: 100%.
B  Spectral entropy on CWRU, old protocol: fan-end channel, load 3, Normal + IR/OR 7/14/21,
   485,000 samples / 15 chunks. Old claim: healthy lower on average, not separable.
C  Statistical features, trained on the ML_V3 Paderborn set, tested on CWRU (B's windows).
   Old claim: the classifier calls everything faulty.
D  New: spectral entropy + SVM on 5-rotation windows at T0, T1 and T2 (all 32 bearings).

Outputs: results/gate/summary.csv, per_bearing_T2.csv, features_*.csv; short terminal summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import recordings, window_table  # noqa: E402
import features  # noqa: E402
import splits  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402

OUT = ROOT / "results" / "gate"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
OLD_PB = ["K001", "KI01", "KI03", "KI04", "KA01", "KA05", "KA04"]
OLD_CW = ["Normal_3", "IR007_3", "IR014_3", "IR021_3", "OR007@6_3", "OR014@6_3", "OR021@6_3"]
rows = []


def svm(balanced):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced" if balanced else None))


def run(name, rung, Xtr, ytr, Xte, wte, balanced, note=""):
    clf = svm(balanced).fit(Xtr, ytr)
    s = clf.decision_function(Xte)
    m = evaluate(wte.label.values, s, wte.bearing_id.values, threshold=0.0, seed=SEED)
    rows.append(dict(exp=name, rung=rung, note=note, **m))
    print(f"[{name} {rung}] {fmt(m)}")
    return s


pb = recordings("paderborn")
cw = recordings("cwru")
print(f"seed {SEED}")

# ---------------- A: old Paderborn spectral-entropy protocol
wA = window_table(pb[pb.bearing_id.isin(OLD_PB) & (pb.condition == "N15_M07_F10")], max_samples=250000, n_chunks=15)
wA["se"] = features.compute(wA, "se")[:, 0]
wA.to_csv(OUT / "features_A_pb_old.csv", index=False)
print(f"A: {len(wA)} windows of {wA.length.iloc[0]} samples ({wA.n_rot.iloc[0]:.1f} rotations); "
      f"SE healthy {wA[wA.label == 0].se.mean():.3f}, faulty {wA[wA.label == 1].se.mean():.3f}")
tr, te = splits.t0_random(wA, seed=SEED)
run("A_SE_PB_old", "T0", tr[["se"]], tr.label, te[["se"]], te, balanced=False, note="ML_V3 protocol, 1 healthy bearing")

# ---------------- B: old CWRU spectral-entropy check (fan end, load 3)
assert cw.cw_label.isin(OLD_CW).sum() == 7
wB = window_table(cw[cw.cw_label.isin(OLD_CW)], max_samples=485000, n_chunks=15)
wB["se"] = features.compute(wB, "se", channel="FE")[:, 0]
wB.to_csv(OUT / "features_B_cwru_old.csv", index=False)
from sklearn.metrics import roc_auc_score  # noqa: E402
aucB = roc_auc_score(wB.label, wB.se)
print(f"B: {len(wB)} windows; SE healthy {wB[wB.label == 0].se.mean():.3f}, faulty {wB[wB.label == 1].se.mean():.3f}; "
      f"AUC(SE, faulty=higher) {aucB:.3f}  [PB direction: faulty={'higher' if wA[wA.label == 1].se.mean() > wA[wA.label == 0].se.mean() else 'lower'}]")
rows.append(dict(exp="B_SE_CWRU_old", rung="none", note="AUC of raw SE, no classifier", auc=aucB,
                 n_windows=len(wB), healthy_bearings=1, faulty_bearings=wB.bearing_id.nunique() - 1))

# ---------------- C: statistical features, Paderborn -> CWRU
XA = features.compute(wA, "stat")
XB = features.compute(wB, "stat", channel="FE")
s = run("C_stat_PB_to_CWRU", "T4", XA, wA.label, XB, wB, balanced=False, note="train old PB set, test CWRU FE load 3")
print(f"   C: fraction of CWRU windows called faulty: {(s >= 0).mean():.3f}")
# and the same within the old PB set at T0 for reference
tr, te = splits.t0_random(wA.assign(**{f"f{i}": XA[:, i] for i in range(XA.shape[1])}), seed=SEED)
fc = [f"f{i}" for i in range(XA.shape[1])]
run("C_stat_PB_old", "T0", tr[fc], tr.label, te[fc], te, balanced=False)

# ---------------- D: new protocol, 5-rotation windows, all bearings
wD = window_table(pb)
print(f"D: {len(wD)} windows, {wD.groupby('condition').length.first().to_dict()} samples")
cache = OUT / "features_D_pb_5rot.csv"
if cache.exists():
    wD = wD.merge(pd.read_csv(cache)[["rec_id", "win", "se"]], on=["rec_id", "win"])
else:
    wD["se"] = features.compute(wD, "se")[:, 0]
    wD.to_csv(cache, index=False)
w15 = wD[wD.condition == "N15_M07_F10"]
w7 = w15[w15.bearing_id.isin(OLD_PB)]
tr, te = splits.t0_random(w7, seed=SEED)
run("D_SE_7brg", "T0", tr[["se"]], tr.label, te[["se"]], te, balanced=True, note="old 7 bearings, 5-rot windows")
tr, te = splits.t0_random(w15, seed=SEED)
run("D_SE_32brg", "T0", tr[["se"]], tr.label, te[["se"]], te, balanced=True, note="all 32 bearings")
for cond in ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]:
    tr, te = splits.t1_condition(wD, ["N15_M07_F10"], [cond])
    run("D_SE_32brg", "T1", tr[["se"]], tr.label, te[["se"]], te, balanced=True, note=f"test {cond}")
oof = pd.Series(np.nan, index=w15.index)
for f, tr, te in splits.t2_folds(w15, 6, seed=SEED):
    oof[te.index] = svm(True).fit(tr[["se"]], tr.label).decision_function(te[["se"]])
m = evaluate(w15.label.values, oof.values, w15.bearing_id.values, threshold=0.0, seed=SEED)
rows.append(dict(exp="D_SE_32brg", rung="T2", note="6 grouped folds by bearing, pooled out-of-fold", **m))
print(f"[D_SE_32brg T2] {fmt(m)}")
pbt = per_bearing(w15, oof.values, threshold=0.0)
pbt.to_csv(OUT / "per_bearing_T2.csv")
wrong = pbt[~pbt.bearing_correct]
print(f"   T2 bearings misclassified (majority vote): {len(wrong)}/32 -> {', '.join(wrong.index)}")

pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
print(f"saved {OUT.relative_to(ROOT)}")
