"""Comparability and rigour checks against the closest prior work (Knap et al. 2026, Vieira et al. 2026).

Features (5-rotation windows, all four Paderborn settings): frozen SqueezeNet embedding (logistic
regression), spectral entropy (RBF SVM), automated classical indicators (logistic regression).

A  Knap et al. Paderborn scenarios, our methods, macro-F1 (multi-class) and binary metrics:
   provenance   train artificial + healthy K002-K006, test natural + healthy K001
   provenance_h same, rotating the single healthy test bearing over all six
   bearing      held out K001, KA30, KI21, KB23 (4 classes: healthy, IR, OR, IR+OR)
   condition    train N15_M01_F10, N15_M07_F04, N15_M07_F10; test N09_M07_F10 (4 classes)
   Multi-class labels: healthy / IR / OR / IR+OR (KB bearings). For 3-class provenance, KB bearings
   are excluded (artificial training data has no IR+OR class).
B  T2 (6 bearing folds, N15_M07_F10) over fold-assignment seeds 0, 1, 2: binary balanced accuracy,
   plus 3-class macro-F1 (KB bearings excluded).
C  Paired bearing-bootstrap differences in balanced accuracy between methods at T0 and T2
   (same test windows; healthy and faulty bearings resampled separately).

Output: results/comparability/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from metrics import evaluate  # noqa: E402

OUT = ROOT / "results" / "comparability"
OUT.mkdir(parents=True, exist_ok=True)
EMB = ROOT / "results" / "embeddings"
SETTINGS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]

parts = [(pd.read_csv(EMB / f"pb_{s}_sqz_index.csv"), np.load(EMB / f"pb_{s}_sqz.npy")) for s in SETTINGS]
w = pd.concat([p[0] for p in parts], ignore_index=True)
E = np.concatenate([p[1] for p in parts])
se = pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")[["rec_id", "win", "se"]]
cl = pd.read_csv(ROOT / "results/classical/ind_paderborn_window.csv")[["rec_id", "win", "raw", "env", "cep", "sk"]]
w = w.merge(se, on=["rec_id", "win"], how="left").merge(cl, on=["rec_id", "win"], how="left")
assert len(w) == len(E) and w[["se", "raw", "env", "cep", "sk"]].notna().all().all()
X = {"sqz_emb": E, "spec_entropy": w[["se"]].values, "classical_all": w[["raw", "env", "cep", "sk"]].values}
w["cls"] = w.fault_location.map({"none": "healthy", "IR": "IR", "OR": "OR", "IR+OR": "IR+OR"})


def model(feat):
    if feat == "spec_entropy":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


def fit_predict(feat, tr, te, target):
    m = model(feat).fit(X[feat][tr.index], tr[target])
    return m, m.predict(X[feat][te.index])


rows = []


def scenario(name, tr, te, note=""):
    splits.check(tr, te, "T2" if not set(tr.bearing_id) & set(te.bearing_id) else "T1")
    for feat in X:
        # multi-class (classes present in training)
        _, pred = fit_predict(feat, tr, te, "cls")
        mf1 = f1_score(te.cls, pred, average="macro")
        # binary detection
        m = model(feat).fit(X[feat][tr.index], tr.label)
        s = m.decision_function(X[feat][te.index])
        b = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, n_boot=500)
        rows.append(dict(scenario=name, note=note, feature=feat, macro_f1=mf1, classes=" ".join(sorted(tr.cls.unique())),
                         bal_acc=b["bal_acc"], bal_lo=b["bal_acc_lo"], bal_hi=b["bal_acc_hi"], auc=b["auc"],
                         fpr=b["fpr"], tpr=b["tpr"], healthy_test=" ".join(sorted(te[te.label == 0].bearing_id.unique()))))
        print(f"[{name} {note} {feat}] macroF1 {mf1:.3f} | bal_acc {b['bal_acc']:.3f} | FPR {b['fpr']:.2f} TPR {b['tpr']:.2f}", flush=True)


# ---------------- A: Knap et al. scenarios
H = sorted(w[w.origin == "healthy"].bearing_id.unique())
noKB = w[w.cls != "IR+OR"]
art = noKB[noKB.origin == "artificial"]
nat = noKB[noKB.origin == "natural"]
scenario("provenance", pd.concat([art, noKB[noKB.bearing_id.isin(H[1:])]]), pd.concat([nat, noKB[noKB.bearing_id == "K001"]]),
         "Knap split: healthy test K001")
for h in H:
    scenario("provenance_h", pd.concat([art, noKB[noKB.bearing_id.isin([x for x in H if x != h])]]),
             pd.concat([nat, noKB[noKB.bearing_id == h]]), f"healthy test {h}")
held = ["K001", "KA30", "KI21", "KB23"]
scenario("bearing", w[~w.bearing_id.isin(held)], w[w.bearing_id.isin(held)], "Knap held-out set")
scenario("condition", w[w.condition != "N09_M07_F10"], w[w.condition == "N09_M07_F10"], "test N09_M07_F10")

# ---------------- B: fold-seed repeats at T2
base = w[w.condition == "N15_M07_F10"]
seed_rows = []
oof_seed0 = {}
for seed in [0, 1, 2]:
    for feat in X:
        s = pd.Series(np.nan, index=base.index)
        p3 = pd.Series(index=base.index, dtype=object)
        for f, tr, te in splits.t2_folds(base, 6, seed=seed):
            s[te.index] = model(feat).fit(X[feat][tr.index], tr.label).decision_function(X[feat][te.index])
            tr3, te3 = tr[tr.cls != "IR+OR"], te[te.cls != "IR+OR"]
            p3[te3.index] = model(feat).fit(X[feat][tr3.index], tr3.cls).predict(X[feat][te3.index])
        m = evaluate(base.label.values, s.values, base.bearing_id.values, threshold=0.0, n_boot=200)
        k = p3.notna()
        seed_rows.append(dict(seed=seed, feature=feat, bal_acc=m["bal_acc"], auc=m["auc"],
                              macro_f1_3class=f1_score(base.cls[k], p3[k], average="macro")))
        if seed == 0:
            oof_seed0[feat] = s.values
        print(f"[T2 seed {seed} {feat}] bal_acc {m['bal_acc']:.3f} | 3-class macroF1 {seed_rows[-1]['macro_f1_3class']:.3f}", flush=True)
sr = pd.DataFrame(seed_rows)
sr.to_csv(OUT / "t2_seeds.csv", index=False)
print(sr.groupby("feature")[["bal_acc", "auc", "macro_f1_3class"]].agg(["mean", "std"]).round(3).to_string())

# ---------------- C: paired bearing-bootstrap differences
def paired(y, sa, sb, bearing, n_boot=2000, seed=0):
    pa, pb_ = (sa >= 0).astype(int), (sb >= 0).astype(int)
    bl = pd.Series(y).groupby(bearing).first()
    hb, fb = bl.index[bl == 0].values, bl.index[bl == 1].values
    idx = {b: np.flatnonzero(bearing == b) for b in np.unique(bearing)}
    rng = np.random.default_rng(seed)
    d0 = balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb_)
    ds = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[b] for b in list(rng.choice(hb, len(hb))) + list(rng.choice(fb, len(fb)))])
        ds.append(balanced_accuracy_score(y[ii], pa[ii]) - balanced_accuracy_score(y[ii], pb_[ii]))
    ds = np.array(ds)
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))


prs = []
tr, te = splits.t0_random(base, seed=0)
t0 = {f: model(f).fit(X[f][tr.index], tr.label).decision_function(X[f][te.index]) for f in X}
for rung, scores, yy, bb in [("T0", t0, te.label.values, te.bearing_id.values),
                             ("T2", oof_seed0, base.label.values, base.bearing_id.values)]:
    for a, b in [("sqz_emb", "spec_entropy"), ("sqz_emb", "classical_all"), ("classical_all", "spec_entropy")]:
        d, lo, hi, p = paired(yy, scores[a], scores[b], bb)
        prs.append(dict(rung=rung, a=a, b=b, diff_bal_acc=d, lo=lo, hi=hi, p_two_sided=p))
        print(f"[paired {rung}] {a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}", flush=True)
pd.DataFrame(prs).to_csv(OUT / "paired_tests.csv", index=False)
pd.DataFrame(rows).to_csv(OUT / "knap_scenarios.csv", index=False)
print("saved", OUT.relative_to(ROOT))
