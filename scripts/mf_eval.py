"""Multi-feature ML baseline (random forest on 19 hand-crafted features), evaluated on exactly the splits used for
the other families, plus per-family detection / false-alarm reporting and paired tests.

Families: CNN (frozen SqueezeNet embedding + LR), SE (spectral entropy + RBF SVM), classical (4 indicators + LR),
MF (19 features: 9 statistics, centroid, 4 band fractions, SE, 4 classical indicators + random forest, 500 trees,
min_samples_leaf 5, balanced class weights, fixed; decision score = P(faulty) - 0.5).
Splits follow scripts/split_inflation.py, comparability.py, seeded_natural.py and uored_eval.py.
Output: results/multifeature/ (summary.csv, paired_tests.csv, fa_table.csv, healthy_fa.csv, seeded.csv, NOTE inputs)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from metrics import evaluate, fmt  # noqa: E402
from data import iter_window_data, recordings  # noqa: E402
from features import spectral_entropy  # noqa: E402

OUT = ROOT / "results" / "multifeature"
EMB = ROOT / "results" / "embeddings"
MF14 = ["log_rms", "std", "peak", "kurtosis", "skewness", "crest", "shape", "impulse", "clearance", "centroid_khz",
        "band_0_2k", "band_2_5k", "band_5_10k", "band_10_20k"]
CL = ["raw", "env", "cep", "sk"]
MF = MF14 + ["se"] + CL


class RFScore:
    def __init__(self):
        self.m = make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0))

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def decision_function(self, X):
        return self.m.predict_proba(X)[:, 1] - 0.5


def model(fam):
    if fam == "mf":
        return RFScore()
    if fam == "se":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


rows, fa_rows, hfa_rows, pair_rows = [], [], [], []


def record(ds, fam, rung, note, te, s, n_boot=1000):
    m = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, n_boot=n_boot)
    rows.append(dict(dataset=ds, family=fam, rung=rung, note=note, **m))
    print(f"[{ds} {fam} {rung} {note}] {fmt(m)}", flush=True)
    return m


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


def fa_report(ds, rung, fam, te, s):
    y, pred = te.label.values, (s >= 0).astype(int)
    tpr = pred[y == 1].mean()
    fpr = pred[y == 0].mean()
    fa_rows.append(dict(dataset=ds, rung=rung, family=fam, detection_rate=tpr, false_alarm_rate=fpr,
                        auc=roc_auc_score(y, s), bal_acc=(tpr + 1 - fpr) / 2))
    for b, g in pd.Series(pred[y == 0]).groupby(te.bearing_id.values[y == 0]):
        hfa_rows.append(dict(dataset=ds, rung=rung, family=fam, bearing_id=b, false_alarm_rate=g.mean()))


# ==================================================================== Paderborn
SETS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
parts = [(pd.read_csv(EMB / f"pb_{c}_sqz_index.csv"), np.load(EMB / f"pb_{c}_sqz.npy")) for c in SETS]
w = pd.concat([p[0] for p in parts], ignore_index=True)
E = np.concatenate([p[1] for p in parts])
se = pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")[["rec_id", "win", "se"]]
cl = pd.read_csv(ROOT / "results/classical/ind_paderborn_window.csv")[["rec_id", "win"] + CL]
mf = pd.read_csv(OUT / "feat_pb.csv")
n0 = len(w)
w = w.merge(se, on=["rec_id", "win"], how="left").merge(cl, on=["rec_id", "win"], how="left").merge(mf, on=["rec_id", "win"], how="left")
assert len(w) == n0 == len(E) and w[MF].notna().all().all()
X = {"cnn": E, "se": w[["se"]].values, "classical": w[CL].values, "mf": w[MF].values}
base = w[w.condition == "N15_M07_F10"]
others = SETS[1:]

# T0 (all families, for paired tests and FA table)
tr, te = splits.t0_random(base, seed=0)
t0 = {f: model(f).fit(X[f][tr.index], tr.label).decision_function(X[f][te.index]) for f in X}
for f in X:
    record("PB", f, "T0", "random windows", te, t0[f])
    fa_report("PB", "T0", f, te, t0[f])
# T1 and T1+T2 (MF only; others in results/split_inflation)
m_all = model("mf").fit(X["mf"][base.index], base.label)
for c in others:
    tr1, te1 = splits.t1_condition(w, ["N15_M07_F10"], [c])
    record("PB", "mf", "T1", c, te1, m_all.decision_function(X["mf"][te1.index]))
# T2 over three fold seeds (all families at seed 0 for paired tests / FA; MF at all seeds)
t2 = {}
for seed in [0, 1, 2]:
    fams = list(X) if seed == 0 else ["mf"]
    for f in fams:
        oof = pd.Series(np.nan, index=w.index)
        for _, trf, tef in splits.t2_folds(base, 6, seed=seed):
            mdl = model(f).fit(X[f][trf.index], trf.label)
            oof[tef.index] = mdl.decision_function(X[f][tef.index])
            if f == "mf" and seed == 0:
                held = w[w.bearing_id.isin(tef.bearing_id.unique()) & w.condition.isin(others)]
                oof[held.index] = mdl.decision_function(X[f][held.index])
        record("PB", f, "T2", f"fold seed {seed}", base, oof[base.index].values)
        if seed == 0:
            t2[f] = oof[base.index].values
            fa_report("PB", "T2", f, base, t2[f])
            if f == "mf":
                for c in others:
                    tec = w[w.condition == c]
                    record("PB", "mf", "T1+T2", c, tec, oof[tec.index].values)
# paired tests: MF vs each other family, and the existing pairs for reference
for rung, sc, yy, bb in [("T0", t0, te.label.values, te.bearing_id.values), ("T2", t2, base.label.values, base.bearing_id.values)]:
    for a, b in [("cnn", "mf"), ("mf", "se"), ("mf", "classical"), ("cnn", "se"), ("cnn", "classical"), ("classical", "se")]:
        d0, lo, hi, p = paired(yy, sc[a], sc[b], bb)
        pair_rows.append(dict(rung=rung, a=a, b=b, diff=d0, lo=lo, hi=hi, p=p))
        print(f"[paired {rung}] {a}-{b}: {d0:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.3f}", flush=True)

# seeded -> natural (MF), as scripts/seeded_natural.py (20 healthy splits) and comparability.py (single healthy test bearing)
wb = base.copy()
H = sorted(wb[wb.origin == "healthy"].bearing_id.unique())
ART = sorted(wb[wb.origin == "artificial"].bearing_id.unique())
NAT = sorted(wb[wb.origin == "natural"].bearing_id.unique())
rng = np.random.default_rng(0)
seed_rows = []


def run_sn(train_b, test_b):
    trs, tes = wb[wb.bearing_id.isin(train_b)], wb[wb.bearing_id.isin(test_b)]
    splits.check(trs, tes, "T2")
    s = model("mf").fit(X["mf"][trs.index], trs.label).decision_function(X["mf"][tes.index])
    return evaluate(tes.label.values, s, tes.bearing_id.values, threshold=0.0, n_boot=200)


for i, htr in enumerate([list(c) for c in itertools.combinations(H, 3)]):
    hte = [h for h in H if h not in htr]
    seed_rows.append(dict(exp="A_seeded_to_natural", rep=i, **run_sn(ART + htr, NAT + hte)))
    seed_rows.append(dict(exp="B_natural_to_seeded", rep=i, **run_sn(NAT + htr, ART + hte)))
    half = list(rng.permutation(NAT))
    seed_rows.append(dict(exp="C_natural_to_natural", rep=i, **run_sn(half[:7] + htr, half[7:] + hte)))
noKB = w[w.fault_location != "IR+OR"]
artK, natK = noKB[noKB.origin == "artificial"], noKB[noKB.origin == "natural"]
for h in H:
    trs = pd.concat([artK, noKB[noKB.bearing_id.isin([x for x in H if x != h])]])
    tes = pd.concat([natK, noKB[noKB.bearing_id == h]])
    s = model("mf").fit(X["mf"][trs.index], trs.label).decision_function(X["mf"][tes.index])
    m = evaluate(tes.label.values, s, tes.bearing_id.values, threshold=0.0, n_boot=200)
    seed_rows.append(dict(exp="provenance_single_healthy", rep=h, **m))
    print(f"[provenance healthy {h}] mf bal_acc {m['bal_acc']:.3f} fpr {m['fpr']:.2f}", flush=True)
sd = pd.DataFrame(seed_rows)
sd.to_csv(OUT / "seeded.csv", index=False)
print(sd.groupby("exp")[["bal_acc", "tpr", "fpr"]].agg(["mean", "min", "max"]).round(3).to_string())

# ==================================================================== CWRU
wc = pd.read_csv(EMB / "cwru_sqz_index.csv")
clc = pd.read_csv(ROOT / "results/classical/ind_cwru_window.csv")[["rec_id", "win"] + CL]
mfc = pd.read_csv(OUT / "feat_cwru.csv")
wc["se"] = [spectral_entropy(x, r.fs_hz) for r, x in iter_window_data(wc, "DE")]
n0 = len(wc)
wc = wc.merge(clc, on=["rec_id", "win"], how="left").merge(mfc, on=["rec_id", "win"], how="left")
assert len(wc) == n0 and wc[MF].notna().all().all()
Xc = wc[MF].values
fitc = lambda d: model("mf").fit(Xc[d.index], d.label)  # noqa: E731
tr, te = splits.t0_random(wc, seed=0)
record("CWRU", "mf", "T0", "all loads", te, fitc(tr).decision_function(Xc[te.index]))
oof = pd.Series(np.nan, index=wc.index)
for c in sorted(wc.condition.unique()):
    tr, te = splits.t1_condition(wc, [x for x in wc.condition.unique() if x != c], [c])
    oof[te.index] = fitc(tr).decision_function(Xc[te.index])
record("CWRU", "mf", "T1", "leave one load out", wc, oof.values)
oof = pd.Series(np.nan, index=wc.index)
healthy = wc[wc.label == 0]
h3 = healthy[healthy.condition == "load3"].index
hs = []
for size in [7, 14, 21]:
    test_f = wc[(wc.label == 1) & (wc.extent == size)]
    tr = pd.concat([wc[(wc.label == 1) & (wc.extent != size)], healthy[healthy.condition != "load3"]])
    te = pd.concat([test_f, healthy[healthy.condition == "load3"]])
    s = fitc(tr).decision_function(Xc[te.index])
    oof[test_f.index] = s[:len(test_f)]
    hs.append(s[len(test_f):])
oof[h3] = np.mean(hs, axis=0)
sub = wc[oof.notna()]
record("CWRU", "mf", "T2f", "faulty held out by size", sub, oof[sub.index].values)

# ==================================================================== UORED (main set, window unit)
wu = pd.read_csv(ROOT / "results/uored/features_window.csv")
mfu = pd.read_csv(OUT / "feat_uored.csv")
meta = recordings("uored")[["rec_id", "final_fault", "state"]]
wu = wu.drop(columns=[c for c in ["final_fault", "state"] if c in wu]).merge(meta, on="rec_id", how="left")
wu = wu.merge(mfu.drop(columns=["log_rms"]), on=["rec_id", "win"], how="left")  # log_rms already in the UORED table
assert wu[MF].notna().all().all()
ws = wu[wu.final_fault.isin(["IR", "OR", "C"])]
Xu = wu[MF].values
hf = ws[ws.state.isin([0, 2])]
tr, te = splits.t0_random(hf, seed=0)
record("UORED", "mf", "T0", "main set", te, model("mf").fit(Xu[tr.index], tr.label).decision_function(Xu[te.index]))
oofA = pd.Series(np.nan, index=ws.index)
for _, trf, tef in splits.t2_folds(ws, 5, seed=0, strata=("final_fault",)):
    trA = trf[trf.state.isin([0, 2])]
    oofA[tef.index] = model("mf").fit(Xu[trA.index], trA.label).decision_function(Xu[tef.index])
teA = ws[ws.state.isin([0, 2]) & oofA.notna()]
record("UORED", "mf", "T2", "healthy vs faulty", teA, oofA[teA.index].values)
teB = ws[ws.state.isin([0, 1]) & oofA.notna()]
record("UORED", "mf", "T2", "healthy vs developing", teB, oofA[teB.index].values)

# ==================================================================== save
pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
pd.DataFrame(pair_rows).to_csv(OUT / "paired_tests.csv", index=False)
pd.DataFrame(fa_rows).to_csv(OUT / "fa_table.csv", index=False)
h = pd.DataFrame(hfa_rows)
h.to_csv(OUT / "healthy_fa.csv", index=False)
print("\nFA table\n" + pd.DataFrame(fa_rows).round(3).to_string(index=False))
print("\nper healthy bearing false-alarm rate (T2, window)\n" +
      h[h.rung == "T2"].pivot_table(index="bearing_id", columns="family", values="false_alarm_rate").round(2).to_string())
print("saved", OUT)
