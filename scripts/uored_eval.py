"""UORED-VAFCLS: held-out-bearing comparison of method families, plus a developing-fault check.

Binary healthy vs faulty only (multi-class is confounded: inner-race bearings are a different make,
ball-fault bearings were run unloaded). Main set excludes the ball-fault bearings (their healthy
recordings are at 400 N, faulty at 0 N); the all-20 set is reported as a sensitivity check.

A  healthy (state 0) vs faulty (state 2): T0 random windows; T2 bearing folds (5 folds, one bearing
   of each eventual fault type per fold).
B  developing fault: train states 0 vs 2 on training bearings; test held-out bearings' state 0
   vs state 1 (half-life), i.e. early detection of a fault never seen at that stage.
Features: frozen SqueezeNet embedding (LR), spectral entropy (SVM), classical indicators (LR,
window and whole-recording units), and RMS alone (LR) as a trivial amplitude baseline.
Output: results/uored/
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
from classical import indicators  # noqa: E402
from data import recordings, signal  # noqa: E402
from features import spectral_entropy  # noqa: E402
from metrics import evaluate, fmt  # noqa: E402

OUT = ROOT / "results" / "uored"
OUT.mkdir(parents=True, exist_ok=True)


def _feat(args):
    rid, s, L, fs, rpm = args
    x = signal(rid)[s:s + L]
    d = indicators(x, fs, rpm, "uored")
    d["sk"] = np.log10(max(d.pop("env_sk"), 1e-3) + 1)
    d["se"] = spectral_entropy(x, fs)
    d["log_rms"] = float(np.log10(np.sqrt(np.mean((x - x.mean()) ** 2))))
    return d


def features_for(w):
    # sequential: the dataset is small, and a process pool would re-run this top-level script on Windows
    jobs = list(zip(w.rec_id, w.start, w.length, w.fs_hz, w.rpm))
    return w.reset_index(drop=True).join(pd.DataFrame([_feat(j) for j in jobs]))


def model(feat):
    if feat == "spec_entropy":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


COLS = {"spec_entropy": ["se"], "classical_all": ["raw", "env", "cep", "sk"], "rms_only": ["log_rms"]}

# windows + embeddings
w = pd.read_csv(ROOT / "results/embeddings/uored_sqz_index.csv")
E = np.load(ROOT / "results/embeddings/uored_sqz.npy")
fw = OUT / "features_window.csv"
if fw.exists():
    w = pd.read_csv(fw)
else:
    w = features_for(w)
    w.to_csv(fw, index=False)
assert len(w) == len(E)
meta = recordings("uored")[["rec_id", "final_fault", "state", "load_n"]]
w = w.drop(columns=[c for c in ["final_fault", "state", "load_n"] if c in w]).merge(meta, on="rec_id", how="left")
fr = OUT / "features_recording.csv"
if fr.exists():
    rec = pd.read_csv(fr)
else:
    r = recordings("uored")
    rec = features_for(r.assign(win=0, start=0, length=r.n_samples))
    rec.to_csv(fr, index=False)


def X_of(feat, d):
    return E[d.index] if feat == "sqz_emb" else d[COLS[feat]].values


rows = []


def record(setname, task, rung, unit, feat, te, s):
    m = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, n_boot=1000)
    rows.append(dict(set=setname, task=task, rung=rung, unit=unit, feature=feat, **m))
    print(f"[{setname} {task} {rung} {unit} {feat}] {fmt(m)}", flush=True)


for setname, keep in [("main_no_ball", ["IR", "OR", "C"]), ("all20", ["IR", "OR", "C", "B"])]:
    ws = w[w.final_fault.isin(keep)]
    rs = rec[rec.final_fault.isin(keep)].reset_index(drop=True)
    nf = 5
    for unit, d, feats in [("window", ws, ["sqz_emb", "spec_entropy", "classical_all", "rms_only"]),
                           ("recording", rs, ["classical_all", "spec_entropy", "rms_only"])]:
        hf = d[d.state.isin([0, 2])]
        for feat in feats:
            if unit == "window":
                tr, te = splits.t0_random(hf, seed=0)
                record(setname, "healthy_vs_faulty", "T0", unit, feat, te,
                       model(feat).fit(X_of(feat, tr), tr.label).decision_function(X_of(feat, te)))
            oofA = pd.Series(np.nan, index=d.index)
            oofB = pd.Series(np.nan, index=d.index)
            for f, tr, te in splits.t2_folds(d, nf, seed=0, strata=("final_fault",)):
                trA = tr[tr.state.isin([0, 2])]
                if trA.label.nunique() < 2:
                    continue
                m = model(feat).fit(X_of(feat, trA), trA.label)
                oofA[te.index] = m.decision_function(X_of(feat, te))
            teA = d[d.state.isin([0, 2]) & oofA.notna()]
            record(setname, "healthy_vs_faulty", "T2", unit, feat, teA, oofA[teA.index].values)
            teB = d[d.state.isin([0, 1]) & oofA.notna()]
            record(setname, "healthy_vs_developing", "T2", unit, feat, teB, oofA[teB.index].values)

t = pd.DataFrame(rows)
t.to_csv(OUT / "summary.csv", index=False)
piv = t.pivot_table(index=["set", "task", "rung", "unit"], columns="feature", values="bal_acc", sort=False)
print("\n" + piv.round(3).to_string())
print("\nTPR (developing windows flagged) at T2, window unit:")
print(t[(t.task == "healthy_vs_developing") & (t.unit == "window")].pivot_table(index="set", columns="feature", values="tpr").round(2).to_string())
