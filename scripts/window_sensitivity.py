"""Window-length sensitivity (reviewer R1.3): Paderborn base setting (N15_M07_F10), windows of 2, 5 and 10 shaft
rotations (non-overlapping), T0 random windows and T2 six bearing folds (seed 0), for spectral entropy (SVM),
automated classical indicators (LR) and the multi-feature random forest. The CNN is not repeated (needs new embeddings).
Output: results/window_sensitivity/summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import splits  # noqa: E402
from classical import indicators  # noqa: E402
from data import iter_window_data, recordings, window_table  # noqa: E402
from features import spectral_entropy  # noqa: E402
from metrics import evaluate  # noqa: E402
from mf_features import NAMES, feats  # noqa: E402

OUT = ROOT / "results" / "window_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)
CL = ["raw", "env", "cep", "sk"]


def model(fam):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if fam == "mf":
        return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                                                      class_weight="balanced", n_jobs=-1, random_state=0))
    if fam == "se":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


recs = recordings("paderborn")
recs = recs[(recs.condition == "N15_M07_F10") & recs.usable]
rows = []
for n_rot in [2, 5, 10]:
    f = OUT / f"feat_{n_rot}rot.csv"
    if f.exists():
        w = pd.read_csv(f).dropna(subset=CL)
    else:
        w = window_table(recs, n_rot=n_rot)
        F = []
        for i, (r, x) in enumerate(iter_window_data(w, "V1")):
            x = np.asarray(x, dtype=np.float64)
            ind = indicators(x, r.fs_hz, r.rpm, "paderborn")
            ind["sk"] = np.log10(max(ind.pop("env_sk"), 1e-3) + 1)  # as scripts/classical_eval.py
            F.append(feats(x, r.fs_hz) + [spectral_entropy(x, r.fs_hz)] + [ind[k] for k in CL])
            if i % 5000 == 0:
                print(n_rot, i, "/", len(w), flush=True)
        w = pd.concat([w.reset_index(drop=True), pd.DataFrame(F, columns=NAMES + ["se"] + CL)], axis=1)
        w.to_csv(f, index=False)
    w = w.reset_index(drop=True)
    X = {"se": w[["se"]].values, "classical": w[CL].values, "mf": w[NAMES + ["se"] + CL].values}
    for fam in X:
        tr, te = splits.t0_random(w, seed=0)
        m = model(fam).fit(X[fam][tr.index], tr.label)
        s = m.predict_proba(X[fam][te.index])[:, 1] - 0.5 if fam == "mf" else m.decision_function(X[fam][te.index])
        r0 = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, n_boot=500)
        oof = pd.Series(np.nan, index=w.index)
        for _, trf, tef in splits.t2_folds(w, 6, seed=0):
            m = model(fam).fit(X[fam][trf.index], trf.label)
            oof[tef.index] = m.predict_proba(X[fam][tef.index])[:, 1] - 0.5 if fam == "mf" else m.decision_function(X[fam][tef.index])
        r2 = evaluate(w.label.values, oof.values, w.bearing_id.values, threshold=0.0, n_boot=500)
        rows.append(dict(n_rot=n_rot, family=fam, windows=len(w), T0=r0["bal_acc"], T2=r2["bal_acc"], T2_lo=r2["bal_acc_lo"],
                         T2_hi=r2["bal_acc_hi"], T2_auc=r2["auc"]))
        print(rows[-1], flush=True)
d = pd.DataFrame(rows)
d.to_csv(OUT / "summary.csv", index=False)
print(d.pivot_table(index="family", columns="n_rot", values=["T0", "T2"]).round(3).to_string())
