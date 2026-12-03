"""Does the frozen CNN rely on content above 10 kHz? Full-band vs 10 kHz low-passed scalogram embeddings,
Paderborn N15_M07_F10: T0 random windows, T2 6 bearing folds (fold seeds 0-2), leave-one-bearing-out per-bearing
calls, seeded->natural (all healthy rotations). Frozen SqueezeNet embedding + LR (as everywhere else).
Output: results/lowpass/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from metrics import evaluate  # noqa: E402

EMB = ROOT / "results" / "embeddings"
OUT = ROOT / "results" / "lowpass"
OUT.mkdir(parents=True, exist_ok=True)

w = pd.read_csv(EMB / "pb_N15_M07_F10_sqz_index.csv")
wl = pd.read_csv(EMB / "pb_N15_M07_F10_lp10000_sqz_index.csv")
assert (w[["rec_id", "win"]].values == wl[["rec_id", "win"]].values).all()
X = {"full": np.load(EMB / "pb_N15_M07_F10_sqz.npy"), "lp10k": np.load(EMB / "pb_N15_M07_F10_lp10000_sqz.npy")}


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


rows, pb = [], []
for name, E in X.items():
    tr, te = splits.t0_random(w, seed=0)
    m = evaluate(te.label.values, lr().fit(E[tr.index], tr.label).decision_function(E[te.index]), te.bearing_id.values, 0.0, n_boot=500)
    rows.append(dict(test="T0 random windows", emb=name, bal_acc=m["bal_acc"], lo=m["bal_acc_lo"], hi=m["bal_acc_hi"]))
    for seed in [0, 1, 2]:
        s = pd.Series(np.nan, index=w.index)
        for _, tr, te in splits.t2_folds(w, 6, seed=seed):
            s[te.index] = lr().fit(E[tr.index], tr.label).decision_function(E[te.index])
        m = evaluate(w.label.values, s.values, w.bearing_id.values, 0.0, n_boot=500)
        rows.append(dict(test=f"T2 fold seed {seed}", emb=name, bal_acc=m["bal_acc"], lo=m["bal_acc_lo"], hi=m["bal_acc_hi"]))
    # leave-one-bearing-out: fraction of windows called faulty per bearing
    for b in w.bearing_id.unique():
        tr, te = w[w.bearing_id != b], w[w.bearing_id == b]
        s = lr().fit(E[tr.index], tr.label).decision_function(E[te.index])
        pb.append(dict(emb=name, bearing_id=b, label=int(te.label.iloc[0]), origin=te.origin.iloc[0], frac_faulty=float((s >= 0).mean())))
    # seeded -> natural, each healthy bearing in turn as the test healthy bearing
    H = sorted(w[w.origin == "healthy"].bearing_id.unique())
    for h in H:
        tr = w[(w.origin == "artificial") | (w.bearing_id.isin([x for x in H if x != h]))]
        te = w[(w.origin == "natural") | (w.bearing_id == h)]
        m = evaluate(te.label.values, lr().fit(E[tr.index], tr.label).decision_function(E[te.index]), te.bearing_id.values, 0.0, n_boot=200)
        rows.append(dict(test=f"seeded->natural, healthy {h}", emb=name, bal_acc=m["bal_acc"], lo=m["bal_acc_lo"], hi=m["bal_acc_hi"]))

r = pd.DataFrame(rows)
r.to_csv(OUT / "lowpass_compare.csv", index=False)
p = pd.DataFrame(pb).pivot_table(index=["bearing_id", "label", "origin"], columns="emb", values="frac_faulty").reset_index()
p.to_csv(OUT / "lobo_per_bearing.csv", index=False)
pd.set_option("display.width", 200)
print(r.pivot_table(index="test", columns="emb", values="bal_acc").round(3).to_string())
print(p.round(2).to_string(index=False))
