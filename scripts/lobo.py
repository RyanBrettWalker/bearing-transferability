"""Section 5.2: leave-one-bearing-out on Paderborn N15_M07_F10 (all 32 bearings), plus a first
characterisation of persistent failures.

1. LOBO: for each bearing, train on the other 31, score the held-out bearing's windows.
   Features: frozen SqueezeNet embedding (logistic regression), spectral entropy (RBF SVM).
2. Healthy-bearing identity: can a classifier tell the 6 healthy bearings apart from each other,
   tested on held-out recordings (reps 1-10 train, 11-20 test)? High accuracy means bearing
   identity is strongly encoded, which is what makes held-out healthy bearings risky.
3. Per-bearing signal statistics (RMS, kurtosis, spectral entropy) and PSDs of healthy bearings.

Output: results/lobo/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import welch  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from data import signal  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402

OUT = ROOT / "results" / "lobo"
OUT.mkdir(parents=True, exist_ok=True)
w = pd.read_csv(ROOT / "results/embeddings/pb_N15_M07_F10_sqz_index.csv")
E = np.load(ROOT / "results/embeddings/pb_N15_M07_F10_sqz.npy")
n0 = len(w)
w = w.merge(pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")[["rec_id", "win", "se"]], on=["rec_id", "win"], how="left")
assert len(w) == n0 == len(E) and w.se.notna().all(), "feature table does not align with the embeddings"
X = {"sqz_emb": E, "spec_entropy": w[["se"]].values}


def model(feat):
    if feat == "sqz_emb":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


# 1. LOBO
tabs, rows = [], []
for feat in X:
    oof = np.full(len(w), np.nan)
    for b in w.bearing_id.unique():
        tr, te = splits.t2_bearing(w, [b])
        oof[te.index] = model(feat).fit(X[feat][tr.index], tr.label).decision_function(X[feat][te.index])
    m = evaluate(w.label.values, oof, w.bearing_id.values, threshold=0.0)
    rows.append(dict(feature=feat, **m))
    print(f"[LOBO {feat}] {fmt(m)}")
    t = per_bearing(w, oof, 0.0)
    t["mean_score"] = pd.Series(oof).groupby(w.bearing_id.values).mean()
    tabs.append(t.add_prefix(f"{feat}:").rename(columns={f"{feat}:{c}": c for c in ["label", "origin", "location", "extent", "windows"]}))
pd.DataFrame(rows).to_csv(OUT / "lobo_summary.csv", index=False)
pb = tabs[0].join(tabs[1][[c for c in tabs[1] if c.startswith("spec_entropy:")]])
for f in X:
    pb[f"{f}:wrong"] = ~pb[f"{f}:bearing_correct"]
pb.to_csv(OUT / "lobo_per_bearing.csv")
both = pb[pb["sqz_emb:wrong"] & pb["spec_entropy:wrong"]].index.tolist()
print("wrong (majority vote) - embedding:", pb.index[pb["sqz_emb:wrong"]].tolist(),
      "| entropy:", pb.index[pb["spec_entropy:wrong"]].tolist(), "| both:", both)

# 2. Healthy-bearing identity
h = w[w.label == 0]
tr, te = h[h.rep <= 10], h[h.rep > 10]
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(E[tr.index], tr.bearing_id)
ident = balanced_accuracy_score(te.bearing_id, clf.predict(E[te.index]))
print(f"healthy-bearing identity from embedding (6-way, held-out recordings): {ident:.3f} (chance 0.167)")

# 3. Statistics and PSDs
stats = []
fig, ax = plt.subplots(figsize=(8, 4.5))
for b in sorted(w.bearing_id.unique()):
    recs = w[w.bearing_id == b].rec_id.unique()[:5]
    x = np.concatenate([signal(r) for r in recs])
    stats.append(dict(bearing_id=b, rms=np.sqrt((x ** 2).mean()), kurtosis=kurtosis(x, fisher=False),
                      se=w[w.bearing_id == b].se.median()))
    if b.startswith("K00") or b in ["KA01", "KI04"]:
        f, p = welch(x, fs=64000, nperseg=8192)
        ax.semilogy(f / 1000, p, lw=1.4 if b == "K002" else 0.8, label=b,
                    color=None if b.startswith("K00") else "grey", ls="-" if b.startswith("K00") else "--")
ax.set(xlabel="Frequency (kHz)", ylabel="PSD (V$^2$/Hz)", title="Healthy bearings (solid) vs two faulty (dashed), N15_M07_F10")
ax.legend(ncol=4, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "psd_healthy.png", dpi=120)
st = pd.DataFrame(stats).set_index("bearing_id").join(pb[["label", "origin"]])
st.to_csv(OUT / "bearing_stats.csv")
print(st[st.label == 0].round(3).to_string())
print("faulty medians:", st[st.label == 1][["rms", "kurtosis", "se"]].median().round(3).to_dict())
pd.DataFrame([dict(healthy_identity_bal_acc=ident)]).to_csv(OUT / "healthy_identity.csv", index=False)
