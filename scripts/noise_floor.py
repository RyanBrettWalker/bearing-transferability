"""Is the healthy/faulty separation on Paderborn driven by the broadband noise floor?

Noise floor = median Welch PSD over 15-30 kHz (above the machine's content), per window.
Reports: floor per bearing; AUC of floor alone; leave-one-bearing-out with floor as the only
feature; correlation of floor with spectral entropy. Output: results/noise_floor/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import welch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from data import iter_window_data  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402

OUT = ROOT / "results" / "noise_floor"
OUT.mkdir(parents=True, exist_ok=True)
w = pd.read_csv(ROOT / "results/gate/features_D_pb_5rot.csv")
fl = []
for r, x in iter_window_data(w, "V1"):
    f, p = welch(x, fs=r.fs_hz, nperseg=2048)
    fl.append(np.log10(np.median(p[(f >= 15000) & (f <= 30000)])))
w["log_floor"] = fl
w.to_csv(OUT / "features_pb_all_settings.csv", index=False)

rows = []
for cond, g in w.groupby("condition"):
    g = g.reset_index(drop=True)
    auc = roc_auc_score(g.label, -g.log_floor)  # faulty = lower floor
    oof = np.full(len(g), np.nan)
    for b in g.bearing_id.unique():
        tr, te = splits.t2_bearing(g, [b])
        m = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")).fit(tr[["log_floor"]], tr.label)
        oof[te.index] = m.decision_function(te[["log_floor"]])
    m = evaluate(g.label.values, oof, g.bearing_id.values, threshold=0.0)
    r = np.corrcoef(g.log_floor, g.se)[0, 1]
    rows.append(dict(condition=cond, auc_floor_alone=auc, corr_floor_se=r, **{f"lobo_{k}": v for k, v in m.items()}))
    wrong = per_bearing(g, oof, 0.0).query("~bearing_correct").index.tolist()
    print(f"[{cond}] floor-alone AUC {auc:.3f}; corr(floor, SE) {r:.2f}; LOBO {fmt(m)}; wrong: {wrong}")
pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)

g = w[w.condition == "N15_M07_F10"]
t = g.groupby("bearing_id").agg(origin=("origin", "first"), log_floor=("log_floor", "median"), se=("se", "median"))
t.to_csv(OUT / "per_bearing_N15_M07_F10.csv")
fig, ax = plt.subplots(figsize=(8, 4))
col = {"healthy": "tab:green", "artificial": "tab:blue", "natural": "tab:red"}
t = t.sort_values("log_floor")
ax.bar(range(len(t)), t.log_floor - t.log_floor.min() + 0.1, bottom=t.log_floor.min() - 0.1, color=[col[o] for o in t.origin])
ax.set_xticks(range(len(t)), t.index, rotation=90, fontsize=7)
ax.set_ylabel("log10 noise floor, 15-30 kHz")
ax.set_title("Paderborn N15_M07_F10: noise floor per bearing (green healthy, blue artificial, red natural)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "floor_per_bearing.png", dpi=120)
print(t.round(2).to_string())
