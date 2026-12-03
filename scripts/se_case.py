"""Section 5.5 core: why spectral entropy separates Paderborn one way and CWRU the other.

1. Paderborn N15_M07_F10, leave-one-bearing-out with three versions of spectral entropy:
   full band (0-32 kHz), band-limited (0-10 kHz, below the floor region), and floor-whitened
   (PSD divided by the window's own 15-30 kHz median before the entropy).
2. CWRU: noise floor and SE for each sensor (DE, FE), healthy vs faulty, and PSD figure.
Output: results/se_case/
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
from data import iter_window_data, recordings, signal, window_table  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402

OUT = ROOT / "results" / "se_case"
OUT.mkdir(parents=True, exist_ok=True)


def entropy(p):
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / np.log2(len(p)))


def se_variants(x, fs):
    f, p = welch(x - x.mean(), fs=fs, nperseg=2048)
    hi = (f >= 15000) & (f <= min(30000, 0.47 * fs))
    floor = np.median(p[hi]) if hi.any() else np.nan
    return dict(se_full=entropy(p), se_0_10k=entropy(p[f <= 10000]),
                se_whitened=entropy(p / floor) if hi.any() else np.nan, log_floor=np.log10(floor))


# 1. Paderborn
w = window_table(recordings("paderborn").query("condition == 'N15_M07_F10'")).reset_index(drop=True)
w = pd.concat([w, pd.DataFrame([se_variants(x, r.fs_hz) for r, x in iter_window_data(w, "V1")])], axis=1)
rows = []
for feat in ["se_full", "se_0_10k", "se_whitened", "log_floor"]:
    oof = np.full(len(w), np.nan)
    for b in w.bearing_id.unique():
        tr, te = splits.t2_bearing(w, [b])
        oof[te.index] = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")) \
            .fit(tr[[feat]], tr.label).decision_function(te[[feat]])
    m = evaluate(w.label.values, oof, w.bearing_id.values, threshold=0.0)
    wrong = per_bearing(w, oof, 0.0).query("~bearing_correct").index.tolist()
    r = np.corrcoef(w[feat], w.log_floor)[0, 1]
    rows.append(dict(dataset="PB", feature=feat, corr_with_floor=r, wrong=" ".join(wrong), **m))
    print(f"[PB LOBO {feat}] corr(floor) {r:.2f} | {fmt(m)} | wrong: {wrong}")
w.groupby("bearing_id")[["label", "se_full", "se_0_10k", "se_whitened", "log_floor"]].median().to_csv(OUT / "pb_per_bearing.csv")

# 2. CWRU
cw = recordings("cwru")
cw = cw[cw.fault_location.isin(["none", "IR", "OR"])]
wc = window_table(cw).reset_index(drop=True)
for ch in ["DE", "FE"]:
    v = pd.DataFrame([se_variants(x, r.fs_hz) for r, x in iter_window_data(wc, ch)])
    for feat in ["se_full", "se_0_10k", "se_whitened", "log_floor"]:
        auc = roc_auc_score(wc.label, v[feat])
        h, f = v[wc.label == 0][feat].median(), v[wc.label == 1][feat].median()
        rows.append(dict(dataset=f"CWRU_{ch}", feature=feat, auc_faulty_higher=auc, healthy_median=h, faulty_median=f))
        print(f"[CWRU {ch} {feat}] healthy {h:.3f} faulty {f:.3f} AUC(faulty higher) {auc:.3f}")
pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)

# PSD figure: PB healthy high-floor vs faulty, CWRU healthy vs faulty (DE and FE), load 0
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
for b, c in [("K001", "tab:green"), ("K004", "lime"), ("KA01", "tab:blue"), ("KI04", "tab:red")]:
    rid = w[w.bearing_id == b].rec_id.iloc[0]
    f, p = welch(signal(rid), fs=64000, nperseg=4096)
    ax[0].semilogy(f / 1000, p, color=c, lw=0.8, label=b)
ax[0].set(title="Paderborn (N15_M07_F10)", xlabel="kHz")
for i, ch in enumerate(["DE", "FE"]):
    for lab, c in [("Normal_0", "tab:green"), ("IR007_0", "tab:red"), ("OR007@6_0", "tab:blue")]:
        rid = cw[cw.cw_label == lab].rec_id.iloc[0]
        f, p = welch(signal(rid, ch), fs=48000, nperseg=4096)
        ax[i + 1].semilogy(f / 1000, p, color=c, lw=0.8, label=lab)
    ax[i + 1].set(title=f"CWRU {ch} sensor, load 0", xlabel="kHz")
for a in ax:
    a.legend(fontsize=7)
ax[0].set_ylabel("PSD")
fig.tight_layout()
fig.savefig(OUT / "psd_pb_vs_cwru.png", dpi=120)
print("saved", OUT.relative_to(ROOT))
