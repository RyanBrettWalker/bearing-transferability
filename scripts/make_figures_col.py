"""Single-column (3.35 in) versions of three figures for the IJPHM two-column template (manuscript/figs/*_col.png)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import welch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "figs"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "legend.fontsize": 6.5})
COL = {"CNN": "#1f77b4", "Spectral entropy": "#ff7f0e", "Classical": "#2ca02c"}
HATCH = {"CNN": "", "Spectral entropy": "///", "Classical": ".."}

# seeded -> natural by healthy test bearing
k = pd.read_csv(ROOT / "results/comparability/knap_scenarios.csv")
k = k[k.scenario == "provenance_h"].copy()
k["h"] = k.note.str[-4:]
H = sorted(k.h.unique())
fig, ax = plt.subplots(figsize=(3.35, 2.2))
x = np.arange(len(H))
COL["Multi-feature RF"] = "#9467bd"
HATCH["Multi-feature RF"] = "xx"
sdm = pd.read_csv(ROOT / "results/multifeature/seeded.csv")
sdm = sdm[sdm.exp == "provenance_single_healthy"].set_index("rep").bal_acc
for i, (feat, key) in enumerate((("sqz_emb", "CNN"), ("mf", "Multi-feature RF"), ("spec_entropy", "Spectral entropy"),
                                 ("classical_all", "Classical"))):
    v = [sdm[h] if feat == "mf" else k[(k.h == h) & (k.feature == feat)].bal_acc.iloc[0] for h in H]
    ax.bar(x + (i - 1.5) * 0.2, v, 0.2, color=COL[key], hatch=HATCH[key], edgecolor="white", lw=0, label=key)
ax.axhline(0.5, color="grey", lw=0.6, ls=":")
ax.set_xticks(x, H)
ax.set_xlabel("Healthy test bearing")
ax.set_ylabel("Balanced accuracy")
ax.set_ylim(0.3, 1.0)
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, handlelength=1.2)
fig.tight_layout()
fig.savefig(OUT / "fig_seeded_natural_col.png", dpi=300)

# fine-tuning curves, stacked
ft = ROOT / "results/finetune/pb_N15_M07_F10"
fold_ba, in_old = {}, False
for line in (ROOT / "results/finetune/COMPARE.md").read_text().splitlines():
    if line.startswith("### fine-tuned (old recipe)"):
        in_old = True
    elif line.startswith("### "):
        in_old = False
    elif in_old and line.startswith("| ") and line[2].isdigit():
        c = [t.strip() for t in line.strip("|").split("|")]
        fold_ba[int(c[0])] = (c[1], float(c[3]))
fig, axs = plt.subplots(2, 1, figsize=(3.35, 3.6), sharex=True)
styles = ["-", "--", "-.", ":", "-", "--"]
for f in sorted(ft.glob("fold*_curve.csv")):
    c = pd.read_csv(f)
    n = int(f.stem[4])
    hb, ba = fold_ba[n]
    axs[0].plot(c.iter, c.train_loss.rolling(3, min_periods=1).mean(), lw=0.8, ls=styles[n])
    axs[1].plot(c.iter, c.val_acc, lw=0.8, ls=styles[n], label=f"{hb}: {ba:.2f}")
axs[0].set_ylabel("Training loss")
axs[1].set_ylabel("Validation accuracy")
axs[1].set_xlabel("Iteration")
axs[1].set_ylim(0.4, 1.02)
axs[1].legend(ncol=3, loc="lower right", frameon=False, title="Healthy test bearing: held-out bal. acc.",
              title_fontsize=6.5, handlelength=1.6)
fig.tight_layout()
fig.savefig(OUT / "fig_training_curves_col.png", dpi=300)

# driveline rebuild
sys.path.insert(0, str(ROOT / "scripts"))
import io, contextlib  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()):
    from gear_rig_inspect import read_lvm, RAW  # noqa: E402
A = []
for p in sorted(RAW.glob("23Oct*.lvm")):
    d = read_lvm(p)
    f, P = welch(d.z.values - d.z.mean(), 25600, nperseg=4096)
    A.append(10 * np.log10(P))
A = np.array(A)
fig, ax = plt.subplots(figsize=(3.35, 2.1))
ax.fill_between(f / 1000, A.min(0), A.max(0), color="#1f77b4", alpha=0.4, lw=0, label="Assembly 1 (11 recordings, range)")
d = read_lvm(RAW / "26Oct0uBend49PLoadSweep_10.lvm")
f, P = welch(d.z.values - d.z.mean(), 25600, nperseg=4096)
ax.plot(f / 1000, 10 * np.log10(P), color="#d62728", lw=0.5, label="Assembly 2 (after rebuild)")
ax.set_xlim(0, 12.8)
ax.set_xlabel("Frequency (kHz)")
ax.set_ylabel("PSD (dB re 1 V$^2$/Hz)")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig_gear_rebuild_col.png", dpi=300)
print("ok")
