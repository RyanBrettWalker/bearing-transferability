"""Figures for the paper (written to manuscript/figs/). All values are read from results/ files.

Figures: protocol schematic (fig_protocol), separation-level ladder (fig_ladder), seeded-to-natural transfer with each
healthy bearing as the single healthy test bearing (fig_seeded_natural), fine-tuning curves (fig_training_curves), and the
in-house rig re-assembly spectra (fig_gear_rebuild; needs the rig data in data/gear_rig_raw/, available on request).
Run after split_inflation.py, classical_eval.py, comparability.py, mf_eval.py, finetune.py and finetune_compare.py.
"""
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
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
COL = {"CNN": "#1f77b4", "Multi-feature RF": "#9467bd", "Spectral entropy": "#ff7f0e", "Classical": "#2ca02c"}
MFS = pd.read_csv(ROOT / "results/multifeature/summary.csv")


def mf_val(ds, rung, note_contains):
    q = MFS[(MFS.dataset == ds) & (MFS.family == "mf") & (MFS.rung == rung) & MFS.note.astype(str).str.contains(note_contains)]
    return q.iloc[0]

# ---- Fig. P: protocol schematic (bearings x operating conditions; train / test / unused)
from matplotlib.patches import Patch, Rectangle  # noqa: E402
TR, TE, UN = "#9ecae1", "#fd8d3c", "#f0f0f0"
nb, nc = 6, 4
panels = [("T0: random windows", None), ("T1: held-out condition", "cond"), ("T2: held-out bearings", "bear"),
          ("T1+T2: both", "both")]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
for ax, (title, kind) in zip(axs, panels):
    for b in range(nb):
        for c in range(nc):
            tb, tc = b >= nb - 2, c == nc - 1
            if kind is None:
                for k in range(4):  # windows within a recording, randomly assigned
                    col = TE if (b * 7 + c * 3 + k) % 4 == 0 else TR
                    ax.add_patch(Rectangle((c + k * 0.225 + 0.05, b + 0.1), 0.2, 0.8, color=col, lw=0))
                continue
            if kind == "cond":
                col = TE if tc else TR
            elif kind == "bear":
                col = TE if tb else TR
            else:
                col = TE if (tb and tc) else (TR if not (tb or tc) else UN)
            ax.add_patch(Rectangle((c + 0.05, b + 0.1), 0.9, 0.8, color=col, lw=0))
    ax.set_xlim(0, nc)
    ax.set_ylim(0, nb)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(nc) + 0.5, ["C1", "C2", "C3", "C4"], fontsize=7)
    ax.set_yticks(np.arange(nb) + 0.5, [f"B{i + 1}" for i in range(nb)], fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8)
axs[0].set_ylabel("Physical bearing", fontsize=8)
fig.text(0.5, 0.13, "Operating condition (speed, torque, radial force)", ha="center", fontsize=8)
fig.legend(handles=[Patch(color=TR, label="Training"), Patch(color=TE, label="Test"), Patch(color=UN, label="Not used")],
           loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0.16, 1, 1))
fig.savefig(OUT / "fig_protocol.png", dpi=200)

# ---- Fig. A: transfer ladder, Paderborn (balanced accuracy, frozen CNN / SE / classical window)
s = pd.read_csv(ROOT / "results/split_inflation/summary.csv")
s = s[s.dataset == "PB"]
CLS = pd.read_csv(ROOT / "results/classical/summary.csv")
CLS = CLS[(CLS.dataset == "PB") & (CLS.unit == "window") & (CLS.feature == "classical_all")]


def cl_val(rung, note):
    q = CLS[(CLS.rung == rung) & CLS.note.astype(str).str.startswith(note or "N15_M07_F10")]
    return q.iloc[0]

rows = [("T0", "T0", None), ("T1 900 rpm", "T1", "N09_M07_F10"), ("T1 low torque", "T1", "N15_M01_F10"),
        ("T1 low force", "T1", "N15_M07_F04"), ("T2", "T2", None), ("T1+T2 900 rpm", "T1+T2", "N09_M07_F10")]
lab = ["Random\nwindows", "New speed\n(900 rpm)", "New torque", "New radial\nforce", "Unseen\nbearings", "Unseen bearings\n+ new speed"]
vals = {"CNN": [], "Multi-feature RF": [], "Spectral entropy": [], "Classical": []}
err = {"CNN": [], "Multi-feature RF": [], "Spectral entropy": []}
mf_note = {"T0": "random", "T1": None, "T2": "fold seed 0", "T1+T2": None}
for name, rung, note in rows:
    for feat, key in (("sqz_emb", "CNN"), ("spec_entropy", "Spectral entropy")):
        q = s[(s.feature == feat) & (s.rung == rung)]
        if note:
            q = q[q.note.astype(str).str.contains(note)]
        r = q.iloc[0]
        vals[key].append(r.bal_acc)
        err[key].append((r.bal_acc - r.bal_acc_lo, r.bal_acc_hi - r.bal_acc))
    r = mf_val("PB", rung, note if note else mf_note[rung])
    vals["Multi-feature RF"].append(r.bal_acc)
    err["Multi-feature RF"].append((r.bal_acc - r.bal_acc_lo, r.bal_acc_hi - r.bal_acc))
    vals["Classical"].append(cl_val(rung, note).bal_acc)
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=(7, 3))
bw = 0.2
for i, k in enumerate(vals):
    e = np.array(err[k]).T if k in err else None
    ax.bar(x + (i - 1.5) * bw, vals[k], bw, color=COL[k], label=k, yerr=e, capsize=1.5, error_kw={"lw": 0.6})
ax.axhline(0.5, color="grey", lw=0.6, ls=":")
ax.set_xticks(x, lab)
ax.set_ylim(0.4, 1.05)
ax.set_ylabel("Balanced accuracy")
ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_ladder.png", dpi=200)

# ---- Fig. B: seeded -> natural, each healthy bearing as the single healthy test bearing
k = pd.read_csv(ROOT / "results/comparability/knap_scenarios.csv")
k = k[k.scenario == "provenance_h"].copy()
k["h"] = k.note.str[-4:]
H = sorted(k.h.unique())
fig, ax = plt.subplots(figsize=(7, 2.8))
x = np.arange(len(H))
sdm = pd.read_csv(ROOT / "results/multifeature/seeded.csv")
sdm = sdm[sdm.exp == "provenance_single_healthy"].set_index("rep").bal_acc
for i, (feat, key) in enumerate((("sqz_emb", "CNN"), ("mf", "Multi-feature RF"), ("spec_entropy", "Spectral entropy"),
                                 ("classical_all", "Classical"))):
    v = [sdm[h] if feat == "mf" else k[(k.h == h) & (k.feature == feat)].bal_acc.iloc[0] for h in H]
    ax.bar(x + (i - 1.5) * 0.2, v, 0.2, color=COL[key], label=key)
ax.axhline(0.5, color="grey", lw=0.6, ls=":")
ax.set_xticks(x, [f"{h}" for h in H])
ax.set_xlabel("Healthy bearing in the test set (others in training)")
ax.set_ylabel("Balanced accuracy")
ax.set_ylim(0.3, 1.0)
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_seeded_natural.png", dpi=200)

# ---- Fig. C: fine-tuning training curves (old recipe), with held-out-bearing result per fold
ft = ROOT / "results/finetune/pb_N15_M07_F10"
comp = (ROOT / "results/finetune/COMPARE.md").read_text().splitlines()
fold_ba = {}
in_old = False
for line in comp:
    if line.startswith("### fine-tuned (old recipe)"):
        in_old = True
    elif line.startswith("### "):
        in_old = False
    elif in_old and line.startswith("| ") and line[2].isdigit():
        c = [t.strip() for t in line.strip("|").split("|")]
        fold_ba[int(c[0])] = (c[1], float(c[3]))
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
for f in sorted(ft.glob("fold*_curve.csv")):
    c = pd.read_csv(f)
    n = int(f.stem[4])
    hb, ba = fold_ba[n]
    axs[0].plot(c.iter, c.train_loss.rolling(3, min_periods=1).mean(), lw=0.8, label=f"fold {n}")
    axs[1].plot(c.iter, c.val_acc, lw=0.8, label=f"fold {n} (test {hb}: {ba:.2f})")
axs[0].set_xlabel("Iteration")
axs[0].set_ylabel("Training loss")
axs[1].set_xlabel("Iteration")
axs[1].set_ylabel("Validation accuracy\n(training bearings)")
axs[1].set_ylim(0.4, 1.02)
axs[1].legend(fontsize=6, frameon=False, loc="lower right", title="held-out bal. acc.", title_fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "fig_training_curves.png", dpi=200)

# ---- Fig. D: same healthy gear, two assemblies, 40 Hz (Z axis)
sys.path.insert(0, str(ROOT / "scripts"))
from gear_rig_inspect import read_lvm, RAW  # noqa: E402
fig, ax = plt.subplots(figsize=(7, 2.6))
A = []
for p in sorted(RAW.glob("23Oct*.lvm")):
    d = read_lvm(p)
    f, P = welch(d.z.values - d.z.mean(), 25600, nperseg=4096)
    A.append(10 * np.log10(P))
A = np.array(A)
ax.fill_between(f, A.min(0), A.max(0), color="#1f77b4", alpha=0.35, lw=0, label="Assembly 1, 11 recordings (range)")
d = read_lvm(RAW / "26Oct0uBend49PLoadSweep_10.lvm")
f, P = welch(d.z.values - d.z.mean(), 25600, nperseg=4096)
ax.plot(f, 10 * np.log10(P), color="#d62728", lw=0.7, label="Assembly 2 (after rebuild), 40 Hz")
ax.set_xlim(0, 12800)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (dB re 1 V²/Hz)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_gear_rebuild.png", dpi=200)
print("figures written to", OUT)
