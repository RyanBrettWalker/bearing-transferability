"""(1) t-SNE of frozen SqueezeNet scalogram features, Paderborn base setting, plus a linear probe of bearing identity
across recordings; (2) pipeline flowchart. Output: manuscript/figs/fig_tsne.png, fig_pipeline.png,
results/tsne/bearing_probe.txt"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "manuscript" / "figs"
RES = ROOT / "results" / "tsne"
RES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans"})

w = pd.read_csv(ROOT / "results/embeddings/pb_N15_M07_F10_sqz_index.csv")
E = np.load(ROOT / "results/embeddings/pb_N15_M07_F10_sqz.npy")

# bearing-identity probe: train on some recordings of every bearing, test on other recordings (GroupKFold by recording)
probe_lines = []
for name, Xp in [("CNN embedding", E)]:
    acc = []
    for tr, te in GroupKFold(5).split(Xp, w.bearing_id, groups=w.rec_id):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Xp[tr], w.bearing_id.values[tr])
        acc.append((m.predict(Xp[te]) == w.bearing_id.values[te]).mean())
    probe_lines.append(f"{name}: bearing identity (32 classes) from unseen recordings of the same bearing: "
                       f"accuracy {np.mean(acc):.3f} (chance {1 / w.bearing_id.nunique():.3f})")
    hw = w[w.label == 0]
    acc = []
    for tr, te in GroupKFold(5).split(hw, hw.bearing_id, groups=hw.rec_id):
        ii, jj = hw.index[tr], hw.index[te]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Xp[ii], w.bearing_id[ii])
        acc.append((m.predict(Xp[jj]) == w.bearing_id[jj].values).mean())
    probe_lines.append(f"{name}: healthy-bearing identity (6 classes): accuracy {np.mean(acc):.3f} (chance 0.167)")
(RES / "bearing_probe.txt").write_text("\n".join(probe_lines) + "\n")
print("\n".join(probe_lines))

# t-SNE on a subsample: 80 windows per bearing
sub = w.groupby("bearing_id", group_keys=False).apply(lambda g: g.sample(min(80, len(g)), random_state=0))
Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
    PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(E[sub.index])))
sub = sub.assign(z1=Z[:, 0], z2=Z[:, 1])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for org, col, mk in [("artificial", "#ff7f0e", "^"), ("natural", "#2ca02c", "s"), ("healthy", "#1f77b4", "o")]:
    g = sub[sub.origin == org]
    axs[0].scatter(g.z1, g.z2, s=4, c=col, marker=mk, label=org, alpha=0.7, lw=0)
axs[0].legend(frameon=False, markerscale=2.5, loc="best")
axs[0].set_title("(a) by class", fontsize=8)
g = sub[sub.origin != "healthy"]
axs[1].scatter(g.z1, g.z2, s=3, c="#d9d9d9", lw=0, label="faulty")
cm = plt.get_cmap("tab10")
for i, b in enumerate(sorted(sub[sub.origin == "healthy"].bearing_id.unique())):
    h = sub[sub.bearing_id == b]
    axs[1].scatter(h.z1, h.z2, s=6, color=cm(i), lw=0, label=b)
axs[1].legend(frameon=False, markerscale=2.5, ncol=2, loc="best", fontsize=6.5)
axs[1].set_title("(b) healthy bearings by identity", fontsize=8)
for a in axs:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "fig_tsne.png", dpi=300)
# single-column version (panels stacked) for the two-column journal template
fig2, axs2 = plt.subplots(2, 1, figsize=(3.35, 5.4))
for src_ax, dst_ax in zip(axs, axs2):
    for coll in src_ax.collections:
        off = coll.get_offsets()
        dst_ax.scatter(off[:, 0], off[:, 1], s=2.5, c=coll.get_facecolor(), marker=coll.get_paths()[0], lw=0,
                       label=coll.get_label())
    dst_ax.set_title(src_ax.get_title(), fontsize=7.5)
    dst_ax.set_xticks([])
    dst_ax.set_yticks([])
axs2[0].legend(frameon=False, markerscale=2.5, fontsize=6.5, loc="best")
axs2[1].legend(frameon=False, markerscale=2.5, ncol=2, fontsize=6, loc="best")
fig2.tight_layout()
fig2.savefig(FIG / "fig_tsne_col.png", dpi=300)

# pipeline flowchart
fig, ax = plt.subplots(figsize=(7.0, 2.7))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")


def box(x, y, w_, h, t, fc="#f2f2f2"):
    ax.add_patch(FancyBboxPatch((x, y), w_, h, boxstyle="round,pad=0.4", fc=fc, ec="#555555", lw=0.7))
    ax.text(x + w_ / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"))


box(1, 16, 11, 8, "Vibration\nrecording")
box(16, 16, 12, 8, "Windows of\n5 shaft rotations\n(no overlap)")
arrow(12.5, 20, 15.5, 20)
rows_ = [(31, "Raw, envelope (SK band)\nand cepstral fault-\nfrequency indicators", "Logistic\nregression", "#deebf7"),
         (18, "Spectral entropy | 18 features\n(statistics, bands, SE,\nindicators)", "SVM | random\nforest", "#fee6ce"),
         (3, "Envelope -> Morlet\nscalogram -> SqueezeNet\n(frozen | fine-tuned)", "Logistic regression\n| end to end", "#e5f5e0")]
for y, t1, t2, fc in rows_:
    box(33, y, 22, 8, t1, fc)
    box(59, y, 13, 8, t2, fc)
    arrow(28.5, 20, 32.5, y + 4)
    arrow(55.5, y + 4, 58.5, y + 4)
    arrow(72.5, y + 4, 76.5, 20)
box(77, 11, 22, 18, "Evaluation on identical splits\nT0 random windows\nT1 held-out condition\nT2 held-out bearings\n\n"
                    "Balanced accuracy, detection\nand false-alarm rates, AUC;\nCIs and paired tests by\nbearing bootstrap", "#f2f2f2")
fig.tight_layout()
fig.savefig(FIG / "fig_pipeline.png", dpi=300)
print("figures saved")
