"""Frozen SqueezeNet 1.1 (ImageNet weights) embeddings of scalograms.

Each window -> scalogram (src/scalogram.py) -> ImageNet normalisation -> SqueezeNet features
-> global average pool -> 512-d vector. No fine-tuning.

Usage: python scripts/embed.py <subset> [--limit N] [--examples]
  subset: pb_<setting> (e.g. pb_N15_M07_F10) | pb_all | cwru | uored   [--lowpass HZ]
Output: results/embeddings/<subset>_sqz.npy (512-d features per window) and <subset>_sqz_index.csv (window table)
Resumable: saves in chunks and skips finished chunks.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import recordings, signal, window_table  # noqa: E402
from scalogram import image  # noqa: E402

OUT = ROOT / "results" / "embeddings"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
CHUNK = 512


def windows(subset):
    if subset.startswith("pb"):
        r = recordings("paderborn")
        if subset != "pb_all":
            r = r[r.condition == subset[3:]]
        return window_table(r), "V1"
    if subset == "uored":
        return window_table(recordings("uored")), "ACC"
    r = recordings("cwru")
    return window_table(r[r.fault_location.isin(["none", "IR", "OR"])]), "DE"


def bandlimit(x, fs, fc):
    """Zero-phase 8th-order Butterworth low-pass at fc Hz (removes the broadband floor region)."""
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(8, fc, fs=fs, output="sos"), x).astype(np.float32)


def _img(args):
    rid, s, L, fs, ch, lp = args
    torch.set_num_threads(1)
    x = signal(rid, ch)[s:s + L]
    if lp:
        x = bandlimit(x, fs, lp)
    return (image(x, fs) - MEAN) / STD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subset")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--lowpass", type=float, default=0, help="low-pass cutoff in Hz before the scalogram (0 = none)")
    a = ap.parse_args()
    w, ch = windows(a.subset)
    if a.limit:
        w = w.groupby("label", group_keys=False).apply(lambda g: g.sample(a.limit // 2, random_state=0))
    tag = f"{a.subset}{'_lim' + str(a.limit) if a.limit else ''}{'_lp' + str(int(a.lowpass)) if a.lowpass else ''}_sqz"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    w.to_csv(OUT / f"{tag}_index.csv", index=False)

    if a.examples:  # a few images to eyeball
        import matplotlib.pyplot as plt
        picks = [b for b in ["K001", "KA01", "KI01", "KA04", "KI04"] if (w.bearing_id == b).any()]
        ex = (pd.concat([w[w.bearing_id == b].head(1) for b in picks]) if picks
              else w.groupby(["fault_location", "condition"]).head(1).head(6))
        fig, ax = plt.subplots(1, len(ex), figsize=(3 * len(ex), 3.2))
        for i, r in enumerate(ex.itertuples()):
            ax[i].imshow(image(signal(r.rec_id, ch)[r.start:r.start + r.length], r.fs_hz).transpose(1, 2, 0), aspect="auto")
            ax[i].set_title(f"{r.bearing_id} ({r.origin})", fontsize=9)
            ax[i].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"{tag}_examples.png", dpi=110)
        print("saved examples")

    model = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1).features.eval()
    torch.set_num_threads(4)
    jobs = list(zip(w.rec_id, w.start, w.length, w.fs_hz, [ch] * len(w), [a.lowpass] * len(w)))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for c0 in range(0, len(jobs), CHUNK):
            part = OUT / "parts" / f"{tag}_{c0:07d}.npy"
            if part.exists():
                continue
            imgs = np.stack(list(ex.map(_img, jobs[c0:c0 + CHUNK], chunksize=16)))
            with torch.no_grad():
                emb = torch.cat([model(torch.from_numpy(imgs[i:i + 64])).mean(dim=(2, 3))
                                 for i in range(0, len(imgs), 64)]).numpy()
            np.save(part, emb.astype(np.float32))
            done = min(c0 + CHUNK, len(jobs))
            rate = done / (time.time() - t0)
            print(f"{done}/{len(jobs)} windows, {rate:.1f}/s, ~{(len(jobs) - done) / rate / 60:.0f} min left", flush=True)
    emb = np.concatenate([np.load(OUT / "parts" / f"{tag}_{c0:07d}.npy") for c0 in range(0, len(jobs), CHUNK)])
    np.save(OUT / f"{tag}.npy", emb)
    print(f"saved {emb.shape} -> {(OUT / f'{tag}.npy').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
