"""Multi-feature ML baseline, step 1: per-window hand-crafted features for the same windows as the CNN embeddings.

Features (14 computed here; joined later with spectral entropy and the 4 classical indicators = 19 in total):
  9 time-domain statistics (src/features.py STAT_NAMES; rms enters as log10),
  spectral centroid (kHz) and fraction of power in 0-2, 2-5, 5-10 and 10-20 kHz (Welch, Hann, 2048).
Output: results/multifeature/feat_{pb,cwru,uored}.csv  (rec_id, win, features)
Usage: python scripts/mf_features.py [pb|cwru|uored|all] [--limit N]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import iter_window_data  # noqa: E402
from features import STAT_NAMES, stat_features  # noqa: E402

OUT = ROOT / "results" / "multifeature"
OUT.mkdir(parents=True, exist_ok=True)
EMB = ROOT / "results" / "embeddings"
BANDS = [(0, 2000), (2000, 5000), (5000, 10000), (10000, 20000)]
NAMES = [("log_rms" if n == "rms" else n) for n in STAT_NAMES] + ["centroid_khz"] + [f"band_{a // 1000}_{b // 1000}k" for a, b in BANDS]


def feats(x, fs):
    s = stat_features(x)
    s[0] = np.log10(s[0] + 1e-12)
    f, p = welch(x - x.mean(), fs=fs, nperseg=min(2048, len(x)), window="hann")
    tot = p.sum() + 1e-30
    cen = float((f * p).sum() / tot) / 1000
    bands = [float(p[(f >= a) & (f < b)].sum() / tot) for a, b in BANDS]
    return s + [cen] + bands


def run(name, w, channel, limit=0):
    if limit:
        w = w.groupby("bearing_id", group_keys=False).head(limit)
    rows = []
    for i, (r, x) in enumerate(iter_window_data(w, channel)):
        rows.append([r.rec_id, r.win] + feats(np.asarray(x, dtype=np.float64), r.fs_hz))
        if i % 5000 == 0:
            print(name, i, "/", len(w), flush=True)
    d = pd.DataFrame(rows, columns=["rec_id", "win"] + NAMES)
    d.to_csv(OUT / f"feat_{name}{'_lim' if limit else ''}.csv", index=False)
    print(name, "done", d.shape, flush=True)
    return d


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    if which in ("pb", "all"):
        w = pd.concat([pd.read_csv(EMB / f"pb_{c}_sqz_index.csv") for c in
                       ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]], ignore_index=True)
        run("pb", w, "V1", limit)
    if which in ("cwru", "all"):
        run("cwru", pd.read_csv(EMB / "cwru_sqz_index.csv"), "DE", limit)
    if which in ("uored", "all"):
        run("uored", pd.read_csv(EMB / "uored_sqz_index.csv"), "ACC", limit)
