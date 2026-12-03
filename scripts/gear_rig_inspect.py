"""Quick inspection of new gear-rig LVM files (data/gear_rig_raw): speed from tach, RMS per axis, spectral summary."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "gear_rig_raw"


def read_lvm(p):
    lines = p.read_text(errors="replace").splitlines()
    i = [k for k, s in enumerate(lines) if s.startswith("X_Value")][0]
    d = pd.read_csv(p, sep="\t", skiprows=i, usecols=[0, 1, 2, 3, 4])
    d.columns = ["t", "x", "z", "y", "tach"]
    return d


def tach_speed(tach, fs):
    s = tach - np.median(tach)
    thr = 0.5 * (np.percentile(s, 99) + np.percentile(s, 1)) if np.ptp(s) > 0.2 else None
    if thr is None:
        return np.nan, 0
    hi = s > 0.5 * np.percentile(np.abs(s), 99) * np.sign(np.percentile(s, 99) + np.percentile(s, 1) or 1)
    edges = np.flatnonzero(np.diff(hi.astype(int)) == 1)
    if len(edges) < 3:
        return np.nan, len(edges)
    return fs / np.median(np.diff(edges)), len(edges)


rows = []
for p in sorted(RAW.glob("*.lvm")):
    d = read_lvm(p)
    fs = 1 / (d.t.iloc[1] - d.t.iloc[0])
    pps, n = tach_speed(d.tach.values, fs)
    f, P = welch(d.z.values - d.z.mean(), fs, nperseg=8192)
    rows.append(dict(file=p.stem, n=len(d), fs=round(fs), tach_pulse_hz=pps, tach_edges=n,
                     tach_ptp=np.ptp(d.tach), rms_x=d.x.std(), rms_y=d.y.std(), rms_z=d.z.std(),
                     zpeak_hz=f[np.argmax(P[f > 5]) + np.sum(f <= 5)], dc_x=d.x.mean(), dc_z=d.z.mean()))
r = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(r.round(3).to_string(index=False))
r.to_csv(ROOT / "results" / "gear_rig_inspect.csv", index=False)
