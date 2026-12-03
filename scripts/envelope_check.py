"""Are the faults missed by the automated classical indicators genuinely invisible, or is the band selection failing?

Paderborn N15_M07_F10, whole 4 s recordings (reps 1-3). For each bearing: BPFI/BPFO envelope harmonic ratio
(log10 peak/background, as src/classical.py) with (a) the automated SK band (2 kHz, <= 12 kHz) and (b) the best of a
grid of bands (1/2/4/8 kHz wide, centres up to 30 kHz) for the bearing's own fault type ("oracle"; uses the label,
diagnostic only). Healthy bearings get the same oracle search for both BPFI and BPFO as the reference.
Output: results/classical/envelope_check.csv, envelope_check_spectra.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, hilbert, sosfiltfilt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import classical as C  # noqa: E402
from data import recordings, signal  # noqa: E402

FS, FR = 64000.0, 25.0
F = {k: v * FR for k, v in C.ORDERS["paderborn"].items()}
GRID = [(c, bw) for bw in (1000, 2000, 4000, 8000) for c in np.arange(bw, 30000 - bw / 2 + 1, bw / 2)]


def env_spec(x, lo, hi):
    sos = butter(4, [max(lo, 10), min(hi, 0.499 * FS)], btype="band", fs=FS, output="sos")
    e = np.abs(hilbert(sosfiltfilt(sos, x))) ** 2
    return np.abs(np.fft.rfft((e - e.mean()) * np.hanning(len(x))))


def ratio(E, n, f0):
    return C._harmonic_ratio(E, FS / n, f0)


r = recordings("paderborn")
r = r[(r.condition == "N15_M07_F10") & r.usable].sort_values(["bearing_id", "rep"])
targets = ["K001", "K002", "K003", "K004", "K005", "K006", "KI05", "KI07", "KI08", "KI17", "KI21", "KA05", "KA06", "KA07", "KA30",
           "KI03", "KI18", "KA01", "KA04"]
rows, spectra = [], {}
for b in targets:
    rr = r[r.bearing_id == b].head(3)
    for _, rec in rr.iterrows():
        x = signal(rec.rec_id).astype(np.float64)
        x = x - x.mean()
        n = len(x)
        loc = rec.fault_location
        kinds = ["BPFI", "BPFO"] if loc in ("none", "IR+OR") else (["BPFI"] if loc == "IR" else ["BPFO"])
        (lo, hi), _ = C._sk_band(x, FS)
        Ea = env_spec(x, lo, hi)
        auto = max(ratio(Ea, n, F[k]) for k in kinds)
        best, bb = -np.inf, None
        for c, bw in GRID:
            E = env_spec(x, c - bw / 2, c + bw / 2)
            v = max(ratio(E, n, F[k]) for k in kinds)
            if v > best:
                best, bb, Eb = v, (c, bw), E
        rows.append(dict(bearing_id=b, rec_id=rec.rec_id, location=loc, origin=rec.origin, auto_band_khz=(lo + hi) / 2000,
                         auto_ratio=auto, oracle_ratio=best, oracle_centre_khz=bb[0] / 1000, oracle_bw_khz=bb[1] / 1000))
        if b not in spectra:
            spectra[b] = (np.fft.rfftfreq(n, 1 / FS), Eb, bb, loc)
        print(rows[-1], flush=True)

d = pd.DataFrame(rows)
d.to_csv(ROOT / "results" / "classical" / "envelope_check.csv", index=False)
print(d.groupby(["bearing_id", "location", "origin"])[["auto_ratio", "oracle_ratio"]].mean().round(2).to_string())

show = ["K001", "K005", "KI05", "KI07", "KI08", "KI17", "KI03", "KI18"]
fig, ax = plt.subplots(len(show), 1, figsize=(8, 1.6 * len(show)), sharex=True)
for a, b in zip(ax, show):
    f, E, bb, loc = spectra[b]
    k = f < 600
    a.plot(f[k], E[k] / np.median(E[k]), lw=0.7)
    for h in (1, 2, 3):
        a.axvline(h * F["BPFI"], color="r", lw=0.6, ls="--")
    a.set_ylabel(b, rotation=0, ha="right")
    a.set_title(f"best band {bb[0] / 1000:.1f} kHz, bw {bb[1] / 1000:.0f} kHz", fontsize=7, loc="right")
ax[-1].set_xlabel("Envelope frequency (Hz); red = BPFI harmonics")
fig.tight_layout()
fig.savefig(ROOT / "results" / "classical" / "envelope_check_spectra.png", dpi=130)
