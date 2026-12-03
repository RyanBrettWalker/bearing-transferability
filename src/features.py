"""Hand-crafted window features.

spectral_entropy: normalised Shannon entropy of the window's power spectrum, as MATLAB
pentropy(x, fs, 'Instantaneous', false) with default scaling (divide by log2 of the number
of frequency bins). MATLAB estimates the spectrum with pspectrum; Welch (Hann) is used here,
so absolute values differ slightly while the ordering of signals should not.
"""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew


def spectral_entropy(x, fs, nperseg=2048):
    _, p = welch(x - x.mean(), fs=fs, nperseg=min(nperseg, len(x)), window="hann")
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / np.log2(len(p)))


STAT_NAMES = ["rms", "std", "peak", "kurtosis", "skewness", "crest", "shape", "impulse", "clearance"]


def stat_features(x):
    """Standard time-domain condition indicators (no TSA, so no FM0/FM4/NA4/M6A/M8A)."""
    x = x - x.mean()
    a = np.abs(x)
    rms = np.sqrt((x ** 2).mean())
    pk = a.max()
    return [rms, x.std(), pk, kurtosis(x, fisher=False), skew(x), pk / rms, rms / a.mean(),
            pk / a.mean(), pk / (np.sqrt(a).mean() ** 2)]


def compute(w, which, channel="DE"):
    """Feature matrix for window table w. which: 'se' or 'stat' or 'stat+se'."""
    from data import iter_window_data
    rows = []
    for row, x in iter_window_data(w, channel):
        f = []
        if "stat" in which:
            f += stat_features(x)
        if "se" in which:
            f.append(spectral_entropy(x, row.fs_hz))
        rows.append(f)
    return np.asarray(rows)
