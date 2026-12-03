"""Automated classical indicators (old §5.1 methods, without manual interpretation).

For each window and each candidate fault frequency (BPFO, BPFI from bearing geometry and
shaft speed), an indicator is the strength of the first 3 harmonics relative to the local
background, in log10 units. The window's indicator is the maximum over BPFO and BPFI, so
it does not need to know the fault location.

  raw  amplitude spectrum of the signal
  env  squared-envelope spectrum of the band with highest spectral kurtosis
       (2 kHz bands, half-overlapping, centres up to 11 kHz; a fast stand-in for the
       kurtogram, limited to the structural-resonance range as in Wheat et al. 2024)
  cep  real cepstrum; rahmonics at the fault periods

Geometry: Paderborn 6203 (8 balls, d 6.75 mm, pitch 28.55 mm, contact angle 0).
CWRU drive end 6205-2RS JEM SKF, published fault-frequency multiples of shaft speed.
"""
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, stft

ORDERS = {  # fault frequency / shaft frequency
    "paderborn": {"BPFO": 4 * (1 - 6.75 / 28.55), "BPFI": 4 * (1 + 6.75 / 28.55)},
    "cwru": {"BPFO": 3.5848, "BPFI": 5.4152},
    "uored": {"BPFO": 4 * (1 - 6.77 / 28.50), "BPFI": 4 * (1 + 6.77 / 28.50)},  # 6203: 8 balls, d 6.77, pitch 28.50
}
N_HARM = 3
TOL = 0.02  # relative search tolerance around each harmonic (slip, speed uncertainty)


def _harmonic_ratio(spec, df, f0, n_harm=N_HARM, tol=TOL):
    peaks = []
    for k in range(1, n_harm + 1):
        fk = k * f0
        half = max(2, int(np.ceil(tol * fk / df)))
        i = int(round(fk / df))
        if i + half >= len(spec):
            break
        peaks.append(spec[max(1, i - half):i + half + 1].max())
    lo, hi = int(0.5 * f0 / df), min(len(spec), int((n_harm + 0.5) * f0 / df))
    bg = np.median(spec[max(1, lo):hi])
    return float(np.log10(np.mean(peaks) / bg)) if peaks and bg > 0 else np.nan


F_MAX_BAND = 12000.0  # search limit for the demodulation band (structural-resonance range)


def _sk_band(x, fs, bw=2000.0, f_max=F_MAX_BAND):
    """Band (lo, hi) in Hz of width bw, centre <= f_max - bw/2, with highest mean spectral kurtosis."""
    f, _, Z = stft(x, fs=fs, nperseg=64, noverlap=32)
    p2 = np.mean(np.abs(Z) ** 2, axis=1)
    sk = np.mean(np.abs(Z) ** 4, axis=1) / (p2 ** 2 + 1e-30) - 2
    best, band = -np.inf, (bw / 2, bw * 1.5)
    for c in np.arange(bw, min(f_max, fs / 2) - bw / 2 + 1, bw / 2):
        m = (f >= c - bw / 2) & (f < c + bw / 2)
        if m.any() and sk[m].mean() > best:
            best, band = sk[m].mean(), (c - bw / 2, c + bw / 2)
    return band, float(best)


def indicators(x, fs, rpm, dataset):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    fr = rpm / 60.0
    fault_f = {k: v * fr for k, v in ORDERS[dataset].items()}
    win = np.hanning(n)
    X = np.fft.rfft(x * win)
    df = fs / n
    amp = np.abs(X)
    out = {}
    out["raw"] = max(_harmonic_ratio(amp, df, f) for f in fault_f.values())
    (lo, hi), sk = _sk_band(x, fs)
    sos = butter(4, [max(lo, 10), min(hi, 0.499 * fs)], btype="band", fs=fs, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, x))) ** 2
    E = np.abs(np.fft.rfft((env - env.mean()) * win))
    out["env"] = max(_harmonic_ratio(E, df, f) for f in fault_f.values())
    out["env_band_khz"] = (lo + hi) / 2000
    out["env_sk"] = sk
    c = np.abs(np.fft.irfft(np.log(amp ** 2 + 1e-20)))  # real cepstrum, quefrency step 1/fs
    out["cep"] = max(_harmonic_ratio(c[: n // 2], 1.0 / fs, 1.0 / f, n_harm=2, tol=0.03) for f in fault_f.values())
    return out
