"""Scalogram images following the old MATLAB recipe (SignaltoScalogram.m):

  sig = envelope(x)                      Hilbert envelope magnitude
  cfs = abs(cwt(sig, 'amor', 1/fs))      analytic Morlet (omega0 = 6), L1-normalised
  img = ind2rgb(round(rescale(flip(cfs), 0, 255)), jet(320))
  imresize(img, [227 227])

Differences from MATLAB, stated in the paper: frequency grid is 10 voices per octave from
f_min = 8 cycles per window to 0.45 fs (MATLAB derives its own bounds); bilinear resize;
images are not JPEG-compressed.
"""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from scipy.signal import hilbert

OMEGA0 = 6.0
JET320 = colormaps["jet"].resampled(320)(np.arange(320))[:, :3].astype(np.float32)


def freqs(n, fs, voices=10, cycles=8, fmax_frac=0.45):
    fmin = cycles * fs / n
    n_oct = np.log2(fmax_frac * fs / fmin)
    return fmin * 2.0 ** (np.arange(int(n_oct * voices) + 1) / voices)  # low -> high


def cwt_morlet(sig, fs, f):
    """|CWT| with analytic Morlet; rows ordered as f (low -> high frequency)."""
    n = len(sig)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.fft(sig - sig.mean(), nfft)
    w = 2 * np.pi * np.fft.fftfreq(nfft)  # rad/sample
    scales = OMEGA0 * fs / (2 * np.pi * f)  # samples
    sw = scales[:, None] * w[None, :]
    psi = np.where(w[None, :] > 0, 2.0 * np.exp(-0.5 * (sw - OMEGA0) ** 2), 0.0)  # L1 norm: peak 2
    return np.abs(np.fft.ifft(X[None, :] * psi, axis=1)[:, :n])


def image(x, fs, size=227):
    """RGB scalogram, float32 array (3, size, size) in [0, 1]."""
    env = np.abs(hilbert(x.astype(np.float64)))
    c = cwt_morlet(env, fs, freqs(len(x), fs))  # row 0 = lowest freq, as MATLAB flip(cfs)
    c = np.round(255 * (c - c.min()) / (c.max() - c.min() + 1e-12)).astype(int)
    rgb = JET320[np.clip(c, 0, 319)]  # (rows, n, 3); MATLAB index 0 and 1 both map to the first colour
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0].numpy()
