"""Loaders and rotation-based windowing for CWRU and Paderborn.

Every window carries its labels and provenance (dataset, recording, physical bearing,
operating condition), so splitters can enforce separation at any level.

Usage
  python src/data.py cache        # one-off: cache every vibration signal as float32 .npy
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"


# ---------------------------------------------------------------- metadata
def recordings(dataset):
    """One row per recording with a common set of columns.

    Columns: rec_id, dataset, bearing_id, condition (operating condition), rpm, fs_hz,
    label (0 healthy, 1 faulty), fault_location, origin, extent, plus dataset extras.
    """
    if dataset == "paderborn":
        r = pd.read_csv(DATA / "paderborn" / "recordings.csv")
        r = r[r.usable].copy()
        r["rec_id"] = "PB/" + r.file.str.replace(".mat", "", regex=False)
        r["condition"] = r.setting
        r["origin"] = r.origin
        r["extent"] = r.extent_max
    elif dataset == "cwru":
        r = pd.read_csv(DATA / "cwru" / "metadata.csv").rename(columns={"label": "cw_label"})
        r["rec_id"] = "CW/" + r.file.str.replace(".mat", "", regex=False)
        r["condition"] = "load" + r.load_hp.astype(str)
        r["origin"] = np.where(r.fault_location == "none", "healthy", "artificial")
        r["fault_location"] = r.fault_location.map({"none": "none", "inner": "IR", "outer": "OR", "ball": "B"})
        r["extent"] = r.fault_diameter_mil
    elif dataset == "uored":
        r = uored_metadata()
    else:
        raise ValueError(dataset)
    r["dataset"] = dataset
    r["label"] = (r.origin != "healthy").astype(int)
    return r.reset_index(drop=True)


def uored_metadata():
    """UORED-VAFCLS (Sehri, Dumond & Bouchard 2023): 20 bearings run to natural failure, each recorded
    healthy (state 0, early files), developing fault (1, about half-life) and faulty (2, near end).
    File name {H|I|O|B|C}_{bearing}_{state}.mat; columns: acceleration (m/s2), acoustic (V),
    speed (rpm, first row only), load (N, first row only), temperature difference (C).
    A bearing's eventual fault type is fixed by its number: 1-5 inner, 6-10 outer, 11-15 ball, 16-20 cage.
    Bearings 1-5 are NSK 6203ZZ, 6-20 FAFNIR 203KD. Ball-fault bearings were run unloaded; their
    healthy recordings were made at 400 N, so healthy vs faulty is confounded with load for them."""
    cache = DATA / "uored" / "metadata.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    final = {range(1, 6): "IR", range(6, 11): "OR", range(11, 16): "B", range(16, 21): "C"}
    for f in sorted((DATA / "uored" / "raw").glob("*.mat")):
        letter, num, state = f.stem.split("_")
        num, state = int(num), int(state)
        a = loadmat(f)[f.stem]
        loc = next(v for k, v in final.items() if num in k)
        rows.append(dict(file=f.name, rec_id=f"UO/{f.stem}", bearing_id=f"U{num:02d}", state=state,
                         condition=f"state{state}", origin="healthy" if state == 0 else "natural",
                         fault_location=loc, final_fault=loc, extent=state, rpm=float(a[0, 2]),
                         load_n=float(a[0, 3]), fs_hz=42000, n_samples=a.shape[0],
                         maker="NSK 6203ZZ" if num <= 5 else "FAFNIR 203KD"))
    r = pd.DataFrame(rows)
    r.to_csv(cache, index=False)
    return r


# ---------------------------------------------------------------- signals
def _cache_path(rec_id, channel):
    return CACHE / f"{rec_id.replace('/', '__')}__{channel}.npy"


def _read_raw(rec_id, channel):
    ds, rest = rec_id.split("/", 1)
    if ds == "UO":
        return np.asarray(loadmat(DATA / "uored" / "raw" / f"{rest}.mat")[rest][:, 0], dtype=np.float32)
    if ds == "PB":
        d = loadmat(DATA / "paderborn" / "raw" / f"{rest}.mat", squeeze_me=True, struct_as_record=False)
        s = d[[k for k in d if not k.startswith("__")][0]]
        return np.asarray([y for y in s.Y if y.Name == "vibration_1"][0].Data, dtype=np.float32)
    meta = pd.read_csv(DATA / "cwru" / "metadata.csv").set_index("file")
    var = meta.loc[f"{rest}.mat", "de_var_used"]
    if channel == "FE":
        var = var.replace("_DE_", "_FE_")
    d = loadmat(DATA / "cwru" / "raw" / f"{rest}.mat")
    if var not in d:
        raise KeyError(f"{rec_id}: channel {var} not in file")
    return np.ravel(d[var]).astype(np.float32)


@lru_cache(maxsize=256)
def signal(rec_id, channel="DE"):
    """Vibration signal of one recording (float32). Paderborn has a single vibration channel."""
    if rec_id.startswith("PB/"):
        channel = "V1"
    elif rec_id.startswith("UO/"):
        channel = "ACC"
    p = _cache_path(rec_id, channel)
    if p.exists():
        return np.load(p)
    x = _read_raw(rec_id, channel)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, x)
    return x


# ---------------------------------------------------------------- windows
def window_table(recs, n_rot=5.0, overlap=0.0, max_samples=None, n_chunks=None):
    """One row per window.

    Default: windows of n_rot shaft rotations (length = round(n_rot * fs * 60 / rpm)),
    consecutive within each recording, overlap fraction `overlap` (0 = none).
    Windows never cross recordings, so splitting by recording or bearing can never
    put overlapping samples on both sides.

    Legacy mode (reproducing old MATLAB): n_chunks=N cuts the first max_samples
    samples into N equal non-overlapping chunks, like SplitData.m.
    """
    rows = []
    for r in recs.itertuples(index=False):
        n_total = int(r.n_vib) if hasattr(r, "n_vib") else int(r.n_samples)
        if max_samples:
            n_total = min(n_total, max_samples)
        if n_chunks:
            L = n_total // n_chunks
            starts = [i * L for i in range(n_chunks)]
        else:
            L = int(round(n_rot * r.fs_hz * 60.0 / r.rpm))
            step = max(1, int(round(L * (1 - overlap))))
            starts = list(range(0, n_total - L + 1, step))
        for k, s in enumerate(starts):
            rows.append((r.rec_id, k, s, L))
    w = pd.DataFrame(rows, columns=["rec_id", "win", "start", "length"])
    keep = ["rec_id", "dataset", "bearing_id", "condition", "rpm", "fs_hz", "label",
            "fault_location", "origin", "extent"] + (["rep"] if "rep" in recs else [])
    w = w.merge(recs[keep], on="rec_id", how="left")
    w["n_rot"] = w.length * w.rpm / (60.0 * w.fs_hz)
    return w


def window_data(w, channel="DE"):
    """Stack the samples of every window in table w (all windows must share a length)."""
    L = w.length.unique()
    if len(L) != 1:
        raise ValueError("windows differ in length; process per group")
    out = np.empty((len(w), int(L[0])), dtype=np.float32)
    for i, (rid, s) in enumerate(zip(w.rec_id, w.start)):
        out[i] = signal(rid, channel)[s:s + L[0]]
    return out


def iter_window_data(w, channel="DE"):
    """Yield (row, samples) for windows of any length."""
    for row in w.itertuples(index=False):
        yield row, signal(row.rec_id, channel)[row.start:row.start + row.length]


# ---------------------------------------------------------------- cache builder
def _cache_one(args):
    rid, ch = args
    try:
        signal(rid, ch)
        return None
    except Exception as e:
        return f"{rid} {ch}: {type(e).__name__} {e}"


if __name__ == "__main__" and sys.argv[1:] == ["cache"]:
    jobs = [(rid, "V1") for rid in recordings("paderborn").rec_id]
    jobs += [(rid, ch) for rid in recordings("cwru").rec_id for ch in ("DE", "FE")]
    todo = [j for j in jobs if not _cache_path(*j).exists()]
    with ProcessPoolExecutor(max_workers=6) as ex:
        errs = [e for e in ex.map(_cache_one, todo, chunksize=8) if e]
    print(f"cached {len(todo) - len(errs)} of {len(todo)} new signals; errors: {len(errs)}")
    for e in errs:
        print(" ", e)
