"""Build Paderborn metadata from the per-bearing PDFs and the .mat recordings.

Outputs
  data/paderborn/bearings.csv    one row per bearing (32), parsed from <ID>/<ID>.pdf
  data/paderborn/recordings.csv  one row per recording (2,560): setting, repetition, vibration length
"""
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from pypdf import PdfReader
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
PB = ROOT / "data" / "paderborn"
RAW = PB / "raw"
FS = 64000
SETTINGS = {  # code: (speed rpm, load torque Nm, radial force N)
    "N15_M07_F10": (1500, 0.7, 1000),
    "N09_M07_F10": (900, 0.7, 1000),
    "N15_M01_F10": (1500, 0.1, 1000),
    "N15_M07_F04": (1500, 0.7, 400),
}
# Published bearing table (Lessmeier et al. 2016), used only as a cross-check of the PDF parse.
EXPECTED = {
    **{f"K00{i}": ("healthy", "none", 0) for i in range(1, 7)},
    "KA01": ("artificial", "OR", 1), "KA03": ("artificial", "OR", 2), "KA05": ("artificial", "OR", 1),
    "KA06": ("artificial", "OR", 2), "KA07": ("artificial", "OR", 1), "KA08": ("artificial", "OR", 2),
    "KA09": ("artificial", "OR", 2), "KI01": ("artificial", "IR", 1), "KI03": ("artificial", "IR", 1),
    "KI05": ("artificial", "IR", 1), "KI07": ("artificial", "IR", 2), "KI08": ("artificial", "IR", 2),
    "KA04": ("natural", "OR", 1), "KA15": ("natural", "OR", 1), "KA16": ("natural", "OR", 2),
    "KA22": ("natural", "OR", 1), "KA30": ("natural", "OR", 1), "KB23": ("natural", "IR+OR", 2),
    "KB24": ("natural", "IR+OR", 3), "KB27": ("natural", "IR+OR", 1), "KI04": ("natural", "IR", 1),
    "KI14": ("natural", "IR", 1), "KI16": ("natural", "IR", 3), "KI17": ("natural", "IR", 1),
    "KI18": ("natural", "IR", 2), "KI21": ("natural", "IR", 1),
}


def grab(pat, text):
    m = re.search(pat, text)
    return m.group(1).strip() if m else ""


def parse_pdf(bid):
    pages = PdfReader(RAW / bid / f"{bid}.pdf").pages
    t = " ".join(" ".join(p.extract_text() for p in pages).split())
    row = dict(bearing_id=bid,
               manufacturer=grab(r"Manufacturer - (\S+) Application", t),
               lifetime=grab(r"Lifetime h(?::min)? (\S+)", t),
               n_damages=grab(r"Number of damages (\d+)", t))
    if not bid.startswith("K00"):
        comps = grab(r"Component (.*?) Position of damage", t).split()
        extents = [int(x) for x in grab(r"Extent of damage (.*?) Width", t).split() if x.isdigit()]
        method = grab(r"Damage method (.*?) Cause of damage", t)
        row.update(components="+".join(sorted(set(comps))),
                   extent_max=max(extents) if extents else None,
                   extents=" ".join(map(str, extents)),
                   symptom=grab(r"Symptom (.*?) Damage location", t),
                   damage_method=method,
                   characteristic=grab(r"Characteristic of damage (.*?) Damage occurrence", t),
                   origin="natural" if "lifetime" in method.lower() else "artificial")
    else:
        row.update(components="none", extent_max=0, origin="healthy")
    return row


def rec_info(path):
    try:
        d = loadmat(path, squeeze_me=True, struct_as_record=False)
        s = d[[k for k in d if not k.startswith("__")][0]]
        vib = [y for y in s.Y if y.Name == "vibration_1"]
        return path.name, int(vib[0].Data.size) if vib else -1, ""
    except Exception as e:  # unreadable file
        return path.name, -1, type(e).__name__


if __name__ == "__main__":
    ids = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    b = pd.DataFrame([parse_pdf(i) for i in ids])
    # 'AR' in the KA08 PDF is German 'Aussenring' = outer ring.
    b["components_pdf"] = b.components.str.replace("AR", "OR")
    # Class label follows the published table. KI04 and KI14 also carry secondary OR particle
    # indentations (extent n/a) per their PDFs; kept in components_pdf and note.
    b["fault_location"] = b.bearing_id.map(lambda i: EXPECTED[i][1])
    b["note"] = ""
    b.loc[b.components_pdf != b.fault_location, "note"] = "PDF lists extra damage: " + b.components_pdf
    b = b.drop(columns="components")
    b.to_csv(PB / "bearings.csv", index=False)
    print(f"{len(b)} bearings -> data/paderborn/bearings.csv")
    print(b.groupby(["origin", "fault_location"]).size().to_string())
    mism = [(r.bearing_id, (r.origin, r.extent_max), EXPECTED[r.bearing_id][::2])
            for r in b.itertuples() if (r.origin, r.extent_max) != EXPECTED[r.bearing_id][::2]]
    print("origin/extent mismatches vs published table:", mism if mism else "none")
    print("notes:", b.loc[b.note != "", ["bearing_id", "note"]].values.tolist())

    files = sorted(RAW.glob("*/*.mat"))
    with ProcessPoolExecutor(max_workers=6) as ex:
        info = list(ex.map(rec_info, files, chunksize=16))
    rows = []
    for f, (name, n, err) in zip(files, info):
        m = re.match(r"(N\d\d_M\d\d_F\d\d)_(\w+?)_(\d+)\.mat", name)
        setting, bid, rep = m.groups()
        rpm, torque, force = SETTINGS[setting]
        rows.append(dict(file=f"{bid}/{name}", bearing_id=bid, setting=setting, rep=int(rep), rpm=rpm,
                         torque_nm=torque, radial_force_n=force, fs_hz=FS, n_vib=n, error=err))
    r = pd.DataFrame(rows).merge(b[["bearing_id", "origin", "fault_location", "extent_max"]], on="bearing_id")
    r["usable"] = r.n_vib > 0  # KA08/N15_M01_F10_KA08_2.mat is internally corrupt in the source archive
    r.to_csv(PB / "recordings.csv", index=False)
    bad = r[r.n_vib < 0]
    print(f"{len(r)} recordings -> data/paderborn/recordings.csv; unreadable: {len(bad)}")
    print("per setting:", r.groupby("setting").size().to_dict())
    print("vibration length (samples):", r[r.n_vib > 0].n_vib.describe()[["min", "50%", "max"]].astype(int).to_dict())
    if len(bad):
        print(bad[["file", "error"]].to_string())
