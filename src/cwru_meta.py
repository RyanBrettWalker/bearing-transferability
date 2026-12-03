"""Build data/cwru/metadata.csv from the saved CWRU web pages and the .mat files.

One row per recording. 'bearing_id' identifies the physical seeded bearing:
CWRU re-used the same damaged bearing across motor loads 0-3 HP, so all loads of
e.g. IR007 share one bearing_id. All four normal recordings share one healthy bearing.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
CW = ROOT / "data" / "cwru"
LINK = re.compile(r'href="[^"]*/(\d+)\.mat"[^>]*>\s*([^<]+?)\s*</a>', re.I)
LABEL = re.compile(r"^(IR|B|OR)(\d{3})(?:@(\d+))?_(\d)$")


def parse_pages():
    rows = []
    for page in ["48k-drive-end-bearing-fault-data.html", "normal-baseline-data.html"]:
        for num, label in LINK.findall((CW / page).read_text(encoding="utf-8-sig")):
            label = label.strip().replace("&nbsp;", "")
            m = LABEL.match(label)
            if m:
                loc, dia, pos, load = m.groups()
                loc = {"IR": "inner", "B": "ball", "OR": "outer"}[loc]
                bid = f"{label.split('_')[0]}"
                rows.append(dict(file=f"{num}.mat", label=label, condition="faulty", fault_location=loc,
                                 fault_diameter_mil=int(dia), or_position=pos, load_hp=int(load), bearing_id=bid))
            elif label.lower().startswith("normal"):
                load = int(re.search(r"(\d)", label).group(1))
                rows.append(dict(file=f"{num}.mat", label=label, condition="healthy", fault_location="none",
                                 fault_diameter_mil=0, or_position=None, load_hp=load, bearing_id="NORMAL"))
    return pd.DataFrame(rows).drop_duplicates("file")


def add_signal_info(df):
    fs_list, n_list, rpm_list, var_list, use_list = [], [], [], [], []
    for f in df.file:
        d = loadmat(CW / "raw" / f)
        de = [k for k in d if k.endswith("_DE_time")]
        own = f"X{int(f.split('.')[0]):03d}_DE_time"
        # Use the channel named after the file; if absent but there is exactly one DE channel
        # (174.mat stores it as X173), use that one. Both cases are listed as quirks.
        use = own if own in d else (de[0] if len(de) == 1 else None)
        rpmk = [k for k in d if use and k.startswith(use[:4]) and k.endswith("RPM")]
        var_list.append(",".join(de))
        use_list.append(use)
        n_list.append(int(d[use].size) if use else 0)
        rpm_list.append(float(np.ravel(d[rpmk[0]])[0]) if rpmk else np.nan)
    df["de_vars"], df["de_var_used"], df["n_samples"], df["rpm_file"] = var_list, use_list, n_list, rpm_list
    # Nominal speeds from the CWRU page (approx. motor speed by load), used where the file has no RPM.
    nominal = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
    df["rpm"] = df.rpm_file.fillna(df.load_hp.map(nominal))
    # Fault recordings on this page are 48 kHz; the normal baseline files are also 48 kHz.
    df["fs_hz"] = 48000
    df["duration_s"] = df.n_samples / df.fs_hz
    return df


if __name__ == "__main__":
    df = add_signal_info(parse_pages()).sort_values(["condition", "fault_location", "fault_diameter_mil", "or_position", "load_hp"])
    out = CW / "metadata.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} recordings -> {out.relative_to(ROOT)}")
    print(df.groupby(["condition", "fault_location"]).agg(recordings=("file", "size"), bearings=("bearing_id", "nunique")).to_string())
    own = "X" + df.file.str.split(".").str[0].str.zfill(3) + "_DE_time"
    odd = df[(df.de_vars.str.count(",") > 0) | (df.de_var_used != own) | df.rpm_file.isna()]
    print(f"quirk files: {len(odd)}", "" if odd.empty else "\n" + odd[["file", "label", "de_vars", "de_var_used", "rpm_file", "rpm"]].to_string())
    print(f"duration range: {df.duration_s.min():.1f}-{df.duration_s.max():.1f} s")
