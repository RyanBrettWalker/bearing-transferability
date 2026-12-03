"""Automated classical indicators evaluated on the same splits and metrics as ML/DL (Reviewer 13.1).

Indicators (src/classical.py): raw (raw-spectrum harmonics), env (envelope-spectrum harmonics in
the max-kurtosis band), cep (cepstral rahmonics), sk (spectral kurtosis of that band, log10).
Each is used alone, and all four together, with a logistic-regression threshold (balanced,
standardised) learned on the training bearings only.

Two analysis units:
  window     the same 5-rotation windows as the CNN and spectral entropy
  recording  whole recordings (4 s Paderborn, 2.5-10 s CWRU), as a classical analyst would

Splits as scripts/split_inflation.py. Output: results/classical/
Usage: python scripts/classical_eval.py [compute|evaluate|all]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import splits  # noqa: E402
from classical import indicators  # noqa: E402
from data import recordings, signal, window_table  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402

OUT = ROOT / "results" / "classical"
OUT.mkdir(parents=True, exist_ok=True)
FEATS = {"raw": ["raw"], "env": ["env"], "cep": ["cep"], "sk": ["sk"], "classical_all": ["raw", "env", "cep", "sk"]}
SEED = 0


def unit_tables():
    pb = recordings("paderborn")
    cw = recordings("cwru")
    cw = cw[cw.fault_location.isin(["none", "IR", "OR"])]
    out = {}
    for ds, r, ch in [("paderborn", pb, "V1"), ("cwru", cw, "DE")]:
        w = window_table(r)
        w["channel"] = ch
        out[(ds, "window")] = w
        rec = r.copy()
        n = rec.n_vib if "n_vib" in rec else rec.n_samples
        rec = rec.assign(win=0, start=0, length=n.astype(int), channel=ch)
        out[(ds, "recording")] = rec[w.columns.intersection(rec.columns).tolist()]
    return out


def _one(args):
    rid, s, L, fs, rpm, ch, ds = args
    d = indicators(signal(rid, ch)[s:s + L], fs, rpm, ds)
    d["sk"] = np.log10(max(d.pop("env_sk"), 1e-3) + 1)
    return d


def compute():
    for (ds, unit), w in unit_tables().items():
        path = OUT / f"ind_{ds}_{unit}.csv"
        if path.exists():
            continue
        jobs = list(zip(w.rec_id, w.start, w.length, w.fs_hz, w.rpm, w.channel, [ds] * len(w)))
        with ProcessPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(_one, jobs, chunksize=64))
        w = w.reset_index(drop=True).join(pd.DataFrame(res))
        w.to_csv(path, index=False)
        print(f"computed {ds} {unit}: {len(w)} units", flush=True)


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def evaluate_all():
    rows = []

    def rec(ds, unit, feat, rung, note, te, s):
        m = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0, seed=SEED)
        rows.append(dict(dataset=ds, unit=unit, feature=feat, rung=rung, note=note, **m))

    for unit in ["window", "recording"]:
        w = pd.read_csv(OUT / f"ind_paderborn_{unit}.csv").dropna(subset=["raw", "env", "cep", "sk"]).reset_index(drop=True)
        base = w[w.condition == "N15_M07_F10"]
        others = ["N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
        for feat, cols in FEATS.items():
            fit = lambda tr: model().fit(tr[cols], tr.label)  # noqa: E731
            if unit == "window":
                tr, te = splits.t0_random(base, seed=SEED)
                rec("PB", unit, feat, "T0", "N15_M07_F10", te, fit(tr).decision_function(te[cols]))
            m_all = fit(base)
            for c in others:
                tr, te = splits.t1_condition(w, ["N15_M07_F10"], [c])
                rec("PB", unit, feat, "T1", c, te, m_all.decision_function(te[cols]))
            oof = pd.Series(np.nan, index=w.index)
            for f, tr, te in splits.t2_folds(base, 6, seed=SEED):
                held = w[w.bearing_id.isin(te.bearing_id.unique())]
                oof[held.index] = fit(tr).decision_function(held[cols])
            rec("PB", unit, feat, "T2", "N15_M07_F10, 6 bearing folds", base, oof[base.index].values)
            for c in others:
                te = w[w.condition == c]
                rec("PB", unit, feat, "T1+T2", c, te, oof[te.index].values)
            if feat == "classical_all":
                lo = np.full(len(base), np.nan)
                b2 = base.reset_index(drop=True)
                for b in b2.bearing_id.unique():
                    tr, te = splits.t2_bearing(b2, [b])
                    lo[te.index] = fit(tr).decision_function(te[cols])
                rec("PB", unit, feat, "LOBO", "N15_M07_F10", b2, lo)
                per_bearing(b2, lo, 0.0).to_csv(OUT / f"lobo_per_bearing_{unit}.csv")

        c = pd.read_csv(OUT / f"ind_cwru_{unit}.csv").dropna(subset=["raw", "env", "cep", "sk"]).reset_index(drop=True)
        for feat, cols in FEATS.items():
            fit = lambda tr: model().fit(tr[cols], tr.label)  # noqa: E731
            if unit == "window":
                tr, te = splits.t0_random(c, seed=SEED)
                rec("CWRU", unit, feat, "T0", "all loads", te, fit(tr).decision_function(te[cols]))
            oof = pd.Series(np.nan, index=c.index)
            for cond in sorted(c.condition.unique()):
                tr, te = splits.t1_condition(c, [x for x in c.condition.unique() if x != cond], [cond])
                oof[te.index] = fit(tr).decision_function(te[cols])
            rec("CWRU", unit, feat, "T1", "leave one load out", c, oof.values)
            oof = pd.Series(np.nan, index=c.index)
            healthy = c[c.label == 0]
            h3 = healthy[healthy.condition == "load3"].index
            hs = []
            for size in [7, 14, 21]:
                tf = c[(c.label == 1) & (c.extent == size)]
                tr = pd.concat([c[(c.label == 1) & (c.extent != size)], healthy[healthy.condition != "load3"]])
                m = fit(tr)
                oof[tf.index] = m.decision_function(tf[cols])
                hs.append(m.decision_function(c.loc[h3, cols]))
            oof[h3] = np.mean(hs, axis=0)
            sub = c[oof.notna()]
            rec("CWRU", unit, feat, "T2f", "faulty held out by size; healthy = load 3 only", sub, oof[sub.index].values)

    t = pd.DataFrame(rows)
    # add CNN and spectral-entropy rows (window unit) from split_inflation for side-by-side
    si = ROOT / "results/split_inflation/summary.csv"
    if si.exists():
        s = pd.read_csv(si).assign(unit="window")
        t = pd.concat([t, s[s.columns.intersection(t.columns)]], ignore_index=True)
    t.to_csv(OUT / "summary.csv", index=False)
    piv = t.pivot_table(index=["dataset", "rung", "note"], columns=["unit", "feature"], values="bal_acc", sort=False)
    piv.round(3).to_csv(OUT / "bal_acc_table.csv")
    show = piv.loc[:, [c for c in piv.columns if c[1] in ("classical_all", "env", "sqz_emb", "spec_entropy")]]
    print(show.round(2).to_string())
    for unit in ["window", "recording"]:
        p = pd.read_csv(OUT / f"lobo_per_bearing_{unit}.csv", index_col=0)
        print(f"LOBO classical_all ({unit}) wrong bearings: {p.index[~p.bearing_correct].tolist()}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("compute", "all"):
        compute()
    if what in ("evaluate", "all"):
        evaluate_all()
