"""Self-checks for loaders, windowing, splitters and metrics. Run: python tests/test_pipeline.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import recordings, signal, window_table, window_data  # noqa: E402
import splits  # noqa: E402
from metrics import evaluate  # noqa: E402

ok = 0


def expect_raise(fn, what):
    global ok
    try:
        fn()
    except AssertionError:
        ok += 1
        return
    raise SystemExit(f"FAIL: leak not caught: {what}")


pb = recordings("paderborn")
cw = recordings("cwru")
assert len(pb) == 2559 and pb.bearing_id.nunique() == 32
assert len(cw) == 56 and (cw[cw.label == 0].bearing_id.nunique() == 1)

# windowing: 5 rotations at 1500 rpm, 64 kHz = 12,800 samples; 900 rpm = 21,333
w = window_table(pb)
L = w.groupby("condition").length.first().to_dict()
assert L["N15_M07_F10"] == 12800 and L["N09_M07_F10"] == 21333, L
assert np.allclose(w.n_rot, 5, atol=0.01)
wc = window_table(cw)
assert abs(wc.n_rot - 5).max() < 0.01
# windows stay inside their recording and do not overlap
assert (w.start + w.length <= w.rec_id.map(pb.set_index("rec_id").n_vib)).all()
r0 = w[w.condition == "N15_M07_F10"].rec_id.iloc[0]
x = window_data(w[w.rec_id == r0].head(3))
assert x.shape == (3, 12800) and np.array_equal(x[1], signal(r0)[12800:25600])
ok += 1

# legacy chunking reproduces SplitData.m on 250,000 samples / 15
wl = window_table(pb.head(1), max_samples=250000, n_chunks=15)
assert len(wl) == 15 and wl.length.iloc[0] == 16666
ok += 1

w15 = w[w.condition == "N15_M07_F10"]
tr, te = splits.t0_random(w15, seed=1)
rep = splits.check(tr, te, "T0")
assert rep["shared_bearings"] == 32 and rep["overlapping_windows"] == 0
tr, te = splits.t1_condition(w, ["N15_M07_F10"], ["N09_M07_F10"])
tr, te = splits.t2_bearing(w15, ["K002", "KA22"])
assert set(te.bearing_id) == {"K002", "KA22"}
seen = []
for f, tr, te in splits.t2_folds(w15, 6, seed=0):
    d = splits.describe(te)
    assert d["healthy_bearings"] == 1, d  # 6 healthy bearings dealt over 6 folds
    seen += list(te.bearing_id.unique())
assert sorted(seen) == sorted(w15.bearing_id.unique())
ok += 1

# deliberate leaks must raise
expect_raise(lambda: splits.check(w15[w15.bearing_id == "KA22"], w15[w15.bearing_id == "KA22"].iloc[:5], "T2"),
             "same bearing both sides under T2")
expect_raise(lambda: splits.check(w15, w15.iloc[:3], "T0"), "identical windows")
wo = window_table(pb[pb.bearing_id == "K001"].head(2), overlap=0.5)
expect_raise(lambda: splits.t0_random(wo, seed=0), "50%-overlap windows straddling train/test")
expect_raise(lambda: splits.check(w[w.condition == "N15_M07_F10"], w[w.condition.isin(["N15_M07_F10", "N09_M07_F10"])], "T1"),
             "shared condition under T1")

# validation stays inside training bearings
tr, te = splits.t2_bearing(w15, ["K002", "KA22"])
fit, val, level = splits.validation_split(tr, seed=0)
assert level == "bearing_id" and not (set(val.bearing_id) & set(fit.bearing_id)) and not (set(val.bearing_id) & set(te.bearing_id))
ok += 1

# metrics: perfect scorer, all-faulty scorer
y = te.label.values
m = evaluate(y, y.astype(float), te.bearing_id.values, n_boot=200)
assert m["bal_acc"] == 1 and m["auc"] == 1 and m["fpr_at_tpr"] == 0
m = evaluate(y, np.ones(len(y)), te.bearing_id.values, n_boot=200)
assert m["bal_acc"] == 0.5 and m["acc"] == m["all_faulty_acc"]
ok += 1
print(f"all {ok} checks passed")
