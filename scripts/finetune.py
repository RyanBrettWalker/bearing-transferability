"""Fine-tune SqueezeNet 1.1 on scalograms under T2 (held-out bearing folds), as the old paper
trained (SGD momentum 0.9, lr 1e-4, mini-batch 20, 4 epochs, shuffle each epoch, ImageNet
weights, new 2-class final layer), but with validation drawn from training bearings only.

Step 1 (once): build a uint8 image cache of all windows of the subset (memmap, ~2 GB).
Step 2: for each fold, fine-tune and score the held-out bearings; log loss curves.

Usage: python scripts/finetune.py [--subset pb_N15_M07_F10] [--folds 0,1,2,3,4,5] [--epochs 4] [--limit N]
Outputs: results/finetune/<tag>/fold<k>_scores.csv, fold<k>_curve.csv, summary.csv
Resumable: finished folds are skipped.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import splits  # noqa: E402
from data import signal  # noqa: E402
from embed import windows  # noqa: E402
from metrics import evaluate, fmt, per_bearing  # noqa: E402
from scalogram import image  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
S = 227


def _img_u8(args):
    rid, s, L, fs, ch = args
    torch.set_num_threads(1)
    return np.round(image(signal(rid, ch)[s:s + L], fs) * 255).astype(np.uint8)


def build_cache(w, ch, path):
    n = len(w)
    done_flag = path.with_suffix(".done")
    mm = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.uint8, shape=(n, 3, S, S))
    if done_flag.exists():
        return mm
    jobs = list(zip(w.rec_id, w.start, w.length, w.fs_hz, [ch] * n))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for c0 in range(0, n, 512):
            mm[c0:c0 + 512] = np.stack(list(ex.map(_img_u8, jobs[c0:c0 + 512], chunksize=16)))
            print(f"images {min(c0 + 512, n)}/{n} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    mm.flush()
    done_flag.touch()
    return mm


def batches(mm, idx, bs, shuffle, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for i in range(0, len(idx), bs):
        b = np.sort(idx[i:i + bs])
        x = torch.from_numpy(mm[b].astype(np.float32) / 255.0)
        yield b, (x - MEAN) / STD


def new_model(seed):
    torch.manual_seed(seed)
    m = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Conv2d(512, 2, kernel_size=1)
    return m


def score(m, mm, idx):
    m.eval()
    out = []
    with torch.no_grad():
        for b, x in batches(mm, idx, 64, False, None):
            lo = m(x)
            out.append((lo[:, 1] - lo[:, 0]).numpy())
    return np.concatenate(out) if out else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="pb_N15_M07_F10")
    ap.add_argument("--folds", default="0,1,2,3,4,5")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: windows per bearing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balanced", action="store_true", help="class-weighted loss")
    a = ap.parse_args()
    torch.set_num_threads(8)
    w, ch = windows(a.subset)
    w = w.reset_index(drop=True)
    tag = a.subset + (f"_lim{a.limit}" if a.limit else "")
    if a.limit:
        w = w.groupby("bearing_id", group_keys=False).head(a.limit).reset_index(drop=True)
    out = ROOT / "results" / "finetune" / (tag + ("_balanced" if a.balanced else ""))
    out.mkdir(parents=True, exist_ok=True)
    w.to_csv(out / "index.csv", index=False)
    mm = build_cache(w, ch, ROOT / "data" / "cache" / f"img_{tag}.npy")
    rng = np.random.default_rng(a.seed)
    folds = list(splits.t2_folds(w, 6, seed=0))
    for k in [int(f) for f in a.folds.split(",")]:
        if (out / f"fold{k}_scores.csv").exists():
            continue
        _, tr, te = folds[k]
        fit, val, level = splits.validation_split(tr, seed=a.seed)
        m = new_model(a.seed + k)
        opt = torch.optim.SGD(m.parameters(), lr=1e-4, momentum=0.9)
        if a.balanced:  # inverse class frequency in the fitting set
            cnt = np.bincount(fit.label.values, minlength=2)
            lossf = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (2.0 * cnt), dtype=torch.float32))
        else:  # as the old paper: no class weighting
            lossf = nn.CrossEntropyLoss()
        y = torch.from_numpy(w.label.values)
        curve, it, t0 = [], 0, time.time()
        for ep in range(a.epochs):
            m.train()
            for b, x in batches(mm, fit.index.values, 20, True, rng):
                opt.zero_grad()
                loss = lossf(m(x), y[b])
                loss.backward()
                opt.step()
                it += 1
                if it % 30 == 0 or it == 1:
                    vs = score(m, mm, val.index.values[:: max(1, len(val) // 300)])
                    vy = w.label.values[val.index.values[:: max(1, len(val) // 300)]]
                    vacc = ((vs > 0).astype(int) == vy).mean()
                    curve.append(dict(epoch=ep, iter=it, train_loss=loss.item(), val_acc=float(vacc)))
                    m.train()
            print(f"fold {k} epoch {ep + 1}/{a.epochs} loss {float(loss):.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pd.DataFrame(curve).to_csv(out / f"fold{k}_curve.csv", index=False)
        s = score(m, mm, te.index.values)
        te.assign(score=s)[["rec_id", "win", "bearing_id", "label", "score"]].to_csv(out / f"fold{k}_scores.csv", index=False)
        mt = evaluate(te.label.values, s, te.bearing_id.values, threshold=0.0)
        print(f"fold {k}: {fmt(mt)}", flush=True)
    sc = [pd.read_csv(f) for f in sorted(out.glob("fold*_scores.csv"))]
    if sc:
        sc = pd.concat(sc)
        mt = evaluate(sc.label.values, sc.score.values, sc.bearing_id.values, threshold=0.0)
        pd.DataFrame([dict(folds=len(list(out.glob('fold*_scores.csv'))), **mt)]).to_csv(out / "summary.csv", index=False)
        print(f"pooled over {len(list(out.glob('fold*_scores.csv')))} folds: {fmt(mt)}")
        pbt = per_bearing(w.loc[w.set_index(['rec_id', 'win']).index.isin(sc.set_index(['rec_id', 'win']).index)]
                          .merge(sc[['rec_id', 'win', 'score']], on=['rec_id', 'win']),
                          w.merge(sc[['rec_id', 'win', 'score']], on=['rec_id', 'win']).score.values, 0.0)
        pbt.to_csv(out / "per_bearing.csv")


if __name__ == "__main__":
    main()
