"""Exp24: MOMENT foundation-model baseline (the model exp23 could not build
on Python 3.13). Run in a dedicated Python 3.10 venv where momentfm installs
cleanly. Same healthy-only leave-one-unit-out protocol and decimated-vibration
input class as Chronos/TTM (exp23), so the three FMs are directly comparable.

Two usages of MOMENT-1-large, mirroring the two TTM arms:
  A. embedding + per-condition kNN  (the Chronos protocol)
  B. reconstruction residual        (MOMENT's native anomaly-detection mode):
     feed the window, reconstruct it, score by reconstruction MSE.

Input: 64 kHz / 16384-sample window decimated by 16 -> 1024 @ 4 kHz, first
512 samples (MOMENT's fixed input length), per-window standardized. No
envelope, no domain knowledge, no fault labels -- identical input class to
Chronos and TTM.

PRE-REGISTERED PREDICTIONS (before run):
  W24-1: best MOMENT LOO AUROC < 0.992 (below our augmented chart).
  W24-2: reported as-is against Chronos 0.940 and TTM 0.55; no prediction of
         order among the FMs.
  W24-3: MOMENT-large forward (~341M params) is far slower per window than our
         3.5 ms chart scoring and slower than Chronos 117.8 ms.
  W24-4: within-MOMENT scale sweep (small/base/large = flan-t5 small/base/large
         backbones, ~38M/109M/341M params, set via MOMENT_MODEL). Prediction:
         the family shows no monotone size->accuracy gain and the best of the
         three embedding AUROCs stays < 0.992 (the chart). No prediction of
         which size wins. Pre-registered before the small/base runs.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
MODEL = os.environ.get("MOMENT_MODEL", "AutonLab/MOMENT-1-large")
TAG = os.path.basename(MODEL.rstrip("/\\")) or "MOMENT"
SEQ = 512
torch.set_num_threads(os.cpu_count() or 8)


def _moment(task):
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained(MODEL, model_kwargs={"task_name": task})
    m.init()
    m.eval()
    return m


def _prep(Y):
    """Decimate 16x -> 1024, take first 512, standardize each window."""
    Yd = decimate(Y.astype(np.float64), 16, ftype="fir", axis=1)[:, :SEQ]
    mu = Yd.mean(1, keepdims=True)
    sd = Yd.std(1, keepdims=True) + 1e-8
    return ((Yd - mu) / sd).astype(np.float32)


def moment_features(Y, batch=64):
    """Return (embeddings [N,d], reconstruction-MSE [N], ms/window)."""
    Xn = _prep(Y)
    N = Xn.shape[0]
    mask = torch.ones(1, SEQ)
    # --- arm A: embeddings ---
    me = _moment("embedding")
    emb = []
    t0 = time.time()
    for i in range(0, N, batch):
        xb = torch.from_numpy(Xn[i:i + batch][:, None, :]).float()
        mb = mask.repeat(xb.shape[0], 1)
        with torch.no_grad():
            out = me(x_enc=xb, input_mask=mb)
        emb.append(np.asarray(out.embeddings))
    emb = np.concatenate(emb, 0).reshape(N, -1)
    ms_emb = (time.time() - t0) / N * 1000
    del me
    # --- arm B: reconstruction residual ---
    mr = _moment("reconstruction")
    res = np.empty(N, np.float32)
    for i in range(0, N, batch):
        xb = torch.from_numpy(Xn[i:i + batch][:, None, :]).float()
        mb = mask.repeat(xb.shape[0], 1)
        with torch.no_grad():
            out = mr(x_enc=xb, input_mask=mb)
        rec = np.asarray(out.reconstruction).reshape(xb.shape[0], -1)
        res[i:i + batch] = ((rec - Xn[i:i + batch]) ** 2).mean(1)
    del mr
    return emb.astype(np.float32), res, ms_emb


def main():
    print(f"MODEL={MODEL}  TAG={TAG}", flush=True)
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    emb_path = os.path.join(RESULTS, f"moment_emb_{TAG}.npy")
    res_path = os.path.join(RESULTS, f"moment_res_{TAG}.npy")
    if os.path.exists(emb_path) and os.path.exists(res_path):
        emb, res = np.load(emb_path), np.load(res_path)
        ms = float("nan")
        print(f"loaded cached MOMENT features [{TAG}]")
    else:
        emb, res, ms = moment_features(ds["Y"])
        np.save(emb_path, emb)
        np.save(res_path, res)
        print(f"MOMENT forward: {ms:.1f} ms/window (embedding arm)", flush=True)

    aur_emb, aur_res = [], []
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        # arm A: per-condition kNN in embedding space
        se = np.empty(emb.shape[0])
        for g in range(4):
            nn = NearestNeighbors(n_neighbors=5).fit(emb[tr & (cond == g)])
            mg = cond == g
            se[mg] = nn.kneighbors(emb[mg])[0].mean(1)
        aur_emb.append(roc_auc_score(y, se[evm]))
        # arm B: per-condition z-scored reconstruction residual
        s = np.empty(res.shape[0])
        for g in range(4):
            mtr = tr & (cond == g)
            mu, sd = res[mtr].mean(), res[mtr].std() + 1e-9
            s[cond == g] = (res[cond == g] - mu) / sd
        aur_res.append(roc_auc_score(y, s[evm]))

    aue, aur = np.array(aur_emb), np.array(aur_res)
    print(f"MOMENT embedding + kNN, per-cond LOO:   {aue.mean():.3f}+-{aue.std():.3f}")
    print(f"MOMENT reconstruction residual, LOO:    {aur.mean():.3f}+-{aur.std():.3f}")
    best = max(aue.mean(), aur.mean())
    print(f"\nW24-1 best-MOMENT AUROC<0.992: {best < 0.992} ({best:.3f})")
    print(f"W24-2 vs Chronos 0.940 / TTM 0.55: best={best:.3f}")
    print(f"W24-3 ms/window (embedding arm): {ms:.1f} (ours 3.5, Chronos 117.8)")

    out = dict(model=MODEL,
               moment_emb_auroc=[float(x) for x in aue],
               moment_emb_mean=float(aue.mean()), moment_emb_sd=float(aue.std()),
               moment_res_auroc=[float(x) for x in aur],
               moment_res_mean=float(aur.mean()), moment_res_sd=float(aur.std()),
               moment_ms_per_window=ms, best=float(best))
    with open(os.path.join(RESULTS, f"exp24_moment_{TAG}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved -> exp24_moment_{TAG}.json")


if __name__ == "__main__":
    main()
