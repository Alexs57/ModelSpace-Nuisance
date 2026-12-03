"""Exp23: modern time-series foundation-model baselines.

Chronos-T5 (2024) is one FM baseline; a single FM baseline is thin, so
we add IBM Granite TinyTimeMixer (TTM, 2024/25), a forecasting
FM, as a forecast-RESIDUAL detector under the identical healthy-only
leave-one-unit-out protocol: feed the model a window's decimated context,
forecast the horizon, and score the window by the forecast error -- a
fault makes the series harder to predict. Same input class as Chronos
(decimated raw vibration, no envelope/domain knowledge injected),
scored per condition like the other per-cond baselines.

Exclusions (reported honestly, as a baseline-availability table):
  MOMENT (momentfm): build fails on Python 3.13 (pkgutil.ImpImporter
    removed; package setup incompatible) -- not runnable in this env.
  UniFault / TimeRadar / ChronosAD: no public runnable weights/package
    at submission time -- cited, not reproduced.

PRE-REGISTERED PREDICTIONS (before run):
  W23-1: TTM forecast-residual LOO AUROC < 0.95 (a generic forecasting
         FM on decimated vibration is weaker than our 0.992).
  W23-2: TTM sits below the augmented chart (0.992) and below W1
         amplitude (0.971); it is coverage, not a win. We do not
         predict its order vs Chronos (0.940) -- reported as-is.
  W23-3: TTM per-window inference > 20x slower than our chart scoring
         (neural forward pass vs covariance distance).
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
torch.set_num_threads(os.cpu_count() or 8)
CTX, HOR = 512, 96


def ttm_residuals(Y, batch=128):
    """Per-window forecast residual using TTM r2 (context 512, horizon 96).
    Decimate 64 kHz window (16384) by 16 -> 1024 @ 4 kHz; context = first
    512, horizon = next 96; residual = RMSE(forecast, actual)."""
    from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
    m = TinyTimeMixerForPrediction.from_pretrained(
        "ibm-granite/granite-timeseries-ttm-r2")
    m.eval()
    Yd = decimate(Y.astype(np.float64), 16, ftype="fir", axis=1)
    ctx = Yd[:, :CTX]
    actual = Yd[:, CTX:CTX + HOR]
    # standardize each window's context (forecasting FMs expect scaled)
    mu = ctx.mean(1, keepdims=True)
    sd = ctx.std(1, keepdims=True) + 1e-8
    ctx_n = (ctx - mu) / sd
    act_n = (actual - mu) / sd
    res = np.empty(Y.shape[0])
    emb = np.empty((Y.shape[0], 192), np.float32)
    t0 = time.time()
    for i in range(0, Y.shape[0], batch):
        xb = torch.from_numpy(ctx_n[i:i + batch, :, None]).float()
        with torch.no_grad():
            out = m(past_values=xb, output_hidden_states=True)
            res[i:i + batch] = np.sqrt(
                ((out.prediction_outputs[:, :, 0].numpy()
                  - act_n[i:i + batch]) ** 2).mean(1))
            # backbone embedding: (b,1,patches,192) -> mean over patches
            h = out.backbone_hidden_state[:, 0].mean(1).numpy()
        emb[i:i + batch] = h
    ms = (time.time() - t0) / Y.shape[0] * 1000
    return res, emb, ms


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    res_path = os.path.join(RESULTS, "ttm_residual.npy")
    emb_path = os.path.join(RESULTS, "ttm_emb.npy")
    if os.path.exists(res_path) and os.path.exists(emb_path):
        res, emb = np.load(res_path), np.load(emb_path)
        ms = float("nan")
        print("loaded cached TTM residuals + embeddings")
    else:
        res, emb, ms = ttm_residuals(ds["Y"])
        np.save(res_path, res)
        np.save(emb_path, emb)
        print(f"TTM forward: {ms:.1f} ms/window", flush=True)

    # arm A: per-condition z-scored forecast residual
    # arm B: per-condition kNN distance in TTM embedding space (Chronos protocol)
    aur_res, aur_emb = [], []
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        s = np.empty(res.shape[0])
        for g in range(4):
            mtr = tr & (cond == g)
            mu, sd = res[mtr].mean(), res[mtr].std() + 1e-9
            s[cond == g] = (res[cond == g] - mu) / sd
        aur_res.append(roc_auc_score(y, s[evm]))
        # embedding kNN, per condition
        se = np.empty(emb.shape[0])
        for g in range(4):
            nn = NearestNeighbors(n_neighbors=5).fit(emb[tr & (cond == g)])
            mg = cond == g
            se[mg] = nn.kneighbors(emb[mg])[0].mean(1)
        aur_emb.append(roc_auc_score(y, se[evm]))
    aur = np.array(aur_res)
    aue = np.array(aur_emb)
    print(f"TTM forecast-residual, per-cond LOO: {aur.mean():.3f}+-{aur.std():.3f}")
    print(f"TTM embedding+kNN, per-cond LOO:     {aue.mean():.3f}+-{aue.std():.3f}")

    out = dict(ttm_residual_auroc=[float(x) for x in aur],
               ttm_residual_mean=float(aur.mean()),
               ttm_emb_auroc=[float(x) for x in aue],
               ttm_emb_mean=float(aue.mean()), ttm_emb_sd=float(aue.std()),
               ttm_ms_per_window=ms,
               exclusions={
                   "MOMENT": "momentfm build fails on Python 3.13 "
                             "(pkgutil.ImpImporter removed); not runnable",
                   "UniFault": "no public runnable weights at submission",
                   "TimeRadar": "no public runnable package at submission",
                   "ChronosAD": "no public runnable package at submission"})
    best = max(aur.mean(), aue.mean())
    print(f"\nW23-1 best-TTM AUROC<0.95: {best < 0.95} ({best:.3f})")
    print(f"W23-2 best-TTM below 0.971 (W1) and 0.992 (ours): "
          f"{best < 0.971}")
    with open(os.path.join(RESULTS, "exp23_modern_fm.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp23_modern_fm.json")


if __name__ == "__main__":
    main()
