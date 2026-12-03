"""Exp13b: data-efficiency curve for the AUGMENTED chart (fused109 =
chart45 + 64 amplitude quantiles @16 kHz), same subsampling protocol as
exp13 (first m windows per (unit, condition) cell, m in {5,10,20,40,80},
LOO over healthy units). Needed to update Fig 3 honestly - no fabricated
curves. Also times the augmented fit and the quantile-block extraction.

PRE-REGISTERED PREDICTIONS (before run):
  L13b-1: fused109 at m=5 (100 windows) >= 0.975 (both parents are
          data-light; complementarity should survive subsampling).
  L13b-2: curve rises monotonically to 0.992 at m=80 (jitter < 0.005).
  L13b-3: fit at m=80 <= 0.05 s/rotation (still a covariance, d=109);
          quantile block <= 1.0 ms/window on top of the 2.8 ms chart.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
MS = [5, 10, 20, 40, 80]


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    n = ds["Y"].shape[0]

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    t0 = time.time()
    Y16 = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    q64 = np.quantile(Y16, np.linspace(0.01, 0.99, 64), axis=1).T
    qblock_ms = (time.time() - t0) / n * 1000
    print(f"quantile block: {qblock_ms:.2f} ms/window", flush=True)
    fused = np.hstack([chart45, q64])

    def subsample(tr_mask, m):
        idx = []
        for u in set(unit[tr_mask]):
            for c in range(4):
                cell = np.flatnonzero(tr_mask & (unit == u) & (cond == c))
                idx.extend(cell[:m])
        return np.asarray(idx)

    out = {}
    fit_secs = []
    for m in MS:
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = np.flatnonzero((unit == h) | (fault != 0))
            idx = subsample(tr, m)
            t0 = time.time()
            sc = geometry.Standardizer().fit(fused[idx])
            Xs = sc.transform(fused)
            Xw = Xs @ geometry.fit_whitener(Xs[idx], cond[idx])
            cents = geometry.healthy_centroids(Xw[idx], cond[idx])
            if m == 80:
                fit_secs.append(time.time() - t0)
            s = np.linalg.norm(
                geometry.nearest_centroid_center(Xw[evm], cents), axis=1)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
        out[m] = dict(mean=float(np.mean(aurocs)), sd=float(np.std(aurocs)),
                      per_rotation=[float(x) for x in aurocs])
        print(f"m={m:>2} fused109: {out[m]['mean']:.3f}+-{out[m]['sd']:.3f}",
              flush=True)

    timing = dict(qblock_ms_per_window=float(qblock_ms),
                  fit_seconds_at_m80=float(np.mean(fit_secs)))
    print(json.dumps(timing, indent=2))
    with open(os.path.join(RESULTS, "exp13b_fused_curve.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(curve=out, timing=timing), fh, indent=2)
    print("saved -> exp13b_fused_curve.json")


if __name__ == "__main__":
    main()
