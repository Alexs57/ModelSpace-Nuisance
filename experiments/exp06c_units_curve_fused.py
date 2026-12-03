"""Exp06c: healthy-units curve for the AUGMENTED chart (fused109), so
Fig 2 shows the headline mechanism rather than the dynamics-only chart.
Protocol identical to the exp08 sweep: per LOO rotation, every subset of
the 5 training units of size k in {2,3,4,5}; geometry fit on the subset;
AUROC on held-out-unit + fault windows; mean +- sd over (rotation,
subset) pairs. chart45 re-run as a cross-check against the published
0.844/0.916/0.953/0.969.

PRE-REGISTERED PREDICTIONS (before run):
  M06c-1: augmented curve is monotone in k.
  M06c-2: augmented sits above chart45 at every k (complementarity is
          not a large-sample artifact).
  M06c-3: across-subset sd shrinks with k for both.
"""
import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    q64 = np.quantile(decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                               axis=1), np.linspace(0.01, 0.99, 64), axis=1).T
    FEATS = {"chart45": chart45, "fused109": np.hstack([chart45, q64])}

    out = {}
    for fname, X in FEATS.items():
        curve = {}
        for k in [2, 3, 4, 5]:
            vals = []
            for h in healthy_ids:
                tr_units = [u for u in healthy_ids if u != h]
                evm = np.flatnonzero((unit == h) | (fault != 0))
                y = (fault[evm] != 0).astype(int)
                for S in combinations(tr_units, k):
                    tr = (fault == 0) & np.isin(unit, S)
                    sc = geometry.Standardizer().fit(X[tr])
                    Xs = sc.transform(X)
                    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
                    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
                    s = np.linalg.norm(
                        geometry.nearest_centroid_center(Xw[evm], cents),
                        axis=1)
                    vals.append(roc_auc_score(y, s))
            curve[k] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)))
            print(f"{fname:<9} k={k}: {curve[k]['mean']:.3f}"
                  f"+-{curve[k]['sd']:.3f}", flush=True)
        out[fname] = curve

    with open(os.path.join(RESULTS, "exp06c_units_curve.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp06c_units_curve.json")


if __name__ == "__main__":
    main()
