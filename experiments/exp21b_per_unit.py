"""Exp21b: per-unit operating-point distributions for the nested threshold.

Exp21 reports the nested (unit-level cross-conformal) threshold's realized
FPR/TPR as means over the six leave-one-healthy-unit-out rotations. A mean
can hide a single high-false-alarm unit, and pooled TPR can hide weak
individual damaged bearings. This follow-up reruns the identical nested
protocol on the augmented chart (fused109) and records, at every alpha in
exp21's grid: the realized FPR of EACH evaluation healthy unit, and the
realized TPR of EACH real-damage bearing (mean over the six rotations).
No new mechanism, no new threshold rule; identical scoring pipeline.

PRE-REGISTERED PREDICTIONS (committed before the run; exp21's published
aggregates are FPR 0.000 with sd 0.000 for alpha <= 0.05 and FPR
0.012 +/- 0.025 at alpha = 0.1):
  P21b-1 (implied by exp21's zero mean and sd, verified explicitly): at
         every alpha <= 0.05 every evaluation unit's realized FPR is 0.
  P21b-2 (no hidden unit at the loose end): at alpha = 0.1 the highest
         single-unit realized FPR is <= 0.10, i.e. even the worst unit
         stays within the nominal level.
  P21b-3 (per-bearing TPR, the real unknown): at alpha = 0.05 the median
         per-bearing TPR over the real-damage bearings is >= 0.90, and at
         most 2 of them fall below 0.5.
  HONESTY: per-unit and per-bearing values are reported in full regardless
         of outcome; a failed P21b-3 names the weak bearings.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.05, 0.1]


def scores_for(X, tr, cond):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
    return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents), axis=1)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    damaged_ids = sorted(set(unit[fault != 0].tolist()))

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    q64 = np.quantile(decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                               axis=1), QS, axis=1).T
    X = np.hstack([chart45, q64])

    per_unit_fpr = {a: {} for a in ALPHAS}          # eval unit -> fpr
    per_bearing_tpr = {a: {u: [] for u in damaged_ids} for a in ALPHAS}
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        s_dep = scores_for(X, tr, cond)
        ev_h = s_dep[(unit == h) & (fault == 0)]
        tr_units = [u for u in healthy_ids if u != h]
        oo = []
        for u2 in tr_units:
            tr2 = (fault == 0) & (unit != h) & (unit != u2)
            s2 = scores_for(X, tr2, cond)
            oo.append(s2[(unit == u2) & (fault == 0)])
        nested_cal = np.concatenate(oo)
        for a in ALPHAS:
            tau = float(np.quantile(nested_cal, 1 - a))
            per_unit_fpr[a][codes[h]] = float((ev_h > tau).mean())
            for u in damaged_ids:
                per_bearing_tpr[a][u].append(
                    float((s_dep[unit == u] > tau).mean()))

    out = {"alphas": ALPHAS,
           "per_unit_fpr": {str(a): per_unit_fpr[a] for a in ALPHAS},
           "per_bearing_tpr": {str(a): {codes[u]: float(np.mean(v))
                                        for u, v in per_bearing_tpr[a].items()}
                               for a in ALPHAS}}

    fprs05 = [max(per_unit_fpr[a].values()) for a in ALPHAS if a <= 0.05]
    tprs = sorted(out["per_bearing_tpr"]["0.05"].items(), key=lambda kv: kv[1])
    vals = [v for _, v in tprs]
    out["predictions"] = {
        "P21b-1": {"max_fpr_alpha_le_0.05": max(fprs05),
                   "pass": max(fprs05) == 0.0},
        "P21b-2": {"max_unit_fpr_0.1": max(per_unit_fpr[0.1].values()),
                   "pass": max(per_unit_fpr[0.1].values()) <= 0.10},
        "P21b-3": {"median_bearing_tpr_0.05": float(np.median(vals)),
                   "n_below_0.5": int(sum(v < 0.5 for v in vals)),
                   "weakest": tprs[:3],
                   "pass": float(np.median(vals)) >= 0.90 and
                           sum(v < 0.5 for v in vals) <= 2},
    }
    path = os.path.join(RESULTS, "exp21b_per_unit.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["predictions"], indent=1))
    print("per-unit FPR @0.05:", out["per_unit_fpr"]["0.05"])
    print("per-unit FPR @0.1 :", out["per_unit_fpr"]["0.1"])
    print("weakest bearings @0.05:", tprs[:4])
    print("written", path)


if __name__ == "__main__":
    main()
