"""Exp21: conformal calibration and the alpha-sweep.

The chi-square law gives FPR 0.541 at nominal 5%; the audit must be
upgraded from a footnote to a deployable recipe. Conformal prediction
is the distribution-free answer, and the RIGHT exchangeability unit is
the physical UNIT, not the window -- which is exactly what Prop 8 says.
Three thresholds, all on the augmented chart (and dynamics for U21-4):

  pooled   : window-level conformal. tau = (1-alpha) empirical quantile
             of all training-unit healthy window scores. Treats windows
             as exchangeable with a new unit's windows -- they are not
             (delta_u shift), so this UNDER-covers (optimistic).
  nested   : unit-level split conformal. Refit geometry leaving out each
             training unit; score that unit's held-out healthy windows
             (out-of-unit scores); tau = (1-alpha) quantile of the
             pooled out-of-unit scores. Respects unit holdout -> honest.
  unitmax  : Prop-8 conformal. From the per-unit (1-alpha) quantiles
             {q_u}, take tau = max_u q_u. Guarantees <= alpha on each
             calibration unit; coarse at k=5, exposing the sqrt(alpha/k)
             floor as alpha -> 0.

For each target alpha, apply tau to the EVALUATION held-out unit:
realized FPR = fraction of its healthy windows above tau; TPR =
fraction of fault windows above tau. Mean over 6 LOO rotations.

PRE-REGISTERED PREDICTIONS (before run):
  U21-1: pooled under-covers -- realized FPR > 2*alpha at alpha=0.05
         (augmented), i.e. the window-exchangeability assumption fails.
  U21-2: nested achieves realized mean FPR <= alpha+0.02 for
         alpha in {0.03,0.05,0.1} on augmented, with TPR >= 0.90 at
         alpha=0.05.
  U21-3: unitmax is conservative (realized FPR < alpha) at every alpha,
         and the ratio realizedFPR/alpha DECREASES as alpha falls
         (small-alpha granularity = the k=5 floor).
  U21-4: at alpha=0.05, nested TPR(augmented) - TPR(dynamics) >= 0.10
         (matches exp16's 0.931 vs 0.584).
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

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    q64 = np.quantile(decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                               axis=1), QS, axis=1).T
    FEATS = {"fused109": np.hstack([chart45, q64]), "chart45": chart45}

    out = {"alphas": ALPHAS}
    for fname, X in FEATS.items():
        # accumulate realized (fpr, tpr) per strategy per alpha over rotations
        acc = {s: {a: {"fpr": [], "tpr": []} for a in ALPHAS}
               for s in ["pooled", "nested", "unitmax"]}
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            s_dep = scores_for(X, tr, cond)
            ev_h = s_dep[(unit == h) & (fault == 0)]   # eval healthy
            ev_f = s_dep[fault != 0]                    # eval faults
            pooled_cal = s_dep[tr]                      # window-level cal
            # out-of-unit scores: refit without each training unit
            tr_units = [u for u in healthy_ids if u != h]
            ooU = {}
            for u2 in tr_units:
                tr2 = (fault == 0) & (unit != h) & (unit != u2)
                s2 = scores_for(X, tr2, cond)
                ooU[u2] = s2[(unit == u2) & (fault == 0)]
            nested_cal = np.concatenate([ooU[u] for u in tr_units])
            for a in ALPHAS:
                tau_pool = float(np.quantile(pooled_cal, 1 - a))
                tau_nest = float(np.quantile(nested_cal, 1 - a))
                qs = [np.quantile(ooU[u], 1 - a) for u in tr_units]
                tau_umax = float(np.max(qs))
                for sname, tau in [("pooled", tau_pool),
                                   ("nested", tau_nest),
                                   ("unitmax", tau_umax)]:
                    acc[sname][a]["fpr"].append(float((ev_h > tau).mean()))
                    acc[sname][a]["tpr"].append(float((ev_f > tau).mean()))
        out[fname] = {s: {a: dict(fpr=float(np.mean(acc[s][a]["fpr"])),
                                  tpr=float(np.mean(acc[s][a]["tpr"])),
                                  fpr_sd=float(np.std(acc[s][a]["fpr"])))
                          for a in ALPHAS} for s in acc}
        print(f"=== {fname} ===")
        print(f"{'alpha':>6} | "
              + " | ".join(f"{s:^17}" for s in ["pooled", "nested", "unitmax"]))
        for a in ALPHAS:
            cells = []
            for s in ["pooled", "nested", "unitmax"]:
                d = out[fname][s][a]
                cells.append(f"FPR{d['fpr']:.3f} TPR{d['tpr']:.3f}")
            print(f"{a:>6} | " + " | ".join(cells), flush=True)

    # ---- pre-registered checks ----
    f = out["fused109"]
    print("\nU21-1 pooled FPR@0.05 =", round(f["pooled"][0.05]["fpr"], 3),
          "(>0.10?)", f["pooled"][0.05]["fpr"] > 0.10)
    ok2 = all(f["nested"][a]["fpr"] <= a + 0.02 for a in [0.03, 0.05, 0.1])
    print("U21-2 nested FPR<=a+0.02 for a>=0.03:", ok2,
          "; TPR@0.05 =", round(f["nested"][0.05]["tpr"], 3))
    ratios = [f["unitmax"][a]["fpr"] / a for a in ALPHAS]
    print("U21-3 unitmax FPR/alpha ratios (small->large a):",
          [round(r, 2) for r in ratios])
    dt = f["nested"][0.05]["tpr"] - out["chart45"]["nested"][0.05]["tpr"]
    print("U21-4 nested TPR(aug)-TPR(dyn)@0.05 =", round(dt, 3), "(>=0.10?)",
          dt >= 0.10)

    with open(os.path.join(RESULTS, "exp21_conformal.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp21_conformal.json")


if __name__ == "__main__":
    main()
