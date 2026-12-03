"""Exp16: treat the heavy-tail problem as MODEL MISSPECIFICATION, not a
calibration footnote.

Diagnosis chain: K002/K005 losses (exp14), chi2 FPR 0.541 and var/mean
3.8 vs 2.0 (exp07/08) share one root cause - the Gaussian assumption.
Two principled fixes, both inside the elliptical family:
  (a) Tyler's M-estimator of scatter replaces Ledoit-Wolf: distribution-
      free within ellipticals AND exactly affine-equivariant (restores
      the exact gauge invariance that LW shrinkage perturbs - upgrades
      Prop 6, not just the numbers).
  (b) Scaled-F null replaces chi2: fit s^2 ~ a*F(d,nu) by moment matching
      on a healthy null sample; report FPR/TPR at the 5% operating point
      for chi2-nominal, F(in-sample), F(nested), empirical(nested).
      In-sample is optimistic, nested conservative -> a bracket with the
      RIGHT SHAPE on both sides. Also fills the open hole: TPR at the
      nested threshold (exp08 reported FPR 0.000, TPR unknown).

PRE-REGISTERED PREDICTIONS (before run):
  J16-1: Tyler improves chart45 on the two heavy-tail rotations
         (K002 held out: 0.911; K005 held out: 0.947) by >= +0.015 each.
  J16-2: Tyler chart45 mean >= 0.969 (no regression) and sd <= 0.031.
  J16-3: fused109+Tyler >= 0.990 (headline survives robustification);
         Tyler-vs-LW paired on fused109 >= 3/6 (weak bet: fusion already
         fixed the heavy-tail rotations, marginal gain may be small).
  J16-4: F(in-sample) FPR within [0.03, 0.25] - an order of magnitude
         closer to nominal 5% than chi2's 0.541.
  J16-5: TPR at the nested empirical threshold >= 0.70 with FPR <= 0.05;
         F(nested) TPR >= empirical(nested) TPR (smoother tail).
Decision rule (pre-registered): adopt Tyler as the paper's whitener iff
it does not reduce the mean AND it raises the worst rotation, on both
feature sets; otherwise keep LW and report Tyler as an ablation.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from scipy.stats import chi2, f as fdist
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)
WHITENERS = {"lw": geometry.fit_whitener, "tyler": geometry.fit_whitener_tyler}


def scores_for(X, tr, whiten):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ whiten(Xs[tr], COND[tr])
    cents = geometry.healthy_centroids(Xw[tr], COND[tr])
    return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents), axis=1)


def fit_scaled_f(null_sq, d):
    """Moment-match s^2 ~ a*F(d, nu); fall back to chi2 (nu=inf) if the
    sample is not heavier-tailed than chi2 allows."""
    m, v = float(np.mean(null_sq)), float(np.var(null_sq))
    rho = v / m**2
    if rho * d <= 2.05:
        return m / d, np.inf
    nu = (4 * rho * d + 2 * d - 4) / (rho * d - 2)
    if nu <= 4.1:
        nu = 4.1
    a = m * (nu - 2) / nu
    return a, nu


def f_threshold(a, nu, d, alpha=0.05):
    if np.isinf(nu):
        return float(np.sqrt(a * chi2.ppf(1 - alpha, d)))
    return float(np.sqrt(a * fdist.ppf(1 - alpha, d, nu)))


def main():
    global COND
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    COND = cond
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    Y16 = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    fused109 = np.hstack([chart45, np.quantile(Y16, QS, axis=1).T])
    FEATS = {"chart45": chart45, "fused109": fused109}

    out = {"held_out_order": [codes[i] for i in healthy_ids]}

    # ---- part 1: AUROC, LW vs Tyler, both feature sets -------------------
    for fname, X in FEATS.items():
        for wname, wfun in WHITENERS.items():
            aur = []
            for h in healthy_ids:
                tr = (fault == 0) & (unit != h)
                evm = (unit == h) | (fault != 0)
                y = (fault[evm] != 0).astype(int)
                s = scores_for(X, tr, wfun)[evm]
                aur.append(roc_auc_score(y, s))
            out[f"auroc_{fname}_{wname}"] = [float(x) for x in aur]
            a = np.array(aur)
            print(f"{fname:<9} {wname:<6} {a.mean():.3f}+-{a.std():.3f}  "
                  + " ".join(f"{x:.3f}" for x in a))

    # ---- part 2: 5% operating points -------------------------------------
    # arms: chart45/LW (legacy lineage) and fused109 with both whiteners
    for fname, wname in [("chart45", "lw"), ("fused109", "lw"),
                         ("fused109", "tyler")]:
        X, wfun, d = FEATS[fname], WHITENERS[wname], FEATS[fname].shape[1]
        ops = {k: dict(fpr=[], tpr=[], thr=[]) for k in
               ["chi2_nominal", "f_insample", "f_nested", "emp_nested"]}
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            s_dep = scores_for(X, tr, wfun)
            held = s_dep[(unit == h) & (fault == 0)]
            flt = s_dep[fault != 0]
            ins = s_dep[tr]
            # nested null: refit geometry without each remaining train unit
            nest = []
            tr_units = [u for u in healthy_ids if u != h]
            for u2 in tr_units:
                tr2 = (fault == 0) & (unit != h) & (unit != u2)
                s2 = scores_for(X, tr2, wfun)
                nest.append(s2[(unit == u2) & (fault == 0)])
            nest = np.concatenate(nest)
            thr = {
                "chi2_nominal": float(np.sqrt(chi2.ppf(0.95, d))),
                "f_insample": f_threshold(*fit_scaled_f(ins**2, d), d),
                "f_nested": f_threshold(*fit_scaled_f(nest**2, d), d),
                "emp_nested": float(np.quantile(nest, 0.95)),
            }
            for k, t in thr.items():
                ops[k]["fpr"].append(float((held > t).mean()))
                ops[k]["tpr"].append(float((flt > t).mean()))
                ops[k]["thr"].append(t)
        out[f"ops_{fname}_{wname}"] = ops
        print(f"-- operating points: {fname}/{wname} (d={d})")
        for k, v in ops.items():
            print(f"   {k:<13} FPR {np.mean(v['fpr']):.3f}  "
                  f"TPR {np.mean(v['tpr']):.3f}  "
                  f"thr {np.mean(v['thr']):.2f}")

    with open(os.path.join(RESULTS, "exp16_robust.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp16_robust.json")


if __name__ == "__main__":
    main()
