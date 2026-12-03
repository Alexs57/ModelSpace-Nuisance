"""Exp19: numerical audit of the 'units are the currency' theorem
(Prop 8 / A.8): calibrating a new-unit FPR from k healthy units has
irreducible error Theta(sqrt(alpha/k)) INDEPENDENT of windows-per-unit.

Model: window score S^2 ~ noncentral chi2_d(lambda_u); unit severity
lambda_u ~ G (lognormal, heavy-tailed - mimics the audit's between-unit
tails). Estimator: pooled empirical (1-alpha)-quantile over k units x n
windows (the idealized form of nested LOO calibration). Achieved error
= |E_{lambda~G} F_bar_lambda(tau_hat) - alpha| averaged over many reps.

PRE-REGISTERED PREDICTIONS (before run):
  P19-1: log-log slope of E|FPR - alpha| vs k (n=400 fixed) lies in
         [-0.65, -0.35] (theory: -1/2).
  P19-2: at k=5, error is flat in n in {25,100,400,1600}: max/min <= 1.25
         (windows are not the currency).
  P19-3: at k=5, n=400: E|FPR - alpha| within a factor 3 of
         sqrt(alpha(1-alpha)/k) = 0.0975 (alpha = 0.05).
"""
import json
import os

import numpy as np
from scipy.stats import ncx2

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
D = 45
ALPHA = 0.05
REPS = 2000
KS = [3, 5, 10, 20, 40, 80]
NS = [25, 100, 400, 1600]
SIG_LN, MU_LN = 1.0, 1.5          # lognormal severity: median e^1.5 ~ 4.5


def true_fpr(tau_sq, lam_ref):
    return float(np.mean(ncx2.sf(tau_sq, D, lam_ref)))


def run(k, n, rng, lam_ref):
    errs = np.empty(REPS)
    for r in range(REPS):
        lam = np.exp(MU_LN + SIG_LN * rng.standard_normal(k))
        s2 = ncx2.rvs(D, lam[:, None], size=(k, n), random_state=rng)
        tau_sq = np.quantile(s2, 1 - ALPHA)
        errs[r] = abs(true_fpr(tau_sq, lam_ref) - ALPHA)
    return float(errs.mean()), float(errs.std() / np.sqrt(REPS))


def main():
    rng = np.random.default_rng(2026)
    lam_ref = np.exp(MU_LN + SIG_LN * rng.standard_normal(200_000))

    out = {"alpha": ALPHA, "d": D, "k_sweep": {}, "n_sweep": {}}
    print(f"k-sweep (n=400), target rate k^-1/2, alpha={ALPHA}")
    for k in KS:
        m, se = run(k, 400, rng, lam_ref)
        out["k_sweep"][k] = dict(err=m, se=se)
        print(f"  k={k:>3}: E|FPR-a| = {m:.4f} +- {se:.4f}   "
              f"sqrt(a(1-a)/k) = {np.sqrt(ALPHA*(1-ALPHA)/k):.4f}", flush=True)
    ks = np.log(np.array(KS, float))
    es = np.log(np.array([out['k_sweep'][k]['err'] for k in KS]))
    slope = float(np.polyfit(ks, es, 1)[0])
    print(f"P19-1 slope = {slope:.3f}  (predicted in [-0.65,-0.35])")

    print(f"n-sweep (k=5)")
    for n in NS:
        m, se = run(5, n, rng, lam_ref)
        out["n_sweep"][n] = dict(err=m, se=se)
        print(f"  n={n:>4}: E|FPR-a| = {m:.4f} +- {se:.4f}", flush=True)
    vals = np.array([out['n_sweep'][n]['err'] for n in NS])
    print(f"P19-2 max/min across n = {vals.max()/vals.min():.3f}  (<=1.25?)")
    ref = np.sqrt(ALPHA * (1 - ALPHA) / 5)
    print(f"P19-3 err(k=5,n=400)/sqrt(a(1-a)/5) = "
          f"{out['k_sweep'][5]['err']/ref:.2f}  (within [1/3,3]?)")

    out["slope"] = slope
    with open(os.path.join(RESULTS, "exp19_units_currency.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp19_units_currency.json")


if __name__ == "__main__":
    main()
