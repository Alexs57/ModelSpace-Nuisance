"""Exp33b: attribution control for exp33's deployed-arm gap.

Exp33 found the population law exact (oracle max dev 0.004) but BOTH
estimated-geometry arms (nn-min and projection quotient, which track each
other to < 0.01) run up to ~0.12 conservative at mid-sweep under the
Paderborn-like budget of 6 healthy units. Candidate cause: the unit budget.
With 6 units, Sigma_U enters the pooled within-condition covariance through
only 6 offsets (rank 5 against d = 45) and centroids carry offset noise
Sigma_U/6, so the estimated metric under-whitens unseen unit directions;
this is exactly the k-price of Props A.7/A.8. This control sweeps the unit
count at fixed everything-else and asks whether the gap is the unit budget.

Protocol: identical generator and arms to exp33 (same seed discipline, fresh
seed 331), sub-grid sqrt(lambda_perp) in {2, 3.7, 5, 7}, UNITS in {6, 24, 96},
windows per (unit, condition) held at 100, 20 replicates.

PRE-REGISTERED PREDICTIONS (committed before the run):
  P33b-1 (attribution): the nn-min arm's max deviation from h_d over the
         sub-grid strictly decreases as the unit count grows 6 -> 24 -> 96.
  P33b-2 (convergence): at 96 units the max deviation is <= 0.03.
  HONESTY: if P33b-1 fails, the unit-budget attribution is wrong and the
         supplement must report the gap as unexplained estimation error.
"""
import json
import os
import sys

import numpy as np
from scipy import integrate, stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
D, C = 45, 4
R_ORBIT = C - 1
WIN_PER = 100
REPS = 20
N_TEST = 1000
SQRT_GRID = [2.0, 3.7, 5.0, 7.0]
UNIT_GRID = [6, 24, 96]
SPREAD = 4.0
UNIT_SCALE = 2.0


def auroc_exact(d, lam):
    f = lambda x: stats.chi2.pdf(x, d) * stats.ncx2.sf(x, d, lam)  # noqa: E731
    v, _ = integrate.quad(f, 0, np.inf, limit=200)
    return float(v)


def sqrtm_psd(S, inv=False):
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, 1e-12, None)
    return V @ np.diag(lam ** (-0.5 if inv else 0.5)) @ V.T


def main():
    rng = np.random.default_rng(331)
    A = rng.normal(size=(D, D)) / np.sqrt(D)
    Sigma_U = UNIT_SCALE * (A @ A.T)
    Sigma_tot = Sigma_U + np.eye(D)
    W = sqrtm_psd(Sigma_tot, inv=True)
    Winv = sqrtm_psd(Sigma_tot)
    B = rng.normal(size=(D, R_ORBIT))
    raw = rng.normal(size=(C, R_ORBIT)) @ B.T
    raw -= raw.mean(0)
    raw *= SPREAD / np.linalg.norm(raw @ W, axis=1).mean()
    mus = raw
    Uw, _, _ = np.linalg.svd((mus @ W).T, full_matrices=False)
    Vw_true = Uw[:, :R_ORBIT]
    laws = [auroc_exact(D, s * s) for s in SQRT_GRID]

    out = {"d": D, "grid_sqrt": SQRT_GRID, "unit_grid": UNIT_GRID,
           "h_d": laws, "nn": {}}
    for units in UNIT_GRID:
        rows = [[] for _ in SQRT_GRID]
        for rep in range(REPS):
            Xtr, ctr = [], []
            for u in range(units):
                du = rng.multivariate_normal(np.zeros(D), Sigma_U)
                for c in range(C):
                    Xtr.append(mus[c] + du + rng.normal(size=(WIN_PER, D)))
                    ctr += [c] * WIN_PER
            Xtr = np.concatenate(Xtr)
            ctr = np.asarray(ctr)
            What = geometry.fit_whitener(Xtr, ctr)
            Xw = Xtr @ What
            cents = np.stack([Xw[ctr == c].mean(0) for c in range(C)])
            g = rng.normal(size=D) @ W
            g -= Vw_true @ (Vw_true.T @ g)
            g /= np.linalg.norm(g)
            for j, s in enumerate(SQRT_GRID):
                d_f = (g * s) @ Winv
                cond_h = rng.integers(0, C, size=N_TEST)
                cond_f = rng.integers(0, C, size=N_TEST)
                du_h = rng.multivariate_normal(np.zeros(D), Sigma_U, size=N_TEST)
                du_f = rng.multivariate_normal(np.zeros(D), Sigma_U, size=N_TEST)
                Xh = mus[cond_h] + du_h + rng.normal(size=(N_TEST, D))
                Xf = mus[cond_f] + du_f + rng.normal(size=(N_TEST, D)) + d_f
                y = np.r_[np.zeros(N_TEST), np.ones(N_TEST)]
                nh = np.linalg.norm((Xh @ What)[:, None, :] - cents[None],
                                    axis=2).min(1)
                nf = np.linalg.norm((Xf @ What)[:, None, :] - cents[None],
                                    axis=2).min(1)
                rows[j].append(roc_auc_score(y, np.r_[nh, nf]))
        out["nn"][str(units)] = {"mean": [float(np.mean(r)) for r in rows],
                                 "sd": [float(np.std(r)) for r in rows]}

    maxdev = {u: max(abs(m - laws[j]) for j, m in
                     enumerate(out["nn"][str(u)]["mean"])) for u in UNIT_GRID}
    out["max_dev"] = {str(u): maxdev[u] for u in UNIT_GRID}
    out["predictions"] = {
        "P33b-1": {"max_dev_by_units": {str(u): maxdev[u] for u in UNIT_GRID},
                   "pass": maxdev[6] > maxdev[24] > maxdev[96]},
        "P33b-2": {"max_dev_96": maxdev[96], "pass": maxdev[96] <= 0.03},
    }
    path = os.path.join(RESULTS, "exp33b_unit_budget.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["predictions"], indent=1))
    for u in UNIT_GRID:
        print(u, "units:", [round(v, 3) for v in out["nn"][str(u)]["mean"]])
    print("h_d    :", [round(v, 3) for v in laws])
    print("written", path)


if __name__ == "__main__":
    main()
