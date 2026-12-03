"""Exp33: direct Monte Carlo validation of the detectability law AUROC = h_d(lambda_perp).

Motivation: the synthetic table (exp01) validates feasibility MECHANISMS via
fault-clustering NMI, and the real-data audit (exp07/exp08) brackets the law's
deployment error (+0.027 optimistic / -0.069 conservative envelope), but the
paper has no figure that sweeps lambda_perp continuously and lays empirical
AUROC on top of the theoretical curve. This experiment closes that gap in the
population model the law is stated for.

Setup (matches the paper's generative model, linear-Gaussian regime):
  theta = mu_c + delta_u + eta, d = 45 (chart dimension), C = 4 conditions
  whose centroids span an r = 3 affine orbit; Sigma_tot = Sigma_U + Sigma_n;
  true whitener W = Sigma_tot^{-1/2}. Fault displacement d_f is constructed
  PURELY TRANSVERSE to the whitened orbit span with ||W d_f||^2 = lambda_perp
  exactly (rho = 0), fresh random transverse direction per replicate.
  Test windows are drawn from the ensemble marginal (fresh delta_u per window):
  the sweep validates the POPULATION law; per-unit tails are the subject of the
  calibration audit, not of this experiment.

Arms per sweep point (sqrt(lambda_perp) grid includes the paper's 0.3 fail /
3.7 succeed anchors):
  oracle    : true W, true centroids, condition known  -> law h_d
  quotient  : estimated W/centroids, project out estimated r-dim span -> law h_{d-r}
  nn-min    : deployed Alg-1 statistic min_c ||What(theta - muhat_c)|| (no
              condition label at test time), estimated geometry
Estimated geometry is refit per replicate from 6 units x 4 conditions x 100
windows (unit offsets shared within a unit, Paderborn-like budget). 20
replicates x (1000 healthy + 1000 faulty) test windows per point. Exact law
computed by numerical integration of P(ncx2_d(lam) > chi2_d); the paper's
closed-form approximation Phi(lam / (2 sqrt(d + lam))) is evaluated against it.
Note: at d = 45, r = 3 the h_d and h_{d-r} curves differ by < ~0.01 AUROC, so
this sweep cannot adjudicate the degrees-of-freedom bookkeeping; the quotient
arm is plotted against its own h_{d-r} law for correctness.

PRE-REGISTERED PREDICTIONS (committed before the run; seed fixed at 33 for
reproducibility of the MC itself):
  P33-1 (law, population form): the oracle arm matches the exact law:
        max over the grid of |mean AUROC - h_d(lambda_perp)| <= 0.02.
  P33-2 (deployed statistic tracks the law): the nn-min arm is monotone in
        lambda_perp and stays within 0.05 of h_d(lambda_perp) at every grid
        point, mirroring the scale of the real-data audit envelope.
  P33-3 (estimated quotient): the quotient arm stays within 0.03 of
        h_{d-r}(lambda_perp) at every grid point.
  P33-4 (approximation quality): Phi(lam/(2 sqrt(d+lam))) stays within 0.015
        of the exact noncentral AUROC across the grid at d = 45.
  HONESTY: all four are falsifiable; deviations are reported per grid point
        regardless of direction and enter the supplement as measured.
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
D = 45
C = 4
R_ORBIT = C - 1
UNITS = 6
WIN_PER = 100
REPS = 20
N_TEST = 1000
SQRT_GRID = [0.0, 0.3, 1.0, 2.0, 3.0, 3.7, 5.0, 7.0, 9.0]
SPREAD = 4.0          # mean whitened centroid distance from orbit mean
UNIT_SCALE = 2.0      # Sigma_U trace scale relative to Sigma_n = I


def auroc_exact(d, lam):
    if lam <= 0:
        return 0.5
    f = lambda x: stats.chi2.pdf(x, d) * stats.ncx2.sf(x, d, lam)  # noqa: E731
    v, _ = integrate.quad(f, 0, np.inf, limit=200)
    return float(v)


def sqrtm_psd(S, inv=False):
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, 1e-12, None)
    p = -0.5 if inv else 0.5
    return V @ np.diag(lam ** p) @ V.T


def main():
    rng = np.random.default_rng(33)
    # fixed true geometry for the whole sweep
    A = rng.normal(size=(D, D)) / np.sqrt(D)
    Sigma_U = UNIT_SCALE * (A @ A.T)
    Sigma_tot = Sigma_U + np.eye(D)
    W = sqrtm_psd(Sigma_tot, inv=True)
    Winv = sqrtm_psd(Sigma_tot, inv=False)
    # condition centroids in a random r-dim subspace, rescaled to SPREAD
    B = rng.normal(size=(D, R_ORBIT))
    raw = rng.normal(size=(C, R_ORBIT)) @ B.T
    raw -= raw.mean(0)
    cw = raw @ W
    raw *= SPREAD / np.linalg.norm(cw, axis=1).mean()
    mus = raw                                  # (C, d), orbit mean at 0
    # whitened orbit span (true)
    Uw, _, _ = np.linalg.svd((mus @ W).T, full_matrices=False)
    Vw_true = Uw[:, :R_ORBIT]

    def sample(n, cond, d_f=None):
        du = rng.multivariate_normal(np.zeros(D), Sigma_U, size=n)
        eta = rng.normal(size=(n, D))
        x = mus[cond] + du + eta
        if d_f is not None:
            x = x + d_f
        return x

    out = {"d": D, "r": R_ORBIT, "grid_sqrt": SQRT_GRID, "arms": {}}
    laws = {"h_d": [], "h_dr": [], "approx": []}
    for s in SQRT_GRID:
        lam = s * s
        laws["h_d"].append(auroc_exact(D, lam))
        laws["h_dr"].append(auroc_exact(D - R_ORBIT, lam))
        laws["approx"].append(float(stats.norm.cdf(lam / (2 * np.sqrt(D + lam))))
                              if lam > 0 else 0.5)
    out["laws"] = laws

    arms = {k: [[] for _ in SQRT_GRID] for k in ("oracle", "quotient", "nn")}
    for rep in range(REPS):
        # training sample with unit structure, estimated geometry
        Xtr, ctr = [], []
        for u in range(UNITS):
            du = rng.multivariate_normal(np.zeros(D), Sigma_U)
            for c in range(C):
                Xtr.append(mus[c] + du + rng.normal(size=(WIN_PER, D)))
                ctr += [c] * WIN_PER
        Xtr = np.concatenate(Xtr)
        ctr = np.asarray(ctr)
        What = geometry.fit_whitener(Xtr, ctr)
        Xw = Xtr @ What
        cents = np.stack([Xw[ctr == c].mean(0) for c in range(C)])
        M = cents - cents.mean(0)
        Uh, _, _ = np.linalg.svd(M.T, full_matrices=False)
        Vh = Uh[:, :R_ORBIT]
        # fresh transverse fault direction at unit noncentrality
        g = rng.normal(size=D) @ W
        g -= Vw_true @ (Vw_true.T @ g)
        g /= np.linalg.norm(g)
        for j, s in enumerate(SQRT_GRID):
            d_f = (g * s) @ Winv
            cond_h = rng.integers(0, C, size=N_TEST)
            cond_f = rng.integers(0, C, size=N_TEST)
            Xh = sample(N_TEST, cond_h)
            Xf = sample(N_TEST, cond_f, d_f)
            y = np.r_[np.zeros(N_TEST), np.ones(N_TEST)]
            # oracle: true W, true centroid, condition known
            sh = np.linalg.norm((Xh - mus[cond_h]) @ W, axis=1)
            sf = np.linalg.norm((Xf - mus[cond_f]) @ W, axis=1)
            arms["oracle"][j].append(roc_auc_score(y, np.r_[sh, sf]))
            # estimated quotient: project out estimated whitened span
            Zh = (Xh @ What) - cents.mean(0)
            Zf = (Xf @ What) - cents.mean(0)
            qh = np.linalg.norm(Zh - (Zh @ Vh) @ Vh.T, axis=1)
            qf = np.linalg.norm(Zf - (Zf @ Vh) @ Vh.T, axis=1)
            arms["quotient"][j].append(roc_auc_score(y, np.r_[qh, qf]))
            # deployed nn-min (Alg 1), no condition label
            nh = np.linalg.norm((Xh @ What)[:, None, :] - cents[None], axis=2).min(1)
            nf = np.linalg.norm((Xf @ What)[:, None, :] - cents[None], axis=2).min(1)
            arms["nn"][j].append(roc_auc_score(y, np.r_[nh, nf]))

    for k, rows in arms.items():
        out["arms"][k] = {"mean": [float(np.mean(r)) for r in rows],
                          "sd": [float(np.std(r)) for r in rows]}

    # prediction scoring
    dev = {k: [abs(m - laws[l][j]) for j, m in enumerate(out["arms"][k]["mean"])]
           for k, l in (("oracle", "h_d"), ("nn", "h_d"), ("quotient", "h_dr"))}
    nn_mean = out["arms"]["nn"]["mean"]
    out["predictions"] = {
        "P33-1": {"max_dev_oracle_vs_hd": max(dev["oracle"]),
                  "pass": max(dev["oracle"]) <= 0.02},
        "P33-2": {"max_dev_nn_vs_hd": max(dev["nn"]),
                  "monotone": all(b >= a - 1e-9 for a, b in
                                  zip(nn_mean, nn_mean[1:])),
                  "pass": max(dev["nn"]) <= 0.05 and
                          all(b >= a - 1e-9 for a, b in
                              zip(nn_mean, nn_mean[1:]))},
        "P33-3": {"max_dev_quotient_vs_hdr": max(dev["quotient"]),
                  "pass": max(dev["quotient"]) <= 0.03},
        "P33-4": {"max_dev_approx_vs_exact":
                  max(abs(a - b) for a, b in zip(laws["approx"], laws["h_d"])),
                  "pass": max(abs(a - b) for a, b in
                              zip(laws["approx"], laws["h_d"])) <= 0.015},
    }
    path = os.path.join(RESULTS, "exp33_lambda_sweep.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["predictions"], indent=1))
    for k in ("oracle", "quotient", "nn"):
        print(k, [round(v, 3) for v in out["arms"][k]["mean"]])
    print("h_d ", [round(v, 3) for v in laws["h_d"]])
    print("h_dr", [round(v, 3) for v in laws["h_dr"]])
    print("appr", [round(v, 3) for v in laws["approx"]])
    print("written", path)


if __name__ == "__main__":
    main()
