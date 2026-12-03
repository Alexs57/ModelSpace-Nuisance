"""Exp07: numerical audit of theory_note.md against the Paderborn data.

What is checked (all at the corrected best geometry: fused chart,
whiten(cond), orbit-local nn; LOO over 6 healthy units):
  T1 (Prop 3) nn-assignment: fraction of eval windows whose nearest healthy
     condition centroid equals their true condition.
  T2 (Prop 2) chi-square calibration: AUROC predicted by the noncentral-
     chi-square model (d_eff moment-fit on TRAIN healthy norms; lambda_i from
     damaged norms) vs observed AUROC. This audits the Gaussian-tail
     idealization of the norm->AUROC map, not a no-peek forecast.
  T3 overdispersion: var/mean of healthy residual norm^2 (chi^2 predicts 2).

Pre-registered predictions (2026-06-10, before run):
  T1 >= 0.99 on held-out healthy windows, >= 0.95 on damaged windows.
  T2 predicted AUROC OVERSHOOTS observed by ~0.01-0.05 on average (real
     held-out-unit tails are heavier than chi-square).
  T3 var/mean > 2 on held-out healthy units (overdispersion), worst for
     K004/K005 (the exp02b outlier units).
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import chi2, ncx2
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
RNG = np.random.default_rng(0)


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    Y, fault, cond, unit = ds["Y"], ds["fault"], ds["cond"], ds["bearing"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, band=BAND)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    print(f"features built ({time.time() - t0:.0f}s)")

    rows = {}
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        sc = geometry.Standardizer().fit(fused[tr])
        Xs = sc.transform(fused)
        Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
        cents = geometry.healthy_centroids(Xw[tr], cond[tr])
        C = np.stack([cents[k] for k in sorted(cents)])
        d2 = ((Xw[:, None, :] - C[None]) ** 2).sum(-1)
        assign = d2.argmin(1)
        R = Xw - C[assign]
        n2 = (R ** 2).sum(1)

        m_h = (unit == h)                      # held-out healthy
        m_d = (fault != 0)                     # damaged (all eval)
        # T1 nn-assignment
        t1_h = float((assign[m_h] == cond[m_h]).mean())
        t1_d = float((assign[m_d] == cond[m_d]).mean())
        # T2 calibration
        mu, var = n2[tr].mean(), n2[tr].var()
        d_eff = 2 * mu ** 2 / var
        scale = mu / d_eff                      # allow Gamma scale != 1
        lam = np.clip(n2[m_d] / scale - d_eff, 0, None)
        x0 = chi2.rvs(d_eff, size=20000, random_state=RNG)
        x1 = ncx2.rvs(d_eff, np.repeat(lam, 3), random_state=RNG)
        pred = float((x1[:, None] > x0[None, ::40]).mean())
        obs = float(roc_auc_score(
            np.r_[np.zeros(int(m_h.sum())), np.ones(int(m_d.sum()))],
            np.r_[n2[m_h], n2[m_d]]))
        # T3 overdispersion (scale-corrected)
        t3 = float(n2[m_h].var() / (scale * n2[m_h].mean()))
        rows[codes[h]] = dict(t1_healthy=t1_h, t1_damaged=t1_d,
                              auroc_pred=pred, auroc_obs=obs,
                              gap=pred - obs, var_over_mean=t3,
                              d_eff=float(d_eff))
        print(f"holdout {codes[h]}: nn-assign h={t1_h:.3f} d={t1_d:.3f} | "
              f"AUROC pred={pred:.3f} obs={obs:.3f} gap={pred - obs:+.3f} | "
              f"var/mean={t3:.1f} (chi2: 2.0) d_eff={d_eff:.0f}")

    g = np.array([r["gap"] for r in rows.values()])
    t1h = np.array([r["t1_healthy"] for r in rows.values()])
    t1d = np.array([r["t1_damaged"] for r in rows.values()])
    t3v = np.array([r["var_over_mean"] for r in rows.values()])
    print(f"\nT1 nn-assignment: healthy mean={t1h.mean():.3f}, "
          f"damaged mean={t1d.mean():.3f}")
    print(f"T2 calibration gap (pred-obs): mean={g.mean():+.3f}, "
          f"range [{g.min():+.3f}, {g.max():+.3f}]")
    print(f"T3 var/mean on held-out healthy: mean={t3v.mean():.1f} "
          f"(chi2 ideal 2.0)")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp07_theory_check.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
