"""Exp08: theory gaps 1-2 - empirical-quantile calibration and unit-count
sample complexity. Geometry everywhere: fused chart, whiten(cond), nn.

Gap 1 (chi-square tail optimism, exp07: +0.027). Deployable fix: NESTED
leave-one-unit-out calibration inside the training units - score each train
unit with geometry fit on the other train units, pool these fresh-unit healthy
scores as the empirical null. Both AUROC prediction and FPR thresholds then
include unit-to-unit variation, which the in-sample chi-square fit misses.

Gap 2 (no bound on training-unit count n_U). Empirical curve: AUROC vs
n_U in {2,3,4,5}, averaged over all unit subsets per LOO holdout.

Pre-registered predictions (2026-06-10, before run):
  U1 nested empirical calibration shrinks the AUROC prediction gap to
     |mean| <= 0.015 (chi-square in-sample: +0.027).
  U2 at nominal FPR 5%: chi-square in-sample threshold realizes mean FPR
     > 10% on held-out units; nested empirical threshold realizes 2-10%.
  V1 AUROC monotone in n_U; V2 diminishing returns (gain 4->5 < gain 2->3);
  V3 across-subset sd shrinks with n_U.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)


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

    def scores(train_units, rows_mask):
        tr = (fault == 0) & np.isin(unit, train_units)
        sc = geometry.Standardizer().fit(fused[tr])
        Xs = sc.transform(fused)
        Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
        cents = geometry.healthy_centroids(Xw[tr], cond[tr])
        R = geometry.nearest_centroid_center(Xw, cents)
        return (R[rows_mask] ** 2).sum(1), (R[tr] ** 2).sum(1)

    dmg = fault != 0
    print("\n=== Gap 1: calibration (nested-LOO empirical vs in-sample chi2) ===")
    res1 = {}
    for h in healthy_ids:
        train_units = [u for u in healthy_ids if u != h]
        # nested fresh-unit healthy scores
        calib = []
        for u in train_units:
            s_u, _ = scores([v for v in train_units if v != u], unit == u)
            calib.append(s_u)
        calib = np.concatenate(calib)
        # final geometry on all 5 train units
        s_eval, s_train = scores(train_units, (unit == h) | dmg)
        m_h = (unit == h)[(unit == h) | dmg]
        s_hold, s_dmg = s_eval[m_h], s_eval[~m_h]
        obs = roc_auc_score(np.r_[np.zeros(s_hold.size), np.ones(s_dmg.size)],
                            np.r_[s_hold, s_dmg])
        pred_emp = (s_dmg[:, None] > calib[None, ::4]).mean()
        # chi2 in-sample as in exp07
        mu, var = s_train.mean(), s_train.var()
        d_eff, scale = 2 * mu ** 2 / var, var / (2 * mu)
        thr_chi = scale * chi2.ppf(0.95, d_eff)
        thr_emp = np.quantile(calib, 0.95)
        res1[codes[h]] = dict(
            obs=float(obs), pred_emp=float(pred_emp),
            gap_emp=float(pred_emp - obs),
            fpr_chi=float((s_hold > thr_chi).mean()),
            fpr_emp=float((s_hold > thr_emp).mean()))
        r = res1[codes[h]]
        print(f"holdout {codes[h]}: obs={obs:.3f} pred_emp={pred_emp:.3f} "
              f"gap={r['gap_emp']:+.3f} | FPR@5%: chi2={r['fpr_chi']:.3f} "
              f"emp={r['fpr_emp']:.3f}")
    g = np.array([r["gap_emp"] for r in res1.values()])
    fc = np.array([r["fpr_chi"] for r in res1.values()])
    fe = np.array([r["fpr_emp"] for r in res1.values()])
    print(f"empirical calibration gap: mean={g.mean():+.3f} "
          f"(chi2 in-sample from exp07: +0.027)")
    print(f"realized FPR @ nominal 5%: chi2={fc.mean():.3f}, emp={fe.mean():.3f}")

    print("\n=== Gap 2: AUROC vs number of training healthy units ===")
    res2 = {}
    for k in (2, 3, 4, 5):
        vals = []
        for h in healthy_ids:
            rest = [u for u in healthy_ids if u != h]
            for S in itertools.combinations(rest, k):
                s_eval, _ = scores(list(S), (unit == h) | dmg)
                m_h = (unit == h)[(unit == h) | dmg]
                vals.append(roc_auc_score(
                    np.r_[np.zeros(int(m_h.sum())), np.ones(int((~m_h).sum()))],
                    np.r_[s_eval[m_h], s_eval[~m_h]]))
        res2[k] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
        print(f"n_units={k}: AUROC={res2[k][0]:.3f} +- {res2[k][1]:.3f} "
              f"({res2[k][2]} fits)")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp08_calibration_units.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(calibration=res1, unit_sweep={str(k): v for k, v in
                                                     res2.items()}), fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
