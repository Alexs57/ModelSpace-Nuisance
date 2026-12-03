"""Exp20b: can the label-free nearest-centroid statistic take the
per-condition-covariance gain found in exp20?

exp20 found percond_mahal (TRUE condition granted at test + per-cond LW
covariance) at 0.970/0.995, slightly above our pooled-covariance nn
(0.969/0.992). The covariance refinement is fully consistent with
Prop 1 (scope = within-condition across-unit; pooling across conditions
was an implementation convenience, not theory). Test: QDA-style
nearest-centroid with per-condition metrics,
  s(x) = min_c ||W_c (x - mu_c)||,
no condition label at test.

PRE-REGISTERED PREDICTIONS (before run):
  R20b-1: fused109 nn-percond >= 0.992 (matches or beats pooled nn).
  R20b-2: nn-percond within 0.002 of label-granted percond_mahal on
          fused109 (the test-time label is nearly free; Prop 3 logic).
  R20b-3: same ordering holds on chart45 (>= 0.969, within 0.003 of
          0.970).
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)


def lw_inv_sqrt(X, eps=1e-6):
    lam, V = np.linalg.eigh(LedoitWolf().fit(X).covariance_)
    return V @ np.diag(1.0 / np.sqrt(np.clip(lam, eps, None))) @ V.T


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
    FEATS = {"chart45": chart45, "fused109": np.hstack([chart45, q64])}

    out = {}
    for fname, X in FEATS.items():
        aur = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            y = (fault[evm] != 0).astype(int)
            sc = geometry.Standardizer().fit(X[tr])
            Xs = sc.transform(X)
            dists = []
            for g in range(4):
                trg = tr & (cond == g)
                Wg = lw_inv_sqrt(Xs[trg])
                dists.append(np.linalg.norm(
                    (Xs - Xs[trg].mean(0)) @ Wg, axis=1))
            s = np.min(np.stack(dists), axis=0)
            aur.append(roc_auc_score(y, s[evm]))
        out[fname] = [float(x) for x in aur]
        a = np.array(aur)
        print(f"{fname:<9} nn-percond {a.mean():.3f}+-{a.std():.3f}  "
              + " ".join(f"{x:.3f}" for x in a), flush=True)

    with open(os.path.join(RESULTS, "exp20b_percond_nn.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp20b_percond_nn.json")


if __name__ == "__main__":
    main()
