"""Exp20c: support curves for the per-condition-metric candidate
(fused109 + per-cond LW + label-free nearest-centroid, exp20b: 0.997).

ADOPTION RULE (pre-registered): adopt as the paper's headline iff
  (i)  nested operating point: TPR >= 0.92 at FPR <= 0.01;
  (ii) units curve >= pooled version at every k in {2,3,4,5};
  (iii) data curve >= pooled at m >= 20 (small-m regression acceptable
        if reported - per-cond covariance from 25 windows/cond at d=109
        leans hard on shrinkage).
Otherwise: keep pooled headline, report per-cond as the data-rich
corner of the design space.

PRE-REGISTERED PREDICTIONS (before run):
  S20c-1: nested FPR <= 0.01, TPR >= 0.92 (operating point survives).
  S20c-2: units curve k=2: percond within 0.01 of pooled 0.961 (small-k
          penalty bounded by shrinkage); k>=3: percond >= pooled.
  S20c-3: data curve m=5: percond BELOW pooled 0.983 (covariance
          hunger); m>=20: percond >= pooled.
"""
import json
import os
import sys
from itertools import combinations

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


def percond_scores(Xs, tr, cond):
    dists = []
    for g in range(4):
        trg = tr & (cond == g)
        Wg = lw_inv_sqrt(Xs[trg])
        dists.append(np.linalg.norm((Xs - Xs[trg].mean(0)) @ Wg, axis=1))
    return np.min(np.stack(dists), axis=0)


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
    X = np.hstack([chart45, q64])
    out = {}

    # (i) nested leave-one-unit operating point (exp16 protocol)
    ops = dict(fpr=[], tpr=[])
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        sc = geometry.Standardizer().fit(X[tr])
        Xs = sc.transform(X)
        s_dep = percond_scores(Xs, tr, cond)
        nest = []
        for u2 in [u for u in healthy_ids if u != h]:
            tr2 = (fault == 0) & (unit != h) & (unit != u2)
            sc2 = geometry.Standardizer().fit(X[tr2])
            Xs2 = sc2.transform(X)
            s2 = percond_scores(Xs2, tr2, cond)
            nest.append(s2[(unit == u2) & (fault == 0)])
        thr = float(np.quantile(np.concatenate(nest), 0.95))
        ops["fpr"].append(float((s_dep[(unit == h) & (fault == 0)] > thr).mean()))
        ops["tpr"].append(float((s_dep[fault != 0] > thr).mean()))
    out["op_point"] = ops
    print(f"(i) nested op point: FPR {np.mean(ops['fpr']):.3f} "
          f"TPR {np.mean(ops['tpr']):.3f}", flush=True)

    # (ii) units curve
    out["units"] = {}
    for k in [2, 3, 4, 5]:
        vals = []
        for h in healthy_ids:
            evm = np.flatnonzero((unit == h) | (fault != 0))
            y = (fault[evm] != 0).astype(int)
            for S in combinations([u for u in healthy_ids if u != h], k):
                tr = (fault == 0) & np.isin(unit, S)
                sc = geometry.Standardizer().fit(X[tr])
                Xs = sc.transform(X)
                s = percond_scores(Xs, tr, cond)
                vals.append(roc_auc_score(y, s[evm]))
        out["units"][k] = dict(mean=float(np.mean(vals)),
                               sd=float(np.std(vals)))
        print(f"(ii) k={k}: {np.mean(vals):.3f}+-{np.std(vals):.3f}",
              flush=True)

    # (iii) data curve (exp13 protocol: first m windows per cell)
    out["data"] = {}
    for m in [5, 10, 20, 40, 80]:
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = np.flatnonzero((unit == h) | (fault != 0))
            idx = []
            for u in set(unit[tr]):
                for c in range(4):
                    cell = np.flatnonzero(tr & (unit == u) & (cond == c))
                    idx.extend(cell[:m])
            idx = np.asarray(idx)
            trm = np.zeros(len(fault), bool)
            trm[idx] = True
            sc = geometry.Standardizer().fit(X[trm])
            Xs = sc.transform(X)
            s = percond_scores(Xs, trm, cond)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int),
                                        s[evm]))
        out["data"][m] = dict(mean=float(np.mean(aurocs)),
                              sd=float(np.std(aurocs)))
        print(f"(iii) m={m}: {np.mean(aurocs):.3f}+-{np.std(aurocs):.3f}",
              flush=True)

    with open(os.path.join(RESULTS, "exp20c_percond_support.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp20c_percond_support.json")


if __name__ == "__main__":
    main()
