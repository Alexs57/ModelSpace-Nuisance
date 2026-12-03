"""Exp20: the anti-'just-Mahalanobis' design-space matrix.

The one-sentence rejection we must preempt: 'this is Mahalanobis distance
on AR features.' Answer with the same chart, same LOO protocol, and every
direct classical competitor a diagnostics or SHM specialist would name:

  glob_mahal   : global mean + global Ledoit-Wolf Mahalanobis
                 (no orbit, no scope - the textbook detector)
  percond_mahal: per-condition mean + PER-CONDITION LW covariance,
                 true condition granted at test (classic per-regime
                 monitoring; scope unpooled)
  pca_spe      : PCA (95% variance) squared reconstruction residual
                 (SPE / Q-statistic novelty detection), global
  percond_spe  : per-condition PCA-SPE, condition granted
  condreg_t2   : condition-regression residual + pooled-covariance T^2
                 (the SHM data-normalization recipe done with the
                 CORRECT scope; with one-hot conditions this equals
                 conditional centering + whiten(cond) - i.e., it lands
                 exactly on our measured-condition mechanism. The point
                 is the scope, not the name.)
  diag_nn      : nearest-centroid with DIAGONAL within-cond metric
                 (does the full covariance matter?)
  ours_nn      : our mechanism (reference)

Inputs: chart45 and fused109. Protocol identical to exp15.

PRE-REGISTERED PREDICTIONS (before run):
  Q20-1: ours_nn >= every classical variant on both charts, except
         condreg_t2 (which IS our measured-condition variant and may
         match or slightly exceed the nn version).
  Q20-2: glob_mahal <= ours_nn - 0.02 on chart45 (the orbit matters).
  Q20-3: pca_spe (global) <= 0.93 on chart45.
  Q20-4: on fused109, ours_nn (0.992) beats the best classical variant
         other than condreg_t2 by >= 0.01.
  Q20-5: diag_nn <= ours_nn - 0.01 on chart45 (correlations matter).
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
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
        res = {}
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            y = (fault[evm] != 0).astype(int)
            sc = geometry.Standardizer().fit(X[tr])
            Xs = sc.transform(X)

            scores = {}
            # ours (reference)
            W = geometry.fit_whitener(Xs[tr], cond[tr])
            Xw = Xs @ W
            cents = geometry.healthy_centroids(Xw[tr], cond[tr])
            scores["ours_nn"] = np.linalg.norm(
                geometry.nearest_centroid_center(Xw, cents), axis=1)[evm]
            # condreg_t2 = conditional centering + pooled whitening
            mu_c = {g: Xw[tr & (cond == g)].mean(0) for g in range(4)}
            R = Xw - np.stack([mu_c[g] for g in cond])
            scores["condreg_t2"] = np.linalg.norm(R, axis=1)[evm]
            # global Mahalanobis
            Wg = lw_inv_sqrt(Xs[tr])
            scores["glob_mahal"] = np.linalg.norm(
                (Xs - Xs[tr].mean(0)) @ Wg, axis=1)[evm]
            # per-condition Mahalanobis (per-cond covariance, c granted)
            s_pm = np.empty(Xs.shape[0])
            for g in range(4):
                m = cond == g
                trg = tr & m
                Wgc = lw_inv_sqrt(Xs[trg])
                s_pm[m] = np.linalg.norm(
                    (Xs[m] - Xs[trg].mean(0)) @ Wgc, axis=1)
            scores["percond_mahal"] = s_pm[evm]
            # PCA-SPE global
            pca = PCA(n_components=0.95).fit(Xs[tr])
            Z = pca.transform(Xs)
            rec = pca.inverse_transform(Z)
            scores["pca_spe"] = ((Xs - rec) ** 2).sum(1)[evm]
            # PCA-SPE per condition
            s_ps = np.empty(Xs.shape[0])
            for g in range(4):
                m = cond == g
                p = PCA(n_components=0.95).fit(Xs[tr & m])
                rec = p.inverse_transform(p.transform(Xs[m]))
                s_ps[m] = ((Xs[m] - rec) ** 2).sum(1)
            scores["percond_spe"] = s_ps[evm]
            # diagonal-metric nearest centroid
            resid = np.concatenate([Xs[tr & (cond == g)]
                                    - Xs[tr & (cond == g)].mean(0)
                                    for g in range(4)])
            d_inv = 1.0 / np.clip(resid.std(0), 1e-8, None)
            Xd = Xs * d_inv
            cents_d = geometry.healthy_centroids(Xd[tr], cond[tr])
            scores["diag_nn"] = np.linalg.norm(
                geometry.nearest_centroid_center(Xd, cents_d), axis=1)[evm]

            for k, s in scores.items():
                res.setdefault(k, []).append(roc_auc_score(y, s))
        out[fname] = {k: [float(x) for x in v] for k, v in res.items()}
        print(f"--- {fname} ---")
        for k, v in res.items():
            a = np.array(v)
            print(f"{k:<14} {a.mean():.3f}+-{a.std():.3f}", flush=True)

    with open(os.path.join(RESULTS, "exp20_samechart_matrix.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp20_samechart_matrix.json")


if __name__ == "__main__":
    main()
