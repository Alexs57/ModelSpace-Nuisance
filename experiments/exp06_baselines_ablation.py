"""Exp06: detection baselines (plan section 4.4 list, classical part) and
component ablations of our pipeline. Protocol everywhere: leave-one-healthy-
unit-out (6 rotations), train on 5 healthy units only, AUROC over held-out
healthy unit vs all damaged units; mean +- sd across rotations.
Per-condition baselines receive the window's condition label (M1 parity).

Pre-registered predictions (2026-06-10, before run):
  K1 full pipeline (fused chart, whiten cond x unit, orbit-local nn)
     >= best classical baseline + ~0.03 AUROC.
  K2 removing whitening costs >= ~0.05.
  K3 removing orbit-local centering (global mean instead) costs >= ~0.03.
  K4 best classical lands 0.80-0.90; named guess: per-condition
     kurtosis-Mahalanobis or per-condition spectral kNN.
Honest risk: kurtosis IS the textbook bearing-damage feature; if a per-
condition kurtosis baseline matches ~0.93, the detection margin claim
weakens and the paper leans more on theory + typing + interpretability.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)


def chunked(n, size=512):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def stat_features(Y):
    out = np.empty((Y.shape[0], 5))
    for sl in chunked(Y.shape[0]):
        X = Y[sl].astype(np.float64)
        mu = X.mean(1, keepdims=True)
        xc = X - mu
        m2 = (xc ** 2).mean(1)
        m3 = (xc ** 3).mean(1)
        m4 = (xc ** 4).mean(1)
        rms = np.sqrt(m2)
        peak = np.abs(xc).max(1)
        out[sl, 0] = np.log(rms + 1e-12)
        out[sl, 1] = m4 / (m2 ** 2 + 1e-24) - 3.0          # kurtosis
        out[sl, 2] = peak / (rms + 1e-12)                  # crest
        out[sl, 3] = m3 / (m2 ** 1.5 + 1e-24)              # skew
        out[sl, 4] = np.log(peak + 1e-12)
    return out


def quantile_features(Y, n_q=64):
    qs = np.linspace(0.01, 0.99, n_q)
    out = np.empty((Y.shape[0], n_q))
    for sl in chunked(Y.shape[0]):
        out[sl] = np.quantile(Y[sl].astype(np.float64), qs, axis=1).T
    return out


def psd_cdf_features(Y, n_bands=128):
    out = np.empty((Y.shape[0], n_bands))
    for sl in chunked(Y.shape[0]):
        spec = np.abs(np.fft.rfft(Y[sl].astype(np.float64), axis=1)) ** 2
        spec = spec[:, 1:]
        bands = np.stack([b.mean(1) for b in
                          np.array_split(spec, n_bands, axis=1)], axis=1)
        P = bands / (bands.sum(1, keepdims=True) + 1e-24)
        out[sl] = np.cumsum(P, axis=1)
    return out


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    Y, fault, cond, unit = ds["Y"], ds["fault"], ds["cond"], ds["bearing"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    cu = cond * 100 + unit

    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, band=BAND)
    charts = {
        "fused": np.hstack([A_c, S_c, A_e, S_e]),
        "carrier": np.hstack([A_c, S_c]),
        "envelope": np.hstack([A_e, S_e]),
        "sig": models.signal_features(Y, n_bands=16),
    }
    STAT = stat_features(Y)
    QUANT = quantile_features(Y)
    PCDF = psd_cdf_features(Y)
    print(f"features built ({time.time() - t0:.0f}s)")

    def geom_score(X, whiten, center):
        def fn(tr, evm):
            sc = geometry.Standardizer().fit(X[tr])
            Xs = sc.transform(X)
            if whiten == "cu":
                Xs = Xs @ geometry.fit_whitener(Xs[tr], cu[tr])
            elif whiten == "cond":
                Xs = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
            if center == "nn":
                cents = geometry.healthy_centroids(Xs[tr], cond[tr])
                R = geometry.nearest_centroid_center(Xs, cents)
            else:
                R = Xs - Xs[tr].mean(0)
            return np.linalg.norm(R[evm], axis=1)
        return fn

    def maha_score(F, per_cond):
        def fn(tr, evm):
            s = np.empty(int(evm.sum()))
            Fe, ce = F[evm], cond[evm]
            groups = sorted(set(cond)) if per_cond else [None]
            for g in groups:
                trm = tr & (cond == g) if g is not None else tr
                em = (ce == g) if g is not None else np.ones(len(ce), bool)
                mu = F[trm].mean(0)
                P = np.linalg.inv(LedoitWolf().fit(F[trm]).covariance_)
                d = Fe[em] - mu
                s[em] = np.sqrt(np.einsum("ij,jk,ik->i", d, P, d))
            return s
        return fn

    def knn_score(F, per_cond, k=5):
        def fn(tr, evm):
            sc = geometry.Standardizer().fit(F[tr])
            Fs = sc.transform(F)
            s = np.empty(int(evm.sum()))
            ce = cond[evm]
            groups = sorted(set(cond)) if per_cond else [None]
            for g in groups:
                trm = tr & (cond == g) if g is not None else tr
                em = (ce == g) if g is not None else np.ones(len(ce), bool)
                nn = NearestNeighbors(n_neighbors=k).fit(Fs[trm])
                dist, _ = nn.kneighbors(Fs[evm][em])
                s[em] = dist.mean(1)
            return s
        return fn

    def ocsvm_score(F):
        def fn(tr, evm):
            sc = geometry.Standardizer().fit(F[tr])
            m = OneClassSVM(nu=0.1, gamma="scale").fit(sc.transform(F[tr]))
            return -m.decision_function(sc.transform(F[evm]))
        return fn

    def iforest_score(F):
        def fn(tr, evm):
            m = IsolationForest(n_estimators=200, random_state=0).fit(F[tr])
            return -m.score_samples(F[evm])
        return fn

    def ref_dist_score(F, per_cond=True):
        def fn(tr, evm):
            s = np.empty(int(evm.sum()))
            ce = cond[evm]
            for g in sorted(set(cond)):
                ref = F[tr & (cond == g)].mean(0)
                em = ce == g
                s[em] = np.abs(F[evm][em] - ref).mean(1)
            return s
        return fn

    methods = {
        "[ours] fused whiten(cxu)+nn": geom_score(charts["fused"], "cu", "nn"),
        "[abl] fused whiten(cond)+nn": geom_score(charts["fused"], "cond", "nn"),
        "[abl] fused no-whiten+nn": geom_score(charts["fused"], "none", "nn"),
        "[abl] fused whiten(cxu)+global": geom_score(charts["fused"], "cu", "global"),
        "[abl] carrier whiten(cxu)+nn": geom_score(charts["carrier"], "cu", "nn"),
        "[abl] envelope whiten(cxu)+nn": geom_score(charts["envelope"], "cu", "nn"),
        "[abl] sig-chart whiten(cxu)+nn": geom_score(charts["sig"], "cu", "nn"),
        "[base] naive modelspace (no whiten, global)":
            geom_score(charts["fused"], "none", "global"),
        "[base] stat-maha per-cond": maha_score(STAT, True),
        "[base] stat-maha global": maha_score(STAT, False),
        "[base] sig-kNN per-cond": knn_score(charts["sig"], True),
        "[base] sig-kNN global": knn_score(charts["sig"], False),
        "[base] OC-SVM (sig)": ocsvm_score(charts["sig"]),
        "[base] IsolationForest (sig)": iforest_score(charts["sig"]),
        "[base] W1-amplitude per-cond": ref_dist_score(QUANT),
        "[base] W1-spectrum per-cond": ref_dist_score(PCDF),
    }

    results = {}
    for name, fn in methods.items():
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            s = fn(tr, evm)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
        results[name] = (float(np.mean(aurocs)), float(np.std(aurocs)))
        print(f"{name:<46} AUROC={results[name][0]:.3f} +- {results[name][1]:.3f}")

    print("\nsorted:")
    for name, (m, s) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        print(f"  {m:.3f} +- {s:.3f}  {name}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp06_baselines_ablation.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: dict(mean=v[0], sd=v[1]) for k, v in results.items()},
                  fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
