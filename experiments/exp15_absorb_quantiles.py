"""Exp15: ABSORB the rival baseline into our geometry.

Research question (from a self-audit): W1-amplitude quantiles at 16 kHz
statistically tie our full mechanism (0.971 vs 0.969). If the framework's
claim is "the orbit geometry is a representation-agnostic nuisance
remover", then amplitude quantiles are just more chart coordinates. Feed
them to the SAME pipeline (standardize -> whiten(cond) -> orbit-local nn
-> norm) and see who explains whom.

Arms (identical geometry, only features change):
  chart45   : fused AR chart (current paper method, d=45)
  q64       : 64 amplitude quantiles of the 16 kHz-decimated window (d=64)
  fused109  : chart45 + q64 concatenated (d=109)
Reference: W1-amp-16k baseline (L1 distance to per-cond mean quantiles).

PRE-REGISTERED PREDICTIONS (before run):
  I15-1: geometry(q64) >= 0.965 - the geometry replicates the quantile
         baseline's information (absorption works at feature level).
  I15-2: fused109 > max(chart45, q64) AND fused109 >= 0.975 - errors are
         complementary (exp14), so joint whitening should exploit both.
  I15-3: fused109 beats W1-amp-16k in >= 5/6 paired rotations.
  I15-4: sd(fused109) < 0.031 (complementary errors cancel -> variance
         shrinks; in particular the K002/K005 rotations improve).
Honesty clause: if q64 alone ties everything (chart adds nothing), that
goes in the paper as a finding, not buried.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)


def run_geometry(X, fault, unit, cond, healthy_ids):
    aurocs = []
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        sc = geometry.Standardizer().fit(X[tr])
        Xs = sc.transform(X)
        Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
        cents = geometry.healthy_centroids(Xw[tr], cond[tr])
        s = np.linalg.norm(geometry.nearest_centroid_center(Xw, cents)[evm],
                           axis=1)
        aurocs.append(roc_auc_score(y, s))
    return np.array(aurocs)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    healthy_codes = [codes[i] for i in healthy_ids]

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    Y16 = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    q64 = np.quantile(Y16, QS, axis=1).T
    fused109 = np.hstack([chart45, q64])
    # robustness arm: quantiles at the ORIGINAL 64 kHz rate (chosen before
    # any sweep) - guards against "16 kHz was test-selected" objection
    q64raw = np.quantile(ds["Y"].astype(np.float64), QS, axis=1).T
    fused109_64k = np.hstack([chart45, q64raw])

    out = {"held_out_order": healthy_codes}
    for name, X in [("chart45", chart45), ("q64", q64),
                    ("fused109", fused109), ("fused109_64k", fused109_64k)]:
        a = run_geometry(X, fault, unit, cond, healthy_ids)
        out[name] = [float(x) for x in a]
        print(f"{name:<9} {a.mean():.3f}+-{a.std():.3f}  "
              + " ".join(f"{x:.3f}" for x in a))

    # reference baseline: W1-amp on the same 16 kHz quantiles
    ref = []
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        s = np.empty(int(evm.sum()))
        ce = cond[evm]
        for g in range(4):
            m = ce == g
            s[m] = np.abs(q64[evm][m] - q64[tr & (cond == g)].mean(0)).mean(1)
        ref.append(roc_auc_score(y, s))
    ref = np.array(ref)
    out["w1amp_16k"] = [float(x) for x in ref]
    print(f"{'w1amp16k':<9} {ref.mean():.3f}+-{ref.std():.3f}  "
          + " ".join(f"{x:.3f}" for x in ref))

    fu = np.array(out["fused109"])
    print(f"paired fused109-vs-w1amp16k: mean diff={np.mean(fu - ref):+.4f}, "
          f"wins {(fu > ref).sum()}/6")
    ch = np.array(out["chart45"])
    print(f"paired fused109-vs-chart45 : mean diff={np.mean(fu - ch):+.4f}, "
          f"wins {(fu > ch).sum()}/6")

    with open(os.path.join(RESULTS, "exp15_absorb.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp15_absorb.json")


if __name__ == "__main__":
    main()
