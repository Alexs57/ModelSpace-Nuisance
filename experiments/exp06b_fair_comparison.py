"""Exp06b: fair comparisons at the CORRECTED best geometry (whiten by
condition-pooled healthy covariance -> unit variation counts as nuisance).

exp06 lessons being followed up: (i) whiten(cond) > whiten(cxu) for unit
generalization; (ii) W1-amplitude per-cond hit 0.957 - charts must now be
compared at the same, best geometry, with PAIRED per-rotation statistics.

Pre-registered predictions (2026-06-10, before run):
  L1 sig chart at best geometry <= ~0.93 (model-chart margin >= ~0.03 holds).
  L2 carrier ~ fused at best geometry (envelope adds <= ~0.01 detection).
  L3 W1-amplitude global drops >= ~0.03 vs its per-cond version.
  L4 paired: fused/whiten(cond)/nn beats W1-amp per-cond in >= 5/6 rotations.
"""
import importlib.util
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import data_paderborn, geometry, models  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "exp06", os.path.join(HERE, "exp06_baselines_ablation.py"))
exp06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp06)

RESULTS = os.path.join(os.path.dirname(HERE), "results")
BAND = (2000.0, 12000.0)


def main():
    ds = data_paderborn.load(subset="real")
    Y, fault, cond, unit = ds["Y"], ds["fault"], ds["cond"], ds["bearing"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, band=BAND)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    carrier = np.hstack([A_c, S_c])
    sig = models.signal_features(Y, n_bands=16)
    QUANT = exp06.quantile_features(Y)
    print("features built")

    def geom(X, whiten, center):
        def fn(tr, evm):
            sc = geometry.Standardizer().fit(X[tr])
            Xs = sc.transform(X)
            if whiten is not None:
                Xs = Xs @ geometry.fit_whitener(Xs[tr], whiten[tr])
            if center == "nn":
                cents = geometry.healthy_centroids(Xs[tr], cond[tr])
                R = geometry.nearest_centroid_center(Xs, cents)
            else:
                R = Xs - Xs[tr].mean(0)
            return np.linalg.norm(R[evm], axis=1)
        return fn

    def w1(per_cond):
        def fn(tr, evm):
            s = np.empty(int(evm.sum()))
            ce = cond[evm]
            if per_cond:
                for g in sorted(set(cond)):
                    ref = QUANT[tr & (cond == g)].mean(0)
                    s[ce == g] = np.abs(QUANT[evm][ce == g] - ref).mean(1)
            else:
                ref = QUANT[tr].mean(0)
                s[:] = np.abs(QUANT[evm] - ref).mean(1)
            return s
        return fn

    methods = {
        "fused  whiten(cond)+nn": geom(fused, cond, "nn"),
        "fused  whiten(cond)+global": geom(fused, cond, "global"),
        "carrier whiten(cond)+nn": geom(carrier, cond, "nn"),
        "sig    whiten(cond)+nn": geom(sig, cond, "nn"),
        "W1-amp per-cond": w1(True),
        "W1-amp global": w1(False),
    }

    per_rot = {}
    for name, fn in methods.items():
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int),
                                        fn(tr, evm)))
        per_rot[name] = aurocs
        print(f"{name:<28} AUROC={np.mean(aurocs):.3f} +- {np.std(aurocs):.3f}")

    a = np.array(per_rot["fused  whiten(cond)+nn"])
    b = np.array(per_rot["W1-amp per-cond"])
    wins = int((a > b).sum())
    print(f"\npaired fused-vs-W1amp: mean diff={np.mean(a - b):+.3f}, "
          f"wins {wins}/6, per-rotation diffs="
          + " ".join(f"{d:+.3f}" for d in (a - b)))
    for n in ("sig    whiten(cond)+nn", "carrier whiten(cond)+nn"):
        c = np.array(per_rot[n])
        print(f"paired fused-vs-[{n.strip()}]: mean diff={np.mean(a - c):+.3f}, "
              f"wins {int((a > c).sum())}/6")

    path = os.path.join(RESULTS, "exp06b_fair_comparison.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: dict(per_rotation=v, mean=float(np.mean(v)),
                           sd=float(np.std(v))) for k, v in per_rot.items()},
                  fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
