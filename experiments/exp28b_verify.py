"""Exp28b: skeptical verification of exp28's ms_vib=1.000-everywhere LOCO result.

The perfect separation demands a skeptical (anti-self-deception) check before
any claim. Two questions:
  (1) Is the win DYNAMICS or just ENERGY? ms_vib = per-channel [AR(24), log
      resid scale, log signal scale]. log-signal-scale IS amplitude. Decompose:
        ms_vib_full  : all 78 dims
        ms_vib_aronly: AR coeffs only (drop the 2 scale dims/channel) -> 72 dims
        ms_vib_scale : the 6 log-scale dims only (energy) -> if this alone hits
                       ~1.0, the win is energy (~amplitude), not dynamics.
  (2) Is it borderline or clean? Print residual-score ranges for one fold
      (health-train, health-test=held-out healthy recording, fault-test).

Reuses exp28_features.npz (no recompute). Same LOCO quotient protocol.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["health", "broken_bar", "winding_L", "winding_H",
           "bearing_outer_L", "bearing_inner_H"]
FAULTS = [c for c in CLASSES if c != "health"]
# ms_vib block layout: 3 channels x 26 dims = [24 AR | logresid | logsig]
AR_IDX = [i for i in range(78) if i % 26 < 24]
SCALE_IDX = [i for i in range(78) if i % 26 >= 24]


def quotient_scores(X, tr, cond, ev):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return np.linalg.norm(q, axis=1)


def loco(X, fault, cond):
    out = {}
    for fc in FAULTS:
        aus = []
        for g in range(6):
            sel = (fault == "health") | (fault == fc)
            Xs, fa, cn = X[sel], fault[sel], cond[sel]
            tr = (fa == "health") & (cn != g)
            ev = ((fa == "health") & (cn == g)) | ((fa == fc) & (cn == g))
            y = (fa[ev] == fc).astype(int)
            s = quotient_scores(Xs, tr, cn, ev)
            aus.append(roc_auc_score(y, s[ev]))
        out[fc] = float(np.mean(aus))
    return out


def main():
    z = np.load(os.path.join(RESULTS, "exp28_features.npz"), allow_pickle=True)
    fault, cond = z["fault"], z["cond"]
    msv = z["ms_vib"]
    variants = {
        "ms_vib_full": msv,
        "ms_vib_aronly": msv[:, AR_IDX],
        "ms_vib_scale": msv[:, SCALE_IDX],
        "amp_vib": z["amp_vib"],
    }
    print("=== LOCO AUROC by ms_vib decomposition (mean over 6 folds) ===")
    print(f"{'fault':<18} " + " ".join(f"{k:>13}" for k in variants))
    table = {k: loco(X, fault, cond) for k, X in variants.items()}
    for fc in FAULTS:
        print(f"{fc:<18} " + " ".join(f"{table[k][fc]:>13.3f}" for k in variants))
    print("means:")
    for k in variants:
        print(f"  {k:<14} {np.mean([table[k][fc] for fc in FAULTS]):.3f}")

    # (2) score distributions for one clean fold: held-out cond 0, broken_bar
    print("\n=== residual ranges, fold g=0, broken_bar, ms_vib_full ===")
    sel = (fault == "health") | (fault == "broken_bar")
    X, fa, cn = msv[sel], fault[sel], cond[sel]
    tr = (fa == "health") & (cn != 0)
    s = quotient_scores(X, tr, cn, None)
    h_tr = s[(fa == "health") & (cn != 0)]
    h_te = s[(fa == "health") & (cn == 0)]
    f_te = s[(fa == "broken_bar") & (cn == 0)]
    for name, arr in [("health-train(5 cond)", h_tr),
                      ("health-test(held-out cond0)", h_te),
                      ("fault-test(broken_bar cond0)", f_te)]:
        print(f"  {name:<30} n={len(arr):3d} "
              f"min={arr.min():.2f} med={np.median(arr):.2f} max={arr.max():.2f}")
    gap = f_te.min() - h_te.max()
    print(f"  separation gap (fault.min - health-test.max): {gap:+.2f} "
          f"({'CLEAN' if gap > 0 else 'overlap'})")

    json.dump({k: table[k] for k in variants},
              open(os.path.join(RESULTS, "exp28b_verify.json"), "w"),
              indent=2, default=float)
    print("\nsaved -> exp28b_verify.json")


if __name__ == "__main__":
    main()
