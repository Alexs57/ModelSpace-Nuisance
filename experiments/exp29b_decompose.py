"""Exp29b: skeptical decomposition of exp29's ms_vib>=0.996-on-all-23 LOCO result.

ms_vib = 1.000 on 22 of 23 classes (0.996 on the last) is striking enough to
invite the "it is just energy / an artifact" attack at the all-class scale, not
just on the original five (exp28b answered it for broken_bar). Re-run the same
control across EVERY LOCO-eligible class, reusing exp29_features.npz (no
recompute): decompose the per-channel vibration chart [AR(24) | log resid scale |
log signal scale] into
    ms_vib_full   : all 78 dims
    ms_vib_aronly : AR coefficients only (drop the 2 scale dims/channel) -> 72
    ms_vib_scale  : the 6 log-scale (energy) dims only
If ms_vib_aronly stays ~1.0 broadly while ms_vib_scale sits near the amplitude
level, the win is dynamics, not energy in disguise -- across all 23 classes.

PRE-REGISTERED PREDICTIONS (committed before the decomposition run):
  P29b-1 (dynamics not energy, broadly): ms_vib_aronly >= 0.99 on a strict
         MAJORITY of the 23 classes; its mean stays within 0.01 of ms_vib_full.
         Dropping energy does not break the separation.
  P29b-2 (energy alone is weak): ms_vib_scale mean is BELOW ms_vib_aronly mean
         by > 0.10, i.e. the six energy coordinates alone do not carry the win;
         they sit near the amplitude baseline (exp29 amp_vib mean 0.883).
  HONESTY: if ms_vib_scale alone reaches ~ms_vib_full (energy carries it), the
         "dynamics" framing is wrong and must be retracted for the all-class
         claim, not just softened.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
N_COND = 6
# ms_vib block layout: 3 channels x 26 dims = [24 AR | logresid | logsig]
AR_IDX = [i for i in range(78) if i % 26 < 24]
SCALE_IDX = [i for i in range(78) if i % 26 >= 24]


def quotient_auroc(X, tr, cond, ev, y):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return roc_auc_score(y, np.linalg.norm(q[ev], axis=1))


def loco(X, fault, cond, fc):
    sel = (fault == "health") | (fault == fc)
    Xs, fa, cn = X[sel], fault[sel], cond[sel]
    aus = []
    for g in range(N_COND):
        tr = (fa == "health") & (cn != g)
        ev = ((fa == "health") & (cn == g)) | ((fa == fc) & (cn == g))
        y = (fa[ev] == fc).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        aus.append(quotient_auroc(Xs, tr, cn, ev, y))
    return float(np.mean(aus)) if aus else float("nan")


def main():
    z = np.load(os.path.join(RESULTS, "exp29_features.npz"), allow_pickle=True)
    fault, cond = z["fault"], z["cond"]
    msv = z["ms_vib"]
    eligible = sorted(c for c in np.unique(fault) if c != "health")
    variants = {
        "ms_vib_full": msv,
        "ms_vib_aronly": msv[:, AR_IDX],
        "ms_vib_scale": msv[:, SCALE_IDX],
    }
    tab = {k: {fc: loco(X, fault, cond, fc) for fc in eligible}
           for k, X in variants.items()}

    print(f"{'fault':<42} " + " ".join(f"{k:>14}" for k in variants))
    for fc in eligible:
        print(f"{fc:<42} " + " ".join(f"{tab[k][fc]:>14.3f}" for k in variants))
    means = {k: float(np.mean([tab[k][fc] for fc in eligible])) for k in variants}
    print("means: " + " ".join(f"{k}={means[k]:.3f}" for k in variants))

    aronly_ge99 = sum(1 for fc in eligible if tab["ms_vib_aronly"][fc] >= 0.99)
    p1 = (aronly_ge99 > len(eligible) / 2 and
          abs(means["ms_vib_aronly"] - means["ms_vib_full"]) <= 0.01)
    p2 = means["ms_vib_aronly"] - means["ms_vib_scale"] > 0.10
    print("\n=== pre-registered checks ===")
    print(f"P29b-1 ar-only>=0.99 on majority & within 0.01 of full: {p1}  "
          f"({aronly_ge99}/{len(eligible)} ge0.99; "
          f"full {means['ms_vib_full']:.3f} vs aronly {means['ms_vib_aronly']:.3f})")
    print(f"P29b-2 scale-alone weak (aronly-scale>0.10): {p2}  "
          f"(aronly {means['ms_vib_aronly']:.3f} vs scale {means['ms_vib_scale']:.3f})")

    json.dump(dict(per_fault=tab, means=means,
                   aronly_ge99=aronly_ge99, n=len(eligible),
                   checks=dict(P29b_1=bool(p1), P29b_2=bool(p2))),
              open(os.path.join(RESULTS, "exp29b_decompose.json"), "w"),
              indent=2, default=float)
    print("\nsaved -> exp29b_decompose.json")


if __name__ == "__main__":
    main()
