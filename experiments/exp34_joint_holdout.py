"""Exp34: JOINT unit x condition hold-out on Paderborn (added during review).

No earlier experiment holds out an unseen unit AND
an unseen operating condition at once (Paderborn LOUO keeps all conditions;
exp26 LOCO keeps all units; motor has one specimen). Paderborn supports the
joint protocol directly: 6 healthy units x 4 conditions.

For every (held-out healthy unit h, held-out condition g) pair (24 folds) the
SAME evaluation set is scored under three training protocols:
  LOUO  : train healthy, unit != h            (all conditions seen)
  LOCO  : train healthy, cond != g            (unit h seen at other conds)
  JOINT : train healthy, unit != h, cond != g (both nuisances unseen)
Evaluation set: unit h's healthy windows at g  vs  all damaged bearings at g.
Arms (exp26 pipelines, cached exp26 features, nothing re-tuned):
  chart_nn  : chart45, standardize, whiten(cond), min distance to the seen
              condition centroids (deployed form, Alg. 1)
  chart_quot: chart45, whiten, project out the seen orbit span (quotient)
  fused_nn  : chart45 + q64 (fused109), as chart_nn
  amp_nn    : q64 through the same geometry
  amp_global: q64, distance to the global healthy mean (no condition model)
Conditions: 0 = N15_M07_F10, 1 = N09_M07_F10 (the single 900 rpm condition,
outside the span of the other three, which all run at 1500 rpm),
2 = N15_M01_F10 (torque), 3 = N15_M07_F04 (radial force).

PRE-REGISTERED PREDICTIONS (written before the run):
  J34-1: in-span held-out conditions (g in {0,2,3}): JOINT chart_nn mean
         AUROC over the 18 folds >= 0.93 -- condition interpolation stays
         feasible with an unseen unit (map: transverse cell).
  J34-2: out-of-span speed condition (g = 1): JOINT chart_nn and chart_quot
         means both < 0.85 -- extrapolation is the on-orbit side (Prop A.4),
         as exp26 found with units seen (0.73-0.75).
  J34-3: a second unseen nuisance cannot help: for chart_nn, the JOINT mean
         is <= min(LOUO mean, LOCO mean) + 0.01, separately for in-span and
         speed conditions.
  J34-4: on g = 1 the best amplitude arm beats the best chart arm (as exp26:
         amplitude statistics are less speed-sensitive).
  J34-5: on in-span conditions, LOUO - JOINT for chart_nn is <= 0.05 (holding
         out an in-span condition costs little on top of the unseen unit).
Honesty clause: if J34-1 fails, the paper's interpolation claim does not
survive unseen units and must be restricted to seen units.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def _whiten(X, tr, cond):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    return Xs @ geometry.fit_whitener(Xs[tr], cond[tr])


def nn_score(X, tr, cond, ev):
    Xw = _whiten(X, tr, cond)
    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
    return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents)[ev], axis=1)


def quot_score(X, tr, cond, ev):
    Xw = _whiten(X, tr, cond)
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return np.linalg.norm(q[ev], axis=1)


def global_score(X, tr, ev):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    return np.linalg.norm((Xs - Xs[tr].mean(0))[ev], axis=1)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy = [i for i, c in enumerate(codes) if c.startswith("K0")]
    z = np.load(os.path.join(RESULTS, "exp26_features.npz"))
    chart45, q64 = z["chart45"].astype(np.float64), z["q64"].astype(np.float64)
    fused = np.hstack([chart45, q64])
    feats = {"chart": chart45, "fused": fused, "amp": q64}

    protocols = ["LOUO", "LOCO", "JOINT"]
    arms = ["chart_nn", "chart_quot", "fused_nn", "amp_nn", "amp_global"]
    res = {p: {a: np.full((len(healthy), 4), np.nan) for a in arms}
           for p in protocols}
    for i, h in enumerate(healthy):
        for g in range(4):
            ev = (cond == g) & ((unit == h) | (fault != 0))
            y = (fault[ev] != 0).astype(int)
            trs = {"LOUO": (fault == 0) & (unit != h),
                   "LOCO": (fault == 0) & (cond != g),
                   "JOINT": (fault == 0) & (unit != h) & (cond != g)}
            for p, tr in trs.items():
                s = {"chart_nn": nn_score(feats["chart"], tr, cond, ev),
                     "fused_nn": nn_score(feats["fused"], tr, cond, ev),
                     "amp_nn": nn_score(feats["amp"], tr, cond, ev),
                     "amp_global": global_score(feats["amp"], tr, ev)}
                # the quotient needs >= 2 seen conditions to define a span;
                # under LOUO all 4 are seen, so it is defined in every protocol
                s["chart_quot"] = quot_score(feats["chart"], tr, cond, ev)
                for a in arms:
                    res[p][a][i, g] = roc_auc_score(y, s[a])
        print(f"unit {codes[h]} done", flush=True)

    inspan, speed = [0, 2, 3], [1]
    summ = {}
    for p in protocols:
        summ[p] = {}
        for a in arms:
            M = res[p][a]
            summ[p][a] = dict(per_cond=[float(x) for x in M.mean(0)],
                              inspan=float(M[:, inspan].mean()),
                              speed=float(M[:, speed].mean()),
                              inspan_min=float(M[:, inspan].min()),
                              speed_sd=float(M[:, speed].std()))
    print()
    for p in protocols:
        for a in arms:
            d = summ[p][a]
            print(f"{p:<5} {a:<10} in-span {d['inspan']:.3f} (min {d['inspan_min']:.3f})"
                  f"  speed {d['speed']:.3f}+-{d['speed_sd']:.3f}  per-cond "
                  + " ".join(f"{x:.3f}" for x in d["per_cond"]))
        print()

    J, L, C = summ["JOINT"], summ["LOUO"], summ["LOCO"]
    chk = {
        "J34-1": J["chart_nn"]["inspan"] >= 0.93,
        "J34-2": (J["chart_nn"]["speed"] < 0.85) and (J["chart_quot"]["speed"] < 0.85),
        "J34-3": all(J["chart_nn"][k] <= min(L["chart_nn"][k], C["chart_nn"][k]) + 0.01
                     for k in ("inspan", "speed")),
        "J34-4": max(J["amp_nn"]["speed"], J["amp_global"]["speed"])
                 > max(J["chart_nn"]["speed"], J["chart_quot"]["speed"]),
        "J34-5": L["chart_nn"]["inspan"] - J["chart_nn"]["inspan"] <= 0.05,
    }
    for k, v in chk.items():
        print(f"{k}: {'HIT' if v else 'MISS'}")

    out = dict(codes_heldout=[codes[h] for h in healthy],
               per_fold={p: {a: res[p][a].tolist() for a in arms} for p in protocols},
               summary=summ, predictions={k: bool(v) for k, v in chk.items()})
    with open(os.path.join(RESULTS, "exp34_joint_holdout.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp34_joint_holdout.json")


if __name__ == "__main__":
    main()
