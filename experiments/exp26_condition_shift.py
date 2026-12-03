"""Exp26: leave-one-CONDITION-out detection (option B; robustness attack 2/5).

The paper's headline is leave-one-UNIT-out with all 4 conditions SEEN, where the
model-space chart only TIES the amplitude baseline (0.969 vs 0.971). The thesis
("strip the operating-condition nuisance") makes a stronger, untested
prediction: detect faults under a working condition NEVER seen in training.
There the orbit/whitening, which models condition as a low-dim shared structure,
should beat amplitude statistics, which need the unseen condition's own healthy
reference.

For each held-out condition g*, fit geometry on healthy windows from the other
3 conditions (all units); evaluate detection (faulty vs healthy units) on the
windows AT condition g*. Same pipeline for every arm; only the features and the
condition model change:
  chart_quot : chart45, whiten, project out the 3-condition orbit span (quotient
               -- condition-invariant by construction), residual norm
  chart_nn3  : chart45, whiten, min distance to the 3 SEEN condition centroids
  amp_quot   : q64 amplitude quantiles through the SAME whiten+quotient pipeline
  amp_nn3    : q64, min distance to the 3 seen condition means
  amp_global : q64, distance to the global healthy mean (no condition model)
Averaged over the 4 held-out conditions. The decisive comparison is
chart_quot vs amp_quot (same pipeline, only the representation differs).

PRE-REGISTERED PREDICTIONS (before run):
  I26-1: best model-space arm beats best amplitude arm by > 0.03 on the unseen
         condition (decisive, unlike the leave-one-unit-out tie).
  I26-2: chart_quot > amp_quot on >= 3 of 4 held-out conditions (the model-space
         representation's condition structure generalizes; amplitude's does not).
  I26-3: the model-space advantage here exceeds the leave-one-unit-out gap
         (~ -0.002); condition shift is where model space pays off.
  Honesty clause: if amplitude generalizes across the unseen condition as well
  as the chart (gap <= 0.03), the hypothesis is REJECTED and reported as such --
  the star condition design may put the held-out condition outside the seen
  orbit span, in which case no label-free quotient can strip it (Prop A.4).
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


def build_features(ds):
    cache = os.path.join(RESULTS, "exp26_features.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["chart45"], z["q64"]
    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e]).astype(np.float32)
    Y16 = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    q64 = np.quantile(Y16, QS, axis=1).T.astype(np.float32)
    np.savez(cache, chart45=chart45, q64=q64)
    return chart45, q64


def quotient_score(X, tr, cond, ev):
    """Standardize + whiten(within-cond) + project out the orbit span, then
    distance from the healthy mean in the quotient. Condition-invariant."""
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return np.linalg.norm(q[ev], axis=1)


def nn_score(X, tr, cond, ev):
    """Standardize + whiten + min distance to the SEEN condition centroids."""
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
    return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents)[ev], axis=1)


def global_score(X, tr, ev):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    return np.linalg.norm((Xs - Xs[tr].mean(0))[ev], axis=1)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    chart45, q64 = build_features(ds)
    print(f"features chart45 {chart45.shape} q64 {q64.shape}", flush=True)

    arms = ["chart_quot", "chart_nn3", "amp_quot", "amp_nn3", "amp_global"]
    res = {a: [] for a in arms}
    for g in range(4):
        tr = (fault == 0) & (cond != g)
        ev = cond == g
        y = (fault[ev] != 0).astype(int)
        scores = {
            "chart_quot": quotient_score(chart45, tr, cond, ev),
            "chart_nn3": nn_score(chart45, tr, cond, ev),
            "amp_quot": quotient_score(q64, tr, cond, ev),
            "amp_nn3": nn_score(q64, tr, cond, ev),
            "amp_global": global_score(q64, tr, ev),
        }
        line = [f"cond{g}(n_pos={int(y.sum())})"]
        for a in arms:
            au = roc_auc_score(y, scores[a])
            res[a].append(au)
            line.append(f"{a}={au:.3f}")
        print("  " + " ".join(line), flush=True)

    summ = {a: (float(np.mean(res[a])), float(np.std(res[a]))) for a in arms}
    print()
    for a in arms:
        print(f"{a:<11} {summ[a][0]:.3f}+-{summ[a][1]:.3f}")
    ms_best = max(summ["chart_quot"][0], summ["chart_nn3"][0])
    amp_best = max(summ["amp_quot"][0], summ["amp_nn3"][0], summ["amp_global"][0])
    cq, aq = np.array(res["chart_quot"]), np.array(res["amp_quot"])
    print(f"\nmodel-space best {ms_best:.3f} | amplitude best {amp_best:.3f} "
          f"| gap {ms_best - amp_best:+.3f}")
    print(f"chart_quot vs amp_quot: mean {np.mean(cq - aq):+.3f}, "
          f"wins {(cq > aq).sum()}/4")
    print(f"I26-1 ms-best beats amp-best by >0.03: {ms_best - amp_best > 0.03} "
          f"({ms_best - amp_best:+.3f})")
    print(f"I26-2 chart_quot>amp_quot in >=3/4: {(cq > aq).sum() >= 3} "
          f"({(cq > aq).sum()}/4)")
    print(f"I26-3 gap exceeds LOUO tie (-0.002): {ms_best - amp_best > -0.002}")

    out = dict(per_cond={a: [float(x) for x in res[a]] for a in arms},
               summary={a: list(summ[a]) for a in arms},
               ms_best=ms_best, amp_best=amp_best, gap=ms_best - amp_best,
               chart_quot_vs_amp_quot_wins=int((cq > aq).sum()))
    with open(os.path.join(RESULTS, "exp26_condition_shift.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp26_condition_shift.json")


if __name__ == "__main__":
    main()
