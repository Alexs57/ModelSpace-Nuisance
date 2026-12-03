"""Exp29c: the "is 1.000 real or recording-novelty?" null control, generalized
to all 23 LOCO-eligible motor classes (exp28b did this for broken_bar only).

ms_vib = 1.000 on 22/23 classes is the kind of perfect score that demands a
leakage check. The worry: with one recording per fault, the quotient detector
might be flagging "this is a different/unseen recording" rather than "this is a
fault." If so, a held-out HEALTHY recording at an unseen (interpolated)
condition -- also a recording the model never saw -- would be flagged just as
hard as a fault. It must NOT be.

Null control (reuses exp29_features.npz, no recompute): for each held-out
condition g, fit the quotient on healthy windows from the other five conditions,
then score
    train-healthy           (reference negatives)
    held-out healthy at g   (a never-seen recording at an interpolated condition)
    fault at g              (the LOCO positives)
The NULL AUROC = (held-out healthy vs train healthy) measures how anomalous an
unseen HEALTHY recording looks. If the 1.000 fault result were recording-novelty
leakage, this null AUROC would also be ~1.0 and the held-out-healthy residual
would sit as high as the fault residual. The fault result is real only if
held-out healthy stays near train healthy while faults depart far above both.

PRE-REGISTERED PREDICTIONS (committed before the run):
  P29c-1 (not novelty): the fault residual is far above the held-out-healthy
         residual -- median fault score >= 3x median held-out-healthy score,
         pooled over folds and classes. Faults depart much more than an unseen
         healthy recording does.
  P29c-2 (held-out healthy stays bandable): the NULL AUROC (held-out healthy vs
         train healthy) is well below the fault AUROC -- mean NULL AUROC <= 0.90.
         An unseen healthy recording is NOT flagged like a fault.
  ABORT CLAUSE: if mean NULL AUROC >= 0.95 AND the fault/held-out-healthy median
         ratio < 1.5, the perfect detection is recording/condition novelty, not
         fault; the motor headline must be downgraded and this reported.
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


def quotient_scores(X, tr, cond):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return np.linalg.norm(q, axis=1)


def main():
    z = np.load(os.path.join(RESULTS, "exp29_features.npz"), allow_pickle=True)
    fault, cond = z["fault"], z["cond"]
    msv = z["ms_vib"]
    eligible = sorted(c for c in np.unique(fault) if c != "health")
    is_h = fault == "health"

    null_aurocs = []
    med_train, med_hold, med_fault = [], [], []
    per_fold = []
    for g in range(N_COND):
        tr = is_h & (cond != g)
        s = quotient_scores(msv, tr, cond)
        s_train = s[tr]
        s_hold = s[is_h & (cond == g)]
        s_fault = s[(~is_h) & (cond == g)]
        # null AUROC: can we separate held-out healthy from train healthy?
        y = np.r_[np.zeros(len(s_train)), np.ones(len(s_hold))]
        ss = np.r_[s_train, s_hold]
        na = roc_auc_score(y, ss)
        null_aurocs.append(na)
        med_train.append(float(np.median(s_train)))
        med_hold.append(float(np.median(s_hold)))
        med_fault.append(float(np.median(s_fault)))
        per_fold.append(dict(cond=g, null_auroc=float(na),
                             med_train=float(np.median(s_train)),
                             med_heldout_healthy=float(np.median(s_hold)),
                             med_fault=float(np.median(s_fault))))
        print(f"cond {g}: NULL AUROC(heldout-healthy vs train) = {na:.3f} | "
              f"median score  train {np.median(s_train):6.2f}  "
              f"heldout-healthy {np.median(s_hold):6.2f}  fault {np.median(s_fault):7.2f}")

    mean_null = float(np.mean(null_aurocs))
    mt, mh, mf = np.mean(med_train), np.mean(med_hold), np.mean(med_fault)
    ratio_fault_hold = float(mf / mh)
    ratio_hold_train = float(mh / mt)
    print("\n=== summary (pooled over 6 folds) ===")
    print(f"mean NULL AUROC (heldout-healthy vs train-healthy): {mean_null:.3f}")
    print(f"median residual  train {mt:.2f}  heldout-healthy {mh:.2f}  fault {mf:.2f}")
    print(f"fault / heldout-healthy ratio: {ratio_fault_hold:.2f}x")
    print(f"heldout-healthy / train ratio: {ratio_hold_train:.2f}x")

    p1 = ratio_fault_hold >= 3.0
    p2 = mean_null <= 0.90
    abort = (mean_null >= 0.95) and (ratio_fault_hold < 1.5)
    print("\n=== pre-registered checks ===")
    print(f"P29c-1 fault >= 3x held-out-healthy residual: {p1} ({ratio_fault_hold:.2f}x)")
    print(f"P29c-2 mean NULL AUROC <= 0.90: {p2} ({mean_null:.3f})")
    print(f"ABORT (novelty not fault): {abort}")

    json.dump(dict(mean_null_auroc=mean_null, per_fold=per_fold,
                   median_train=float(mt), median_heldout_healthy=float(mh),
                   median_fault=float(mf),
                   ratio_fault_over_heldout=ratio_fault_hold,
                   ratio_heldout_over_train=ratio_hold_train,
                   checks=dict(P29c_1=bool(p1), P29c_2=bool(p2), abort=bool(abort))),
              open(os.path.join(RESULTS, "exp29c_null_control.json"), "w"),
              indent=2, default=float)
    print("\nsaved -> exp29c_null_control.json")


if __name__ == "__main__":
    main()
