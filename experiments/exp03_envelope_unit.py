"""Exp03: two fixes for the two obstacles exp02b localized.

Fix A (type-blindness): envelope-AR chart - model the impact rhythm, where
OR/IR information lives (BPFO/BPFI and load-zone modulation), not just which
resonances ring. Two-timescale model space: carrier AR (64 kHz) + envelope AR
(2 kHz after decimation).
Fix B (unit variation): extend the nuisance orbit with the span of healthy
UNIT centroids (train units, condition-centered) and project it out too;
whitener estimated within (condition x unit) cells.

Pre-registered predictions (2026-06-10, before run):
  E1 envelope charts break the direction degeneracy: cos(OR,IR) < ~0.85 and
     sphere type NMI >= ~0.3 (exp02 baseline: cos ~0.97, NMI ~0.00).
  E2 unit-orbit projection raises detection AUROC (exp02: 0.79-0.86); honest
     risk: only 3 train units -> 2-dim unit subspace may be too crude to help.
  E3 fused (carrier+envelope) >= best single chart on type NMI.
Readout: detection AUROC (residual norm, healthy-eval vs damaged) and
type sphere-NMI among damaged windows. GO-zone for the mechanism after fixes:
AUROC >= ~0.9 AND sphere type NMI >= ~0.4.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, metrics, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def cosv(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def unit_subspace(Xw, cond, unit):
    """Span of healthy unit centroids after removing condition means."""
    Xc = Xw.copy()
    for c in np.unique(cond):
        Xc[cond == c] -= Xw[cond == c].mean(0)
    cents = np.stack([Xc[unit == u].mean(0) for u in np.unique(unit)])
    M = cents - cents.mean(0)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[: len(cents) - 1].T


def evaluate_rep(X, fault, cond, grp):
    r = np.linalg.norm(X, axis=1)
    auroc = roc_auc_score((fault != 0).astype(int), r)
    dmg = fault != 0
    Xd = X[dmg] / (r[dmg, None] + 1e-12)
    km = KMeans(2, n_init=10, random_state=0).fit_predict(Xd)
    s_nmi = normalized_mutual_info_score(fault[dmg], km)
    s_knn = metrics._cv(KNeighborsClassifier(5), Xd, fault[dmg], groups=grp[dmg])
    d_or, d_ir = X[fault == 1].mean(0), X[fault == 2].mean(0)
    km3 = KMeans(3, n_init=10, random_state=0).fit_predict(X)
    km4 = KMeans(4, n_init=10, random_state=0).fit_predict(X)
    return dict(auroc=float(auroc), sphere_nmi=float(s_nmi), sphere_knn=float(s_knn),
                cos_or_ir=cosv(d_or, d_ir),
                f_nmi=float(normalized_mutual_info_score(fault, km3)),
                c_nmi=float(normalized_mutual_info_score(cond, km4)))


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    Y, train, cond, unit = ds["Y"], ds["train"], ds["cond"], ds["bearing"]
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y)
    env_ar = np.hstack([A_e, S_e])
    bases = {
        "car_ar": np.hstack([A_c, S_c]),
        "env_ar": env_ar,
        "env_pole": np.hstack([models.pole_features(A_e, n_pairs=4), S_e]),
        "fused": np.hstack([A_c, S_c, env_ar]),
    }
    print(f"features built ({time.time() - t0:.0f}s)")

    ev = ds["eval"]
    fault, condE, grp = ds["fault"][ev], cond[ev], unit[ev]
    cu = cond * 100 + unit  # (condition x unit) cells for the whitener
    rows = {}
    for name, X in bases.items():
        sc = geometry.Standardizer().fit(X[train])
        Xs = sc.transform(X)
        Wm = geometry.fit_whitener(Xs[train], cu[train])
        Xw = Xs @ Wm
        cents = geometry.healthy_centroids(Xw[train], cond[train])
        U = unit_subspace(Xw[train], cond[train], unit[train])
        nn = geometry.nearest_centroid_center(Xw, cents)
        rows[name + "/nn"] = evaluate_rep(nn[ev], fault, condE, grp)
        rows[name + "/nn+unit"] = evaluate_rep(
            geometry.project_out(nn, U)[ev], fault, condE, grp)

    hdr = f"{'rep':<16}{'AUROC':>7}{'sphNMI':>8}{'sphKNN':>8}{'cosOI':>7}" \
          f"{'f_nmi':>7}{'c_nmi':>7}"
    print("\n=== Paderborn real: envelope + unit-orbit ===")
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<16}{r['auroc']:>7.3f}{r['sphere_nmi']:>8.3f}"
              f"{r['sphere_knn']:>8.3f}{r['cos_or_ir']:>7.3f}"
              f"{r['f_nmi']:>7.3f}{r['c_nmi']:>7.3f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp03_envelope_unit.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
