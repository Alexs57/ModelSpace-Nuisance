"""Exp02b: post-hoc diagnosis of the exp02 real-data result.

Hypothesis to test (stated before running, 2026-06-10):
  The low 3-class f_nmi is NOT condition contamination (transversality was
  fine: inside_frac ~0.4-0.6, transverse 10-66 sigma). The blocker is
  (H-a) damage severity heterogeneity across units: same direction, wildly
        different norms -> Euclidean clustering splits by magnitude; and/or
  (H-b) OR and IR displacement directions are too similar.
Readouts:
  1. Two-stage open-world: detection AUROC (residual norm, healthy vs damaged)
     then TYPE clustering among damaged windows only, direction-normalized
     (unit sphere). If H-a holds: AUROC high AND sphere-NMI >> flat f_nmi.
     If H-b holds: sphere-NMI stays low and cos(OR_dir, IR_dir) ~ 1.
  2. Between-class direction cosine; per-bearing norms and direction bundles.
"""
import importlib.util
import os
import sys

import numpy as np
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import data_paderborn, metrics  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "exp02", os.path.join(HERE, "exp02_paderborn_feasibility.py"))
exp02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp02)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ds = data_paderborn.load(subset="real")
    reps, _, _, _ = exp02.build_representations(ds)
    ev = ds["eval"]
    fault, cond, grp = ds["fault"][ev], ds["cond"][ev], ds["bearing"][ev]
    codes = [str(c) for c in ds["codes"]]

    for base in ("sig", "ar", "pole"):
        for variant in ("nn_w", "cond_w"):
            X = reps[f"{base}_{variant}"][ev]
            r = np.linalg.norm(X, axis=1)
            auroc = roc_auc_score((fault != 0).astype(int), r)

            dmg = fault != 0
            Xd = X[dmg] / (r[dmg, None] + 1e-12)
            km = KMeans(2, n_init=10, random_state=0).fit_predict(Xd)
            sphere_nmi = normalized_mutual_info_score(fault[dmg], km)
            sphere_knn = metrics._cv(
                __import__("sklearn.neighbors", fromlist=["KNeighborsClassifier"]
                           ).KNeighborsClassifier(5),
                Xd, fault[dmg], groups=grp[dmg])
            d_or = X[fault == 1].mean(0)
            d_ir = X[fault == 2].mean(0)
            print(f"{base}_{variant:<7} detectAUROC={auroc:.3f} "
                  f"sphereNMI(OR/IR)={sphere_nmi:.3f} sphereKNN={sphere_knn:.3f} "
                  f"cos(OR,IR)={cos(d_or, d_ir):.3f}")
        # per-bearing norms + directions (nn_w)
        X = reps[f"{base}_nn_w"][ev]
        print(f"  per-bearing median residual norm ({base}_nn_w):")
        line = []
        bdirs, blab = [], []
        for b in sorted(set(grp)):
            m = grp == b
            f = int(fault[m][0])
            line.append(f"{codes[b]}[{'H12'[f]}]={np.median(np.linalg.norm(X[m], axis=1)):.0f}")
            bdirs.append(X[m].mean(0))
            blab.append(f)
        print("   " + "  ".join(line))
        bdirs = np.stack(bdirs)
        bdirs = bdirs / (np.linalg.norm(bdirs, axis=1, keepdims=True) + 1e-12)
        blab = np.asarray(blab)
        within_or = [cos(bdirs[i], bdirs[j]) for i in range(len(blab))
                     for j in range(i + 1, len(blab)) if blab[i] == 1 and blab[j] == 1]
        within_ir = [cos(bdirs[i], bdirs[j]) for i in range(len(blab))
                     for j in range(i + 1, len(blab)) if blab[i] == 2 and blab[j] == 2]
        across = [cos(bdirs[i], bdirs[j]) for i in range(len(blab))
                  for j in range(i + 1, len(blab))
                  if blab[i] != blab[j] and blab[i] > 0 and blab[j] > 0]
        print(f"  unit-direction cosines: within-OR={np.mean(within_or):.3f} "
              f"within-IR={np.mean(within_ir):.3f} across-OR/IR={np.mean(across):.3f}")


if __name__ == "__main__":
    main()
