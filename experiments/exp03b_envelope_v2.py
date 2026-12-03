"""Exp03b: canonical (bandpassed) envelope charts - second attempt at Fix A.

exp03 v0 lesson: full-band envelope has no detection power (AUROC 0.41-0.60);
classical demodulation requires bandpassing around excited resonances first.

Pre-registered predictions (2026-06-10, before run):
  F1 env2_sig (canonical envelope-spectrum bands, the field-standard chart):
     detection AUROC recovers to >= ~0.8; if cross-unit OR/IR typing is
     feasible at all for real damage, sphere type NMI >= ~0.3 here.
  F2 env2_ar (envelope-AR model chart) within ~0.1 of env2_sig on type NMI -
     the model chart should match the canonical feature chart.
  F3 fused (carrier AR + env2_ar) >= each part alone on detection AUROC.
If F1 fails on type NMI while detection recovers: cross-unit typing of REAL
damage is the hard wall for every rhythm chart -> rescope the task around
detection + severity + M1-conditional matching rather than unsupervised typing.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "exp03", os.path.join(HERE, "exp03_envelope_unit.py"))
exp03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp03)

RESULTS = os.path.join(os.path.dirname(HERE), "results")
BAND = (2000.0, 12000.0)


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    Y, train, cond, unit = ds["Y"], ds["train"], ds["cond"], ds["bearing"]
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, band=BAND)
    env_ar = np.hstack([A_e, S_e])
    bases = {
        "env2_sig": models.envelope_spectrum_features(Y, band=BAND),
        "env2_ar": env_ar,
        "fused2": np.hstack([A_c, S_c, env_ar]),
    }
    print(f"features built ({time.time() - t0:.0f}s)")

    ev = ds["eval"]
    fault, condE, grp = ds["fault"][ev], cond[ev], unit[ev]
    cu = cond * 100 + unit
    rows = {}
    for name, X in bases.items():
        sc = geometry.Standardizer().fit(X[train])
        Xs = sc.transform(X)
        Wm = geometry.fit_whitener(Xs[train], cu[train])
        Xw = Xs @ Wm
        cents = geometry.healthy_centroids(Xw[train], cond[train])
        U = exp03.unit_subspace(Xw[train], cond[train], unit[train])
        nn = geometry.nearest_centroid_center(Xw, cents)
        rows[name + "/nn"] = exp03.evaluate_rep(nn[ev], fault, condE, grp)
        rows[name + "/nn+unit"] = exp03.evaluate_rep(
            geometry.project_out(nn, U)[ev], fault, condE, grp)

    hdr = f"{'rep':<18}{'AUROC':>7}{'sphNMI':>8}{'sphKNN':>8}{'cosOI':>7}" \
          f"{'f_nmi':>7}{'c_nmi':>7}"
    print("\n=== Paderborn real: canonical envelope (bandpass 2-12 kHz) ===")
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<18}{r['auroc']:>7.3f}{r['sphere_nmi']:>8.3f}"
              f"{r['sphere_knn']:>8.3f}{r['cos_or_ir']:>7.3f}"
              f"{r['f_nmi']:>7.3f}{r['c_nmi']:>7.3f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp03b_envelope_v2.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
