"""Exp02: REAL-data feasibility experiment on Paderborn (variable speed/load/force).

Setting: 3 classes (healthy / outer ring / inner ring), REAL accelerated-
lifetime damage (primary; --artificial for the easier subset). Nuisance = 4
operating conditions incl. a 1500->900 rpm speed change. Geometry fit on
healthy bearings K001-K003 only; eval on held-out healthy K004-K006 + all
damaged units. Supervised scores use bearing-grouped CV (no unit leakage).

Pre-registered predictions (2026-06-10, before first real-data run):
  P1 raw spaces cluster by condition, not fault (c_nmi > f_nmi); the 900 rpm
     condition is the dominant direction.
  P2 whitened orbit-local variants (nn_w / cond_w) flip it: f_nmi >= ~0.4 with
     c_nmi <= ~0.2 is the GO zone. Honest uncertainty: real damage direction
     may vary per physical unit (bearing_dir_cons is the new unknown that
     synthetic could not test).
  P3 inside_frac < 0.9 for real damage (impacts excite resonances off the
     healthy orbit). inside_frac >= ~0.95 AND transverse norm < ~2 whitened
     units would be the R4-style death signature -> fall back to M1.
  P4 whitened stability >= ~0.5 wherever clustering works (synthetic lesson).
GO/NO-GO readout (stated before running): GO if P2 holds for any model-space
chart (ar/pole); conditional-GO if only cond_w (measured condition) works;
NO-GO (pivot or kill) if even cond_w fails on real damage.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, metrics, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def bearing_dir_consistency(Xw, fault, cond, bearing, healthy_cents):
    """Real-data analogue of dir_cons: do different physical units of the same
    fault class displace in a SHARED direction? Per bearing: displacement vs
    same-condition healthy centroid, averaged over conditions; then mean
    pairwise cosine across bearings within a fault class."""
    out = {}
    for f in sorted(set(fault[fault != 0])):
        vecs = []
        for b in sorted(set(bearing[fault == f])):
            ds = []
            for c in sorted(set(cond)):
                m = (bearing == b) & (cond == c)
                if m.sum():
                    ds.append(Xw[m].mean(0) - healthy_cents[int(c)])
            vecs.append(np.mean(ds, axis=0))
        V = np.stack(vecs)
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
        C = V @ V.T
        n = C.shape[0]
        out[int(f)] = float((C.sum() - n) / (n * (n - 1))) if n > 1 else 1.0
    return out


def build_representations(ds):
    Y, train, cond = ds["Y"], ds["train"], ds["cond"]
    A, scales = models.ar_features(Y, p=24)
    bases = {
        "sig": models.signal_features(Y, n_bands=16),
        "ar": np.hstack([A, scales]),
        "pole": np.hstack([models.pole_features(A, n_pairs=6), scales]),
    }
    reps, diags, stab, bdir = {}, {}, {}, {}
    ev = ds["eval"]
    for name, X in bases.items():
        sc = geometry.Standardizer().fit(X[train])
        Xs = sc.transform(X)
        Wm = geometry.fit_whitener(Xs[train], cond[train])
        Xw = Xs @ Wm
        V = geometry.condition_subspace(Xw[train], cond[train])
        cents = geometry.healthy_centroids(Xw[train], cond[train])
        reps[name + "_raw"] = Xs
        reps[name + "_raw_w"] = Xw
        reps[name + "_quot_w"] = geometry.project_out(Xw, V)
        reps[name + "_cond_w"] = geometry.conditional_center(Xw, cond, cents)
        reps[name + "_nn_w"] = geometry.nearest_centroid_center(Xw, cents)
        diags[name] = geometry.displacement_diagnostics(
            Xw[ev], ds["fault"][ev], cond[ev], V, cents)
        stab[name] = metrics.stability_within_cell(
            Xw[ev], ds["bearing"][ev], cond[ev])
        bdir[name] = bearing_dir_consistency(
            Xw[ev], ds["fault"][ev], cond[ev], ds["bearing"][ev], cents)
    return reps, diags, stab, bdir


def main():
    subset = "artificial" if "--artificial" in sys.argv else "real"
    t0 = time.time()
    ds = data_paderborn.load(subset=subset)
    n_tr, n_ev = int(ds["train"].sum()), int(ds["eval"].sum())
    print(f"loaded {subset}: {ds['Y'].shape[0]} windows "
          f"(train {n_tr} / eval {n_ev}), {time.time() - t0:.0f}s")

    t0 = time.time()
    reps, diags, stab, bdir = build_representations(ds)
    ev = ds["eval"]
    fault, cond, grp = ds["fault"][ev], ds["cond"][ev], ds["bearing"][ev]
    rows = {name: metrics.evaluate(X[ev], fault, cond, groups=grp)
            for name, X in reps.items()}

    print(f"\n=== Paderborn {subset} ===  (fit+eval {time.time() - t0:.0f}s)")
    hdr = f"{'representation':<14}{'f_nmi':>7}{'f_ari':>7}{'c_nmi':>7}" \
          f"{'f_knn':>7}{'c_probe':>9}{'f_lda':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<14}{r['f_nmi']:>7.3f}{r['f_ari']:>7.3f}{r['c_nmi']:>7.3f}"
              f"{r['f_knn']:>7.3f}{r['c_probe']:>9.3f}{r['f_lda']:>7.3f}")
    print("\ntransversality (whitened): fault1=OR fault2=IR")
    for base, d in diags.items():
        for f, dd in d.items():
            trans = dd["norm"] * np.sqrt(max(0.0, 1 - dd["inside_frac"] ** 2))
            print(f"  {base:<5} fault{f}: inside_frac={dd['inside_frac']:.3f} "
                  f"angle={dd['angle_deg']:.1f}deg dir_cons={dd['dir_consistency']:.3f} "
                  f"norm={dd['norm']:.2f} transverse={trans:.2f}")
    print("bearing-level direction consistency (across units, whitened):")
    for base, d in bdir.items():
        print(f"  {base:<5} " + ", ".join(f"fault{f}={v:.3f}" for f, v in d.items()))
    print("stability (within bearing x condition cell, whitened): "
          + ", ".join(f"{k}={v:.3f}" for k, v in stab.items()))

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"exp02_paderborn_{subset}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(subset=subset, metrics=rows, transversality=diags,
                       bearing_dir_consistency=bdir, stability=stab),
                  fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
