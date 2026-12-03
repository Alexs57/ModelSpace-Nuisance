"""Exp04: physics-anchored zero-label typing + healthy-unit sensitivity.

Mechanism: measured speed (an M1 channel) -> order-domain envelope spectrum
(characteristic lines become speed-invariant constants) -> score energy at
physics-predicted anchors. 6203 bearing (8 balls, d/D ~ 0.237, contact ~0):
BPFO ~ 3.052 orders (no sidebands, defect fixed in load zone),
BPFI ~ 4.947 orders (+-1-order sidebands: defect rotates through load zone).
No fault labels anywhere; the only injected knowledge is bearing geometry +
measured rpm. This is the 'structure + measurable decides feasibility' claim.

Pre-registered predictions (2026-06-10, before run):
  G1 per-bearing typing >= 8/11 correct = GO for the physics-anchored line;
     per-window >= ~0.70 among fatigue-pitting units.
  G2 the failures, if any, are the plastic-deformation units KA15, KA30
     (indentations, weakly impulsive -> weak characteristic lines).
  G3 anchor-energy alone detects damage: AUROC >= ~0.85 on held-out units.
  G4 detection AUROC (fused chart, exp03b pipeline) with 5 healthy train
     units >= ~0.93 (vs 0.899 with 3); leave-one-healthy-out rotation
     reported as mean +- sd.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BPFO, BPFI = 3.052, 4.947
BAND = (2000.0, 12000.0)
O_MAX, DO = 12.0, 0.02


def order_spectrum(Y, rpm, band=BAND, fs=64000, stages=(8, 4)):
    env = models._envelope(Y, band, fs, stages)
    env = env - env.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(env, axis=-1)) ** 2
    fs_env = fs / np.prod(stages)
    freqs = np.fft.rfftfreq(env.shape[-1], 1.0 / fs_env)
    og = np.arange(DO, O_MAX, DO)
    out = np.empty((Y.shape[0], og.size))
    fr = np.asarray(rpm, float) / 60.0
    for i in range(Y.shape[0]):
        out[i] = np.interp(og * fr[i], freqs, spec[i])
    return og, out


def anchor_energy(og, S, base, harmonics=3, sidebands=False,
                  tol_rel=0.03, tol_min=0.15):
    """Sum over harmonics of (peak - local background) at predicted orders."""
    E = np.zeros(S.shape[0])
    anchors = [(k * base, 1.0) for k in range(1, harmonics + 1)]
    if sidebands:
        anchors += [(k * base + 1.0, 0.5) for k in range(1, harmonics + 1)]
        anchors += [(k * base - 1.0, 0.5) for k in range(1, harmonics + 1)]
    for o, wgt in anchors:
        w = max(tol_min, tol_rel * o)
        m = (og >= o - w) & (og <= o + w)
        nb = (og >= o - 0.6 - w) & (og <= o + 0.6 + w) & ~m
        if not m.any() or not nb.any():
            continue
        peak = S[:, m].max(1)
        bg = np.median(S[:, nb], axis=1)
        E += wgt * np.clip(peak - bg, 0.0, None)
    return E


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    Y, cond, unit, fault = ds["Y"], ds["cond"], ds["bearing"], ds["fault"]
    codes = [str(c) for c in ds["codes"]]
    og, S = order_spectrum(Y, ds["speed"])
    E_O = anchor_energy(og, S, BPFO, sidebands=False)
    E_I = anchor_energy(og, S, BPFI, sidebands=True)
    print(f"order spectra built ({time.time() - t0:.0f}s)")

    ev = ds["eval"]
    dmg = ev & (fault != 0)
    pred = np.where(E_I > E_O, 2, 1)

    print("\n=== physics-anchored typing (zero labels) ===")
    acc_w = float((pred[dmg] == fault[dmg]).mean())
    print(f"window-level accuracy (damaged, n={int(dmg.sum())}): {acc_w:.3f}")
    for c in range(4):
        m = dmg & (cond == c)
        print(f"  cond {c} ({data_paderborn.CONDS[c]}): "
              f"{float((pred[m] == fault[m]).mean()):.3f}")

    print("per-bearing decisions (averaged order spectrum):")
    correct = 0
    bearing_rows = {}
    for b in sorted(set(unit[dmg])):
        m = dmg & (unit == b)
        Sb = S[m].mean(0, keepdims=True)
        eo = float(anchor_energy(og, Sb, BPFO, sidebands=False)[0])
        ei = float(anchor_energy(og, Sb, BPFI, sidebands=True)[0])
        p = 2 if ei > eo else 1
        t = int(fault[m][0])
        ok = p == t
        correct += ok
        lr = np.log10((ei + 1e-12) / (eo + 1e-12))
        bearing_rows[codes[b]] = dict(E_O=eo, E_I=ei, pred=p, truth=t, ok=bool(ok))
        print(f"  {codes[b]}: truth={'OR' if t == 1 else 'IR'} "
              f"pred={'OR' if p == 1 else 'IR'} log10(EI/EO)={lr:+.2f} "
              f"{'OK' if ok else 'X'}")
    n_dmg_bearings = len(bearing_rows)
    print(f"per-bearing accuracy: {correct}/{n_dmg_bearings}")

    h_ev = ev & (fault == 0)
    det_anchor = roc_auc_score(
        (fault[ev] != 0).astype(int), (E_O + E_I)[ev])
    print(f"anchor-energy detection AUROC (held-out units): {det_anchor:.3f}")

    # --- healthy-unit sensitivity for fused model-space detection ---
    print("\n=== detection vs number of healthy training units ===")
    t0 = time.time()
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, band=BAND)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    print(f"fused features built ({time.time() - t0:.0f}s)")
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    cu = cond * 100 + unit
    rotations = {}
    for h in healthy_ids:
        train = (fault == 0) & (unit != h)
        evalm = (unit == h) | (fault != 0)
        sc = geometry.Standardizer().fit(fused[train])
        Xs = sc.transform(fused)
        Wm = geometry.fit_whitener(Xs[train], cu[train])
        Xw = Xs @ Wm
        cents = geometry.healthy_centroids(Xw[train], cond[train])
        nn = geometry.nearest_centroid_center(Xw, cents)
        r = np.linalg.norm(nn[evalm], axis=1)
        auroc = roc_auc_score((fault[evalm] != 0).astype(int), r)
        rotations[codes[h]] = float(auroc)
        print(f"  train on 5 healthy units, held-out {codes[h]}: AUROC={auroc:.3f}")
    vals = np.array(list(rotations.values()))
    print(f"leave-one-healthy-out: mean={vals.mean():.3f} sd={vals.std():.3f} "
          f"(3-unit baseline from exp03b: 0.899)")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp04_physics_anchor.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(window_acc=acc_w, bearing=bearing_rows,
                       bearing_acc=f"{correct}/{n_dmg_bearings}",
                       anchor_detection_auroc=float(det_anchor),
                       loo_rotations=rotations,
                       loo_mean=float(vals.mean())), fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
