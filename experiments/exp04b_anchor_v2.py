"""Exp04b: paired-sideband fix for the physics anchor.

exp04 v1 bug found by inspection: the BPFI k+1 sideband window
(5.95 +- 0.18 = [5.77, 6.13]) swallows the BPFO 2nd harmonic (6.10), so a
STRONG outer-race line leaks into the inner-race score (KA22: log-ratio +0.98
toward IR). Physics: load-zone amplitude modulation produces SYMMETRIC
sidebands -> score a sideband pair as min(upper, lower), immune to one-sided
leakage.

Pre-registered predictions (2026-06-10, before run):
  H1 KA22 flips back to OR (its +0.98 was one-sided leakage).
  H2 per-bearing typing >= 8/11.
  H3 coin-flip units (KI17, margin ~0.00) may stay wrong - weak lines are a
     data limit, not a scoring bug; report margins.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import data_paderborn  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "exp04", os.path.join(HERE, "exp04_physics_anchor.py"))
exp04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp04)

RESULTS = os.path.join(os.path.dirname(HERE), "results")


def peak_bg(og, S, o, tol_rel=0.03, tol_min=0.15):
    w = max(tol_min, tol_rel * o)
    m = (og >= o - w) & (og <= o + w)
    nb = (og >= o - 0.6 - w) & (og <= o + 0.6 + w) & ~m
    if not m.any() or not nb.any():
        return np.zeros(S.shape[0])
    return np.clip(S[:, m].max(1) - np.median(S[:, nb], axis=1), 0.0, None)


def anchor_energy_v2(og, S, base, harmonics=3, pair_sidebands=False):
    E = np.zeros(S.shape[0])
    for k in range(1, harmonics + 1):
        E += peak_bg(og, S, k * base)
        if pair_sidebands:
            E += np.minimum(peak_bg(og, S, k * base + 1.0),
                            peak_bg(og, S, k * base - 1.0))
    return E


def main():
    t0 = time.time()
    ds = data_paderborn.load(subset="real")
    fault, cond, unit = ds["fault"], ds["cond"], ds["bearing"]
    codes = [str(c) for c in ds["codes"]]
    og, S = exp04.order_spectrum(ds["Y"], ds["speed"])
    E_O = anchor_energy_v2(og, S, exp04.BPFO, pair_sidebands=False)
    E_I = anchor_energy_v2(og, S, exp04.BPFI, pair_sidebands=True)
    print(f"order spectra built ({time.time() - t0:.0f}s)")

    ev = ds["eval"]
    dmg = ev & (fault != 0)
    pred = np.where(E_I > E_O, 2, 1)
    acc_w = float((pred[dmg] == fault[dmg]).mean())
    print(f"\nwindow-level accuracy (damaged): {acc_w:.3f}  (v1: 0.668)")

    print("per-bearing decisions (averaged order spectrum):")
    correct, rows = 0, {}
    for b in sorted(set(unit[dmg])):
        m = dmg & (unit == b)
        Sb = S[m].mean(0, keepdims=True)
        eo = float(anchor_energy_v2(og, Sb, exp04.BPFO)[0])
        ei = float(anchor_energy_v2(og, Sb, exp04.BPFI, pair_sidebands=True)[0])
        p, t = (2 if ei > eo else 1), int(fault[m][0])
        ok = p == t
        correct += ok
        rows[codes[b]] = dict(E_O=eo, E_I=ei, pred=p, truth=t, ok=bool(ok))
        print(f"  {codes[b]}: truth={'OR' if t == 1 else 'IR'} "
              f"pred={'OR' if p == 1 else 'IR'} "
              f"log10(EI/EO)={np.log10((ei + 1e-12) / (eo + 1e-12)):+.2f} "
              f"{'OK' if ok else 'X'}")
    print(f"per-bearing accuracy: {correct}/{len(rows)}  (v1: 7/11)")

    det = roc_auc_score((fault[ev] != 0).astype(int), (E_O + E_I)[ev])
    print(f"anchor-energy detection AUROC: {det:.3f}  (v1: 0.722)")

    path = os.path.join(RESULTS, "exp04b_anchor_v2.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(window_acc=acc_w, bearing=rows,
                       bearing_acc=f"{correct}/{len(rows)}",
                       anchor_detection_auroc=float(det)), fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
