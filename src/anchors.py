"""Physics anchors for order-domain envelope spectra (6203 bearing).

BPFO ~ 3.052 orders (defect fixed in load zone -> no sidebands),
BPFI ~ 4.947 orders (defect rotates through load zone -> symmetric +-1-order
AM sidebands). Sideband pairs are scored as min(upper, lower): modulation
produces both, and min() ignores one-sided leakage such as a BPFI+1 window
picking up BPFO's second harmonic.
"""
import numpy as np

BPFO, BPFI = 3.052, 4.947


def peak_bg(og, S, o, tol_rel=0.03, tol_min=0.15):
    """Per-row (peak - local median background) around order o, clipped >= 0."""
    w = max(tol_min, tol_rel * o)
    m = (og >= o - w) & (og <= o + w)
    nb = (og >= o - 0.6 - w) & (og <= o + 0.6 + w) & ~m
    if not m.any() or not nb.any():
        return np.zeros(S.shape[0])
    return np.clip(S[:, m].max(1) - np.median(S[:, nb], axis=1), 0.0, None)


def anchor_energy(og, S, base, harmonics=3, pair_sidebands=False,
                  tol_rel=0.03, tol_min=0.15, sideband_offset=1.0):
    """Sideband offset in orders: 1.0 = shaft modulation (inner race),
    cage frequency FTF for rolling-element faults."""
    E = np.zeros(S.shape[0])
    for k in range(1, harmonics + 1):
        E += peak_bg(og, S, k * base, tol_rel, tol_min)
        if pair_sidebands:
            E += np.minimum(
                peak_bg(og, S, k * base + sideband_offset, tol_rel, tol_min),
                peak_bg(og, S, k * base - sideband_offset, tol_rel, tol_min))
    return E


def type_score(og, S, harmonics=3, tol_rel=0.03, tol_min=0.15):
    """Returns (E_O, E_I); decision: IR if E_I > E_O else OR."""
    eo = anchor_energy(og, S, BPFO, harmonics, False, tol_rel, tol_min)
    ei = anchor_energy(og, S, BPFI, harmonics, True, tol_rel, tol_min)
    return eo, ei
