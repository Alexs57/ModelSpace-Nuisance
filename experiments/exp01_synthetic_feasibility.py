"""Exp01: synthetic feasibility experiment (instrument validation + transversality test).

Pre-registered predictions v0 (2026-06-10, before first run):
  R1 (orthogonal) : raw model space contaminated by condition; quotient restores
                    fault clustering (f_nmi high, c_nmi low); inside_frac < 0.3.
  R2 (partial)    : quotient helps but less; pole coordinates beat raw AR coeffs;
                    inside_frac in 0.3..0.8.
  R3 (entangled)  : every unconditional representation fails (f_nmi < ~0.2),
                    inside_frac > 0.8, oracle LDA near chance; conditional
                    centering (M1, condition measured) rescues fault clustering.

v0 OUTCOME (results/exp01_synthetic.json): R1 ar_quot FAILED (f_nmi 0.01) while
sig_quot hit 0.91 and oracle LDA on ar was 0.997 -> fault info present but
drowned in fit-estimation noise (stability ar 0.39 vs sig 0.95); R2 quotient
HURT ar (0.86 -> 0.69) because fault displacement lies inside the GLOBAL linear
span of condition centroids (inside_frac 0.80) though directionally consistent
(0.98) -> transversality must be local-to-the-orbit, not global-span; R3 was NOT
dead (sig_quot 0.855) because the fault left the condition manifold (gain did
not follow the condition curve) -> range overlap is not the death condition;
ON-MANIFOLD displacement is.

Pre-registered predictions v1 (2026-06-10, before second run):
  whitening (_w, pooled within-condition healthy covariance) rescues the noisy
  model-space charts: R1 ar_quot_w f_nmi > 0.6 if noise was the blocker.
  nn_w (nearest-orbit-point residual, NO condition label) approximates cond_w
  wherever condition >> fault in raw geometry (R1, R2).
  R4 (ghost speed fault, ON the orbit manifold): raw/quot_w/nn_w all dead
  (f_nmi < ~0.15, oracle LDA weak) while cond_w (measured condition) survives
  -> 'what is measurable decides feasibility'.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry, metrics, models  # noqa: E402
from src.synth import build_dataset  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def selftest():
    # AR fit recovers known resonator poles (no measurement noise)
    rng = np.random.default_rng(0)
    from scipy.signal import lfilter
    r, w = 0.9, 0.25 * np.pi
    y = lfilter([1.0], [1.0, -2 * r * np.cos(w), r * r],
                rng.standard_normal(20000))
    a, _, _ = models.fit_ar_window(y, p=2, lam=1e-8)
    roots = np.roots(np.r_[1.0, -a])
    z = roots[np.argmax(roots.imag)]
    assert abs(abs(z) - r) < 0.01, f"pole radius {abs(z)} != {r}"
    assert abs(np.angle(z) - w) < 0.01, f"pole angle {np.angle(z)} != {w}"
    # subspace math
    V = np.zeros((5, 1)); V[0, 0] = 1.0
    d = np.array([1.0, 1.0, 0, 0, 0])
    f = geometry.inside_fraction(d, V)
    assert abs(f - 1 / np.sqrt(2)) < 1e-9
    # whitener turns the fitted covariance into identity-ish
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((400, 6)) @ np.diag([3, 1, 1, 1, 1, 0.3])
    cond = np.repeat([0, 1], 200)
    W = geometry.fit_whitener(Z, cond)
    cw = np.cov((Z - Z.mean(0)) @ W, rowvar=False)
    assert abs(np.trace(cw) / 6 - 1.0) < 0.25
    print("selftest OK: AR pole recovery + subspace + whitener")


def build_representations(ds):
    Y, train, cond = ds["Y"], ds["train"], ds["cond"]
    A, scales = models.ar_features(Y)
    bases = {
        "sig": models.signal_features(Y),
        "ar": np.hstack([A, scales]),
        "pole": np.hstack([models.pole_features(A), scales]),
    }
    esn = models.ESN(seed=0)
    norm_const = float(Y[train].std())
    bases["esn"] = esn.readout_features(Y, norm_const)

    reps, diags, stab = {}, {}, {}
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
            Xw[ds["eval"]], ds["fault"][ds["eval"]], cond[ds["eval"]], V, cents)
        stab[name] = metrics.stability_within_cell(
            Xw[ds["eval"]], ds["fault"][ds["eval"]], cond[ds["eval"]])
    return reps, diags, stab


def run_regime(regime):
    t0 = time.time()
    ds = build_dataset(regime)
    reps, diags, stab = build_representations(ds)
    ev = ds["eval"]
    fault, cond = ds["fault"][ev], ds["cond"][ev]
    rows = {name: metrics.evaluate(X[ev], fault, cond) for name, X in reps.items()}

    print(f"\n=== {regime} ===  ({time.time() - t0:.1f}s)")
    hdr = f"{'representation':<14}{'f_nmi':>7}{'f_ari':>7}{'c_nmi':>7}" \
          f"{'f_knn':>7}{'c_probe':>9}{'f_lda':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:<14}{r['f_nmi']:>7.3f}{r['f_ari']:>7.3f}{r['c_nmi']:>7.3f}"
              f"{r['f_knn']:>7.3f}{r['c_probe']:>9.3f}{r['f_lda']:>7.3f}")
    print("\ntransversality diagnostics (whitened spaces):")
    for base, d in diags.items():
        for f, dd in d.items():
            print(f"  {base:<5} fault{f}: inside_frac={dd['inside_frac']:.3f} "
                  f"angle={dd['angle_deg']:.1f}deg "
                  f"dir_cons={dd['dir_consistency']:.3f} norm={dd['norm']:.2f}")
    print("stability (within-cell cosine, whitened): "
          + ", ".join(f"{k}={v:.3f}" for k, v in stab.items()))
    return dict(regime=regime, metrics=rows, transversality=diags, stability=stab)


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    selftest()
    os.makedirs(RESULTS, exist_ok=True)
    out = [run_regime(r) for r in ("R1", "R2", "R3", "R4")]
    path = os.path.join(RESULTS, "exp01_synthetic_v1.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
