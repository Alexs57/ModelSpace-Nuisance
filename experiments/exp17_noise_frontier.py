"""Exp17: the WEAK-FAULT frontier. Why did a quantile detector tie the
geometry at gamma=0? Hypothesis: Paderborn real damage is loud (10-66
sigma transverse), and at that SNR anything reasonable works; the regime
where the metric geometry should matter is LOW lambda_perp. Stress it:
add white sensor noise at gamma x (per-condition healthy median RMS) to
ALL windows (train and eval), re-run the full pipeline per level, and
watch (a) who degrades slower, (b) whether the h_d(lambda_perp) law
predicts our own degradation - the theory acting as a quantitative
instrument, which no baseline possesses.

Arms (identical LOO protocol per noise level):
  chart45  : fused AR chart + LW + orbit (legacy method)
  q64geo   : 64 quantiles (16 kHz) through the same geometry
  fused109 : chart45 + q64 (new headline from exp15)
  w1amp16k : rival baseline (L1 quantile distance, per-cond)
gamma in {0, 0.5, 1, 2, 4}; noise std = gamma * median healthy RMS of the
window's condition (computed over all healthy units once - enters only
the stress DEFINITION, not any detector). Seed 2026.

PRE-REGISTERED PREDICTIONS (before run):
  K17-1: every method degrades monotonically in gamma (jitter < 0.005
         tolerated).
  K17-2: let gamma* be the largest gamma where fused109 or w1amp16k has
         AUROC in (0.60, 0.95) (non-saturated, non-dead). At gamma*,
         fused109 beats w1amp16k in >= 5/6 paired rotations; chart45
         beats w1amp16k in >= 4/6 (directional bet: dynamics retain
         signal under amplitude noise better than amplitude statics).
  K17-3: the h_d law (AUROC_pred = mean over fault units of
         Phi(lam/(2*sqrt(d+lam))), lam = mean(s^2)-d) rank-orders the
         gamma levels perfectly for chart45 (Spearman 1.0) and is
         optimistic by at most +0.06 at every level.
  K17-4: |pred - obs| SHRINKS as gamma grows (added white noise
         Gaussianizes the null, so the chi-square idealization fits
         better at high gamma).
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)
GAMMAS = [0.0, 0.5, 1.0, 2.0, 4.0]


def geo_scores(X, tr, cond):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
    return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents), axis=1)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    Y = ds["Y"].astype(np.float32)

    rms = np.sqrt((Y[fault == 0].astype(np.float64)**2).mean(1))
    rms_med = np.array([np.median(rms[cond[fault == 0] == g])
                        for g in range(4)])
    print("healthy median RMS per condition:",
          " ".join(f"{x:.4f}" for x in rms_med))

    rng = np.random.default_rng(2026)
    out = {"gammas": GAMMAS, "held_out_order": [codes[i] for i in healthy_ids]}

    for gam in GAMMAS:
        if gam == 0.0:
            Yn = Y
        else:
            Yn = Y + (rng.standard_normal(Y.shape).astype(np.float32)
                      * (gam * rms_med[cond])[:, None].astype(np.float32))
        A_c, S_c = models.ar_features(Yn, p=24)
        A_e, S_e = models.envelope_features(Yn, band=BAND)
        chart45 = np.hstack([A_c, S_c, A_e, S_e])
        Y16 = decimate(Yn.astype(np.float64), 4, ftype="fir", axis=1)
        q64 = np.quantile(Y16, QS, axis=1).T
        fused109 = np.hstack([chart45, q64])
        arms = {"chart45": chart45, "q64geo": q64, "fused109": fused109}

        res = {k: [] for k in list(arms) + ["w1amp16k"]}
        pred = {k: [] for k in ["chart45", "fused109"]}
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            y = (fault[evm] != 0).astype(int)
            for k, X in arms.items():
                s = geo_scores(X, tr, cond)
                res[k].append(roc_auc_score(y, s[evm]))
                if k in pred:
                    d = X.shape[1]
                    ps = []
                    for fu in set(unit[fault != 0]):
                        lam = max(float((s[unit == fu]**2).mean()) - d, 0.0)
                        ps.append(norm.cdf(lam / (2 * np.sqrt(d + lam))))
                    pred[k].append(float(np.mean(ps)))
            sw = np.empty(int(evm.sum()))
            ce = cond[evm]
            for g in range(4):
                m = ce == g
                sw[m] = np.abs(q64[evm][m]
                               - q64[tr & (cond == g)].mean(0)).mean(1)
            res["w1amp16k"].append(roc_auc_score(y, sw))

        out[f"g{gam}"] = {k: [float(x) for x in v] for k, v in res.items()}
        out[f"g{gam}_pred"] = {k: [float(x) for x in v]
                               for k, v in pred.items()}
        line = f"gamma={gam:<4}"
        for k in ["chart45", "q64geo", "fused109", "w1amp16k"]:
            a = np.array(res[k])
            line += f"  {k} {a.mean():.3f}"
        line += (f"  | pred(chart45) {np.mean(pred['chart45']):.3f}"
                 f"  pred(fused109) {np.mean(pred['fused109']):.3f}")
        print(line)

    with open(os.path.join(RESULTS, "exp17_noise_frontier.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp17_noise_frontier.json")


if __name__ == "__main__":
    main()
