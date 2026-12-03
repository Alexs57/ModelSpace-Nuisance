"""Exp35: detection sensitivity to window length (added during review).

The 0.256 s window (16384 samples at 64 kHz, ~6.4 shaft revolutions at
1500 rpm) was never tuned. This sweeps it under the identical Paderborn
protocol: real-damage subset, 8 windows per record (start positions spread
evenly over the record, as the loader does), 10 records per (unit,
condition) cell, leave-one-healthy-unit-out over 6 rotations, geometry fit on
healthy units only (standardize -> whiten(cond) -> min distance to the
condition centroids). Windows: 0.064, 0.128, 0.256, 0.512, 1.024 s. At
1.024 s the 8 windows of a ~4 s record overlap; the window COUNT is held
fixed so only the length changes.

Theory (Remark/Prop A.1, A.8): window length changes the estimation noise
Sigma_n of each fitted chart, not the unit offset Sigma_U. Whitening uses
Sigma_tot = Sigma_U + Sigma_n, so longer windows help only until the unit
scatter dominates; after that detection saturates.

PRE-REGISTERED PREDICTIONS (written before the run):
  W35-0 (sanity): the 0.256 s arm reproduces exp15 (chart45 0.969, fused109
         0.992) to 3 decimals -- identical windows.
  W35-1: chart45 at 0.128 s >= 0.93 (graceful, not fragile).
  W35-2: chart45 at 0.512 s and at 1.024 s within 0.02 of the 0.256 s value
         (saturation: unit scatter dominates).
  W35-3 (mechanism): the noise share tr(S_cell)/tr(S_cond) of healthy data --
         within-(unit,condition) covariance over within-condition across-unit
         covariance, standardized coordinates -- decreases monotonically with
         window length, and share(1.024 s) <= 0.5 * share(0.064 s).
  W35-4: fused109 >= 0.98 at every length >= 0.128 s.
  W35-5: chart45 at 0.064 s < chart45 at 0.256 s (shortest window is
         noise-limited).
"""
import json
import os
import sys
import time

import numpy as np
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)
WINS = [4096, 8192, 16384, 32768, 65536]
WPF, FPC = 8, 10


def _feat(W):
    A_c, S_c = models.ar_features(W, p=24)
    A_e, S_e = models.envelope_features(W, band=BAND)
    chart45 = np.hstack([A_c, S_c, A_e, S_e])
    W16 = decimate(W.astype(np.float64), 4, ftype="fir", axis=1)
    q64 = np.quantile(W16, QS, axis=1).T
    return chart45, q64


def build():
    caches = {w: os.path.join(RESULTS, f"exp35_features_w{w}.npz") for w in WINS}
    if all(os.path.exists(c) for c in caches.values()):
        return {w: dict(np.load(c)) for w, c in caches.items()}
    groups = [(data_paderborn.HEALTHY, 0), (data_paderborn.REAL_OR, 1),
              (data_paderborn.REAL_IR, 2)]
    codes = sorted({c for cs, _ in groups for c in cs})
    code_id = {c: i for i, c in enumerate(codes)}
    acc = {w: {k: [] for k in ("chart45", "q64", "fault", "cond", "bearing")}
           for w in WINS}
    t0 = time.time()
    for cs, flabel in groups:
        for code in cs:
            for ci, cname in enumerate(data_paderborn.CONDS):
                for idx in range(1, FPC + 1):
                    path = os.path.join(data_paderborn.ROOT, code,
                                        f"{cname}_{code}_{idx}.mat")
                    vib = data_paderborn._channels(path)["vibration_1"].astype(np.float32)
                    n = vib.size
                    for w in WINS:
                        starts = np.linspace(0, n - w, WPF).astype(int)
                        W = np.stack([vib[s:s + w] for s in starts])
                        W = W[np.isfinite(W).all(1)]
                        c45, q = _feat(W)
                        a = acc[w]
                        a["chart45"].append(c45)
                        a["q64"].append(q)
                        a["fault"] += [flabel] * len(W)
                        a["cond"] += [ci] * len(W)
                        a["bearing"] += [code_id[code]] * len(W)
            print(f"{code} done ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for w in WINS:
        a = acc[w]
        d = dict(chart45=np.vstack(a["chart45"]), q64=np.vstack(a["q64"]),
                 fault=np.asarray(a["fault"]), cond=np.asarray(a["cond"]),
                 bearing=np.asarray(a["bearing"]), codes=np.asarray(codes))
        np.savez(caches[w], **d)
        out[w] = d
    return out


def loo(X, fault, unit, cond, healthy):
    au = []
    for h in healthy:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        sc = geometry.Standardizer().fit(X[tr])
        Xs = sc.transform(X)
        Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
        cents = geometry.healthy_centroids(Xw[tr], cond[tr])
        s = np.linalg.norm(geometry.nearest_centroid_center(Xw, cents)[evm], axis=1)
        au.append(roc_auc_score(y, s))
    return np.array(au)


def noise_share(X, fault, unit, cond):
    h = fault == 0
    Xh = X[h]
    Xh = (Xh - Xh.mean(0)) / (Xh.std(0) + 1e-12)
    uh, ch = unit[h], cond[h]
    cell = np.zeros(Xh.shape[1])
    within_c = np.zeros(Xh.shape[1])
    for g in np.unique(ch):
        mg = ch == g
        Z = Xh[mg] - Xh[mg].mean(0)
        within_c += (Z ** 2).sum(0)
        for u in np.unique(uh[mg]):
            mu = mg & (uh == u)
            Zu = Xh[mu] - Xh[mu].mean(0)
            cell += (Zu ** 2).sum(0)
    return float(cell.sum() / within_c.sum())


def main():
    feats = build()
    out = {}
    for w in WINS:
        d = feats[w]
        fault, unit, cond = d["fault"], d["bearing"], d["cond"]
        codes = [str(c) for c in d["codes"]]
        healthy = [i for i, c in enumerate(codes) if c.startswith("K0")]
        c45 = d["chart45"].astype(np.float64)
        f109 = np.hstack([c45, d["q64"].astype(np.float64)])
        a45 = loo(c45, fault, unit, cond, healthy)
        a109 = loo(f109, fault, unit, cond, healthy)
        sh = noise_share(c45, fault, unit, cond)
        out[w] = dict(seconds=w / 64000, n_windows=int(len(fault)),
                      chart45=a45.tolist(), fused109=a109.tolist(),
                      chart45_mean=float(a45.mean()), chart45_sd=float(a45.std()),
                      fused109_mean=float(a109.mean()), fused109_sd=float(a109.std()),
                      noise_share=sh)
        print(f"{w / 64000:.3f}s  chart45 {a45.mean():.3f}+-{a45.std():.3f}  "
              f"fused109 {a109.mean():.3f}+-{a109.std():.3f}  noise share {sh:.3f}",
              flush=True)

    m = {w: out[w]["chart45_mean"] for w in WINS}
    f = {w: out[w]["fused109_mean"] for w in WINS}
    sh = [out[w]["noise_share"] for w in WINS]
    chk = {
        "W35-0": abs(m[16384] - 0.969) < 0.0005 and abs(f[16384] - 0.992) < 0.0005,
        "W35-1": m[8192] >= 0.93,
        "W35-2": abs(m[32768] - m[16384]) <= 0.02 and abs(m[65536] - m[16384]) <= 0.02,
        "W35-3": all(a > b for a, b in zip(sh, sh[1:])) and sh[-1] <= 0.5 * sh[0],
        "W35-4": all(f[w] >= 0.98 for w in WINS if w >= 8192),
        "W35-5": m[4096] < m[16384],
    }
    for k, v in chk.items():
        print(f"{k}: {'HIT' if v else 'MISS'}")
    with open(os.path.join(RESULTS, "exp35_window_length.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(per_window={str(w): out[w] for w in WINS},
                       predictions={k: bool(v) for k, v in chk.items()}), fh, indent=2)
    print("saved -> exp35_window_length.json")


if __name__ == "__main__":
    main()
