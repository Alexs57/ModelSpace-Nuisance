"""Exp14: verify the accidental finding from exp13 - W1-amplitude on
16 kHz-decimated windows (0.971) appears to edge ours (0.969). Compute
per-rotation LOO AUROCs for: ours, W1-amp on 64 kHz (exp06 original),
W1-amp on 16 kHz (exp13 variant); report paired differences and wins.
Anti-self-deception clause: whatever wins goes in the table as-is.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
QS = np.linspace(0.01, 0.99, 64)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]

    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    Q64 = np.quantile(ds["Y"].astype(np.float64), QS, axis=1).T
    Y16 = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    Q16 = np.quantile(Y16, QS, axis=1).T

    def w1(Q, tr, evm):
        s = np.empty(int(evm.sum()))
        ce = cond[evm]
        for g in range(4):
            ref = Q[tr & (cond == g)].mean(0)
            s[ce == g] = np.abs(Q[evm][ce == g] - ref).mean(1)
        return s

    rows = {"ours": [], "w1amp_64k": [], "w1amp_16k": []}
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        sc = geometry.Standardizer().fit(fused[tr])
        Xs = sc.transform(fused)
        Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
        cents = geometry.healthy_centroids(Xw[tr], cond[tr])
        s = np.linalg.norm(geometry.nearest_centroid_center(Xw, cents)[evm],
                           axis=1)
        rows["ours"].append(roc_auc_score(y, s))
        rows["w1amp_64k"].append(roc_auc_score(y, w1(Q64, tr, evm)))
        rows["w1amp_16k"].append(roc_auc_score(y, w1(Q16, tr, evm)))

    for k, v in rows.items():
        print(f"{k:<10} {np.mean(v):.3f}+-{np.std(v):.3f}  "
              + " ".join(f"{x:.3f}" for x in v))
    a, b = np.array(rows["ours"]), np.array(rows["w1amp_16k"])
    print(f"paired ours-vs-16k: mean diff={np.mean(a - b):+.4f}, "
          f"ours wins {(a > b).sum()}/6, diffs="
          + " ".join(f"{d:+.3f}" for d in a - b))

    with open(os.path.join(RESULTS, "exp14_w1amp16k.json"), "w",
              encoding="utf-8") as fh:
        json.dump({k: [float(x) for x in v] for k, v in rows.items()}, fh,
                  indent=2)
    print("saved -> exp14_w1amp16k.json")


if __name__ == "__main__":
    main()
