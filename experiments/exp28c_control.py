"""Exp28c: is the condition-orbit QUOTIENT necessary, or are AR features just
naturally condition-robust? The paper's contribution is the nuisance-stripping,
not 'AR features are discriminative'. So compare, under the same LOCO:
  global   : standardize on train healthy, score = ||x - train_mean|| (NO
             condition model -- the held-out condition's offset is left in).
  quotient : standardize + whiten-by-condition + project out the seen orbit
             (exp28's condition-invariant score).
For ms_vib and amp_vib. If ms_vib_global << ms_vib_quotient, the condition
machinery is essential. If ms_vib_global is already ~1.0, AR features are
condition-robust on their own and the orbit adds little (honest either way).

PRE-REGISTERED:
  C1: ms_vib_quotient > ms_vib_global (the orbit/whitening helps model-space
      under condition shift). If global already ~1.0, report that honestly.
  C2: the quotient helps ms_vib more than it helps amp_vib (amplitude entangles
      fault with condition, so the orbit cannot cleanly separate -- exp25 DANN
      finding that condition/fault share directions in amplitude space).
Reuses exp28_features.npz.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["health", "broken_bar", "winding_L", "winding_H",
           "bearing_outer_L", "bearing_inner_H"]
FAULTS = [c for c in CLASSES if c != "health"]


def global_scores(X, tr):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    return np.linalg.norm(Xs - Xs[tr].mean(0), axis=1)


def quotient_scores(X, tr, cond):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    return np.linalg.norm(q, axis=1)


def loco(X, fault, cond, mode):
    out = {}
    for fc in FAULTS:
        aus = []
        for g in range(6):
            sel = (fault == "health") | (fault == fc)
            Xs, fa, cn = X[sel], fault[sel], cond[sel]
            tr = (fa == "health") & (cn != g)
            ev = ((fa == "health") & (cn == g)) | ((fa == fc) & (cn == g))
            y = (fa[ev] == fc).astype(int)
            s = global_scores(Xs, tr) if mode == "global" else quotient_scores(Xs, tr, cn)
            aus.append(roc_auc_score(y, s[ev]))
        out[fc] = float(np.mean(aus))
    return out


def main():
    z = np.load(os.path.join(RESULTS, "exp28_features.npz"), allow_pickle=True)
    fault, cond = z["fault"], z["cond"]
    cols = [("ms_vib", "global"), ("ms_vib", "quotient"),
            ("amp_vib", "global"), ("amp_vib", "quotient")]
    tab = {f"{r}/{m}": loco(z[r], fault, cond, m) for r, m in cols}
    print(f"{'fault':<18} " + " ".join(f"{k:>16}" for k in tab))
    for fc in FAULTS:
        print(f"{fc:<18} " + " ".join(f"{tab[k][fc]:>16.3f}" for k in tab))
    print("means:")
    m = {k: float(np.mean([tab[k][fc] for fc in FAULTS])) for k in tab}
    for k in tab:
        print(f"  {k:<18} {m[k]:.3f}")
    print(f"\nC1 ms_vib quotient>global: {m['ms_vib/quotient'] > m['ms_vib/global']} "
          f"(quot {m['ms_vib/quotient']:.3f} vs global {m['ms_vib/global']:.3f}, "
          f"+{m['ms_vib/quotient'] - m['ms_vib/global']:.3f})")
    ms_gain = m["ms_vib/quotient"] - m["ms_vib/global"]
    amp_gain = m["amp_vib/quotient"] - m["amp_vib/global"]
    print(f"C2 quotient helps ms_vib more than amp_vib: {ms_gain > amp_gain} "
          f"(ms +{ms_gain:.3f} vs amp +{amp_gain:.3f})")
    json.dump(tab, open(os.path.join(RESULTS, "exp28c_control.json"), "w"),
              indent=2, default=float)
    print("saved -> exp28c_control.json")


if __name__ == "__main__":
    main()
