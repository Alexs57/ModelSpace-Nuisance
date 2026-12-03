"""Exp27: motor dataset (MCC5-THU) detection probe -- the dynamics-advantage test.

An external-validity datapoint on a non-bearing system. The bearing
testbeds put the model-space chart on amplitude's home turf (impulsive faults),
where it only ties (LOUO) or loses (LOCO exp26, noise exp17). The motor set has
ELECTRICAL faults (stator winding short, broken rotor bar) recorded with 3-phase
CURRENT channels -- a genuinely dynamic fault signature (MCSA), the one place a
dynamics representation should beat amplitude statistics. It also has bearing
faults (impulsive) as the within-dataset control.

Setup (this lean first probe): fixed operating condition (torque mode, 20 Nm,
1000 rpm). Healthy-only reference = the `health` recording at that condition.
Window each 90 s recording; for each fault recording, score its windows against
the healthy windows (standardize on healthy, score = L2 distance from healthy
mean). AUROC = health-vs-fault separability. One specimen per fault (no
replicates), so this is within-condition novelty detection, not LOUO.

Representations compared, per channel group:
  ms_vib   : model-space AR(p) coeffs + log-scales on the 3 vibration channels
  amp_vib  : amplitude quantiles on the 3 vibration channels
  ms_curr  : model-space AR(p) coeffs + log-scales on the 3 current channels
  amp_curr : amplitude quantiles on the 3 current channels
The decisive cells: ms_curr vs amp_curr on ELECTRICAL faults (winding, broken
bar); ms_vib vs amp_vib on BEARING faults.

PRE-REGISTERED PREDICTIONS (committed before any motor result):
  M27-1 (dynamics advantage, the reason to run this): on ELECTRICAL faults
        (winding_L, winding_H, broken_bar), ms_curr beats amp_curr by > 0.03
        AUROC (mean over the electrical faults). The current dynamics carry the
        fault; AR captures it, quantiles do not.
  M27-2 (amplitude keeps its turf): on BEARING faults (bearing_outer_L,
        bearing_inner_H), amp_vib >= ms_vib - 0.03 (amplitude ties or wins);
        consistent with exp17/exp26 that impulsive faults are amplitude's home.
  M27-3 (sanity): at fixed condition every fault is detectable -- best
        representation reaches AUROC > 0.90 for all faults (no condition shift,
        so unlike exp26 LOCO this should not collapse).
  Honesty / escalation clauses:
    (a) If ms_curr does NOT beat amp_curr on electrical faults (M27-1 fails),
        the dynamics-advantage hypothesis is dead even on its best-case domain;
        the motor set is then reported only as an external-validity /
        theory-prediction datapoint, never forced into the paper as a win.
    (b) If BOTH methods saturate (AUROC ~ 1.0 everywhere, ceiling effect at
        fixed condition), the probe is uninformative; escalate to leave-one-
        condition-out (train healthy on other conditions, test at held-out) --
        the dataset's intended use and a harder, discriminating setting.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import models  # noqa: E402

SAMPLE_DIR = os.environ.get(
    "MOTOR_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "motor", "sample"),
)  # MCC5-THU Motor CSVs; override with $MOTOR_DATA_ROOT
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FS = 12800              # Hz, documented sampling rate
WIN = 12800             # 1 s windows
HOP = 12800             # non-overlapping
AR_P = 24
QS = np.linspace(0.01, 0.99, 32)

# documented 9-column layout (0-based); verify with --verify
COL = dict(time=0, keyphase=1, torque=2, vib=[3, 4, 5], curr=[6, 7, 8])

ELECTRICAL = ["winding_L", "winding_H", "broken_bar"]
BEARING = ["bearing_outer_L", "bearing_inner_H"]


N_COL = 9


def load_csv(path):
    """Read a motor CSV -> float32 array (n_samples, 9). Pure numpy, fast
    (split + np.array, ~1.4 s vs 67 s for fromstring). Caches to <path>.npy so
    reruns are instant. Confirmed headerless, 9 comma-separated columns."""
    cache = path + ".npy"
    if os.path.exists(cache):
        return np.load(cache)
    with open(path, "r") as fh:
        txt = fh.read()
    head = txt[:64].split(",")[0]
    try:
        float(head.split("\n")[0])
    except ValueError:
        txt = txt.split("\n", 1)[1]
    arr = np.array(txt.replace("\n", ",").rstrip(", \n").split(","),
                   dtype=np.float32)
    arr = arr[: arr.size // N_COL * N_COL].reshape(-1, N_COL)
    np.save(cache, arr)
    return arr


def fault_name(fname):
    base = os.path.basename(fname)
    return base.split("_torque_")[0].split("_speed_")[0]


def windows(x):
    n = (len(x) - WIN) // HOP + 1
    return [x[i * HOP: i * HOP + WIN] for i in range(max(n, 0))]


def feats(arr, cols, kind):
    """arr: (n_samples, n_cols). Build per-window features over the given column
    indices. kind in {ms, amp}. Returns (n_windows, d)."""
    out = []
    for c in cols:
        sig = arr[:, c]
        wins = windows(sig)
        col_feats = []
        for w in wins:
            if kind == "ms":
                a, lr, ls = models.fit_ar_window(w, p=AR_P)
                col_feats.append(np.r_[a, lr, ls])
            else:  # amp
                col_feats.append(np.quantile(w, QS))
        out.append(np.asarray(col_feats))
    return np.hstack(out)


def score(health_feats, fault_feats):
    mu = health_feats.mean(0)
    sd = health_feats.std(0) + 1e-9
    h = (health_feats - mu) / sd
    f = (fault_feats - mu) / sd
    s_h = np.linalg.norm(h, axis=1)
    s_f = np.linalg.norm(f, axis=1)
    y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
    s = np.r_[s_h, s_f]
    return roc_auc_score(y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="load one file, print shape + column sanity, exit")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.csv")))
    if not files:
        print("no sample CSVs in", SAMPLE_DIR)
        return
    if args.verify:
        a = load_csv(files[0])
        print("file:", os.path.basename(files[0]))
        print("shape:", a.shape)
        print("col0 monotonic increasing:", bool(np.all(np.diff(a[:, 0]) > 0)))
        print("col0 first 3:", a[:3, 0])
        print("col means:", np.round(a.mean(0), 4))
        print("col stds :", np.round(a.std(0), 4))
        print("expected ~%d samples (90 s x %d Hz)" % (90 * FS, FS))
        return

    health_file = [f for f in files if fault_name(f) == "health"]
    if not health_file:
        print("no health file found"); return
    H = load_csv(health_file[0])
    reps = {
        "ms_vib": ("ms", COL["vib"]), "amp_vib": ("amp", COL["vib"]),
        "ms_curr": ("ms", COL["curr"]), "amp_curr": ("amp", COL["curr"]),
    }
    hf = {k: feats(H, cols, kind) for k, (kind, cols) in reps.items()}
    print("health windows:", len(next(iter(hf.values()))))

    results = {}
    for f in files:
        name = fault_name(f)
        if name == "health":
            continue
        A = load_csv(f)
        row = {}
        for k, (kind, cols) in reps.items():
            ff = feats(A, cols, kind)
            row[k] = round(float(score(hf[k], ff)), 3)
        results[name] = row
        print(f"  {name:<34} " + " ".join(f"{k}={row[k]:.3f}" for k in reps))

    def grp(names, a, b):
        d = [results[n][a] - results[n][b] for n in names if n in results]
        return (np.mean([results[n][a] for n in names if n in results]),
                np.mean([results[n][b] for n in names if n in results]),
                np.mean(d))
    e_ms, e_amp, e_d = grp(ELECTRICAL, "ms_curr", "amp_curr")
    b_ms, b_amp, b_d = grp(BEARING, "ms_vib", "amp_vib")
    print(f"\nELECTRICAL (current): ms_curr {e_ms:.3f} vs amp_curr {e_amp:.3f} "
          f"(diff {e_d:+.3f})")
    print(f"BEARING (vibration) : ms_vib  {b_ms:.3f} vs amp_vib  {b_amp:.3f} "
          f"(diff {b_d:+.3f})")
    print(f"M27-1 ms_curr beats amp_curr on electrical by >0.03: {e_d > 0.03}")
    print(f"M27-2 amp_vib >= ms_vib-0.03 on bearing: {b_amp >= b_ms - 0.03}")
    allbest = [max(r.values()) for r in results.values()]
    print(f"M27-3 every fault best-rep AUROC>0.90: {all(x > 0.90 for x in allbest)} "
          f"(min {min(allbest):.3f})")
    sat = all(x > 0.99 for x in allbest)
    print(f"ceiling check (all best >0.99 -> escalate to LOCO): {sat}")

    out = dict(condition="torque_20Nm_1000rpm", win=WIN, ar_p=AR_P,
               per_fault=results,
               electrical=dict(ms_curr=e_ms, amp_curr=e_amp, diff=e_d),
               bearing=dict(ms_vib=b_ms, amp_vib=b_amp, diff=b_d))
    with open(os.path.join(RESULTS, "exp27_motor_probe.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("saved -> exp27_motor_probe.json")


if __name__ == "__main__":
    main()
