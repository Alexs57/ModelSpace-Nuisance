"""Exp28: motor leave-one-CONDITION-out detection -- does the current-channel
dynamics advantage SURVIVE condition shift? (exp27 escalation)

exp27 (fixed condition) showed model-space AR on the 3-phase CURRENT channels
decisively beats amplitude on the electrical fault broken_bar (0.894 vs 0.671),
but vibration saturated (ceiling). The pre-registered escalation: leave-one-
condition-out, the dataset's intended hard setting. This is the decisive test
the bearing data could never give -- exp26 showed model-space LOSES under
condition shift on bearings (impulsive faults, vibration). Here the question is
whether the dynamics representation, on a dynamic (electrical) fault via current,
WINS under the same condition shift.

Fairness note: the 6 torque conditions form a filled 2x3 grid (load {20,40} Nm x
speed {1000,2000,3000} rpm), so every held-out condition is INTERPOLATED within
the training span -- not extrapolated outside it like exp26's lone low-speed
condition (Prop A.4 infeasible region). Model-space gets a fair shot.

Protocol (mirrors exp26): for each held-out condition g, fit the geometry
(standardize + whiten by condition + orbit span of the 5 SEEN conditions) on
healthy windows from the other 5 conditions; at condition g score healthy vs
each fault's windows. quotient score = residual after projecting out the seen
condition orbit (condition-invariant by construction). Average over the 6
held-out conditions.

Representations (the decisive comparison): ms_curr = AR(p) coeffs + log-scales
on the 3 current channels; amp_curr = quantiles on the 3 current channels;
ms_vib / amp_vib = same on the 3 vibration channels. Classes: health + electrical
{broken_bar, winding_L, winding_H} + bearing {bearing_outer_L, bearing_inner_H}.

PRE-REGISTERED PREDICTIONS (committed before the LOCO run):
  L28-1 (the ceiling-break): under LOCO, on the ELECTRICAL faults, ms_curr beats
        amp_curr by > 0.03 AUROC (mean over electrical faults). The current
        dynamics advantage survives condition shift.
  L28-2 (fault-physics dichotomy): the LOCO electrical-current result is the
        OPPOSITE sign of exp26's bearing-vibration result -- model-space's
        condition-robustness depends on the fault being dynamic, not impulsive.
  L28-3 (bearing control): under LOCO, on BEARING faults, ms_vib does NOT beat
        amp_vib (diff <= 0.03), consistent with exp26 / exp17.
  Honesty: if ms_curr loses to amp_curr under LOCO on electrical faults
        (L28-1 fails), the win is fixed-condition-only and does not survive
        condition shift; report as such, never force into the paper as a win.
"""
import glob
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import geometry, models  # noqa: E402

SAMPLE_DIR = os.environ.get(
    "MOTOR_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "motor", "sample"),
)  # MCC5-THU Motor CSVs; override with $MOTOR_DATA_ROOT
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
N_COL = 9
WIN = 12800
HOP = 12800
AR_P = 24
QS = np.linspace(0.01, 0.99, 32)
VIB = [3, 4, 5]
CURR = [6, 7, 8]
CLASSES = ["health", "broken_bar", "winding_L", "winding_H",
           "bearing_outer_L", "bearing_inner_H"]
ELECTRICAL = ["broken_bar", "winding_L", "winding_H"]
BEARING = ["bearing_outer_L", "bearing_inner_H"]
CONDS = [(20, 1000), (20, 2000), (20, 3000), (40, 1000), (40, 2000), (40, 3000)]
COND_IX = {c: i for i, c in enumerate(CONDS)}


def load_csv(path):
    cache = path + ".npy"
    if os.path.exists(cache):
        return np.load(cache)
    txt = open(path, "r").read()
    arr = np.array(txt.replace("\n", ",").rstrip(", \n").split(","),
                   dtype=np.float32)
    arr = arr[: arr.size // N_COL * N_COL].reshape(-1, N_COL)
    np.save(cache, arr)
    return arr


def parse(fname):
    b = os.path.basename(fname)
    cls = b.split("_torque_")[0]
    m = re.search(r"_(\d+)Nm_(\d+)rpm_", b)
    return cls, (int(m.group(1)), int(m.group(2)))


def win_feats(arr, cols, kind):
    n = (len(arr) - WIN) // HOP + 1
    rows = []
    for i in range(max(n, 0)):
        seg = arr[i * HOP: i * HOP + WIN]
        fr = []
        for c in cols:
            w = seg[:, c]
            if kind == "ms":
                a, lr, ls = models.fit_ar_window(w, p=AR_P)
                fr.append(np.r_[a, lr, ls])
            else:
                fr.append(np.quantile(w, QS))
        rows.append(np.concatenate(fr))
    return np.asarray(rows, dtype=np.float32)


def build():
    cache = os.path.join(RESULTS, "exp28_features.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.csv")))
    reps = {"ms_curr": ("ms", CURR), "amp_curr": ("amp", CURR),
            "ms_vib": ("ms", VIB), "amp_vib": ("amp", VIB)}
    acc = {k: [] for k in reps}
    fault, cond = [], []
    for f in files:
        cls, cc = parse(f)
        if cls not in CLASSES or cc not in COND_IX:
            continue
        arr = load_csv(f)
        nw = None
        for k, (kind, cols) in reps.items():
            fe = win_feats(arr, cols, kind)
            acc[k].append(fe)
            nw = len(fe)
        fault += [cls] * nw
        cond += [COND_IX[cc]] * nw
        print(f"  {cls:<18} cond{COND_IX[cc]} ({cc[0]}Nm,{cc[1]}rpm) {nw} win",
              flush=True)
    out = {k: np.vstack(v) for k, v in acc.items()}
    out["fault"] = np.array(fault)
    out["cond"] = np.array(cond)
    np.savez(cache, **out)
    return out


def quotient_auroc(X, tr, cond, ev, y):
    sc = geometry.Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    V = geometry.condition_subspace(Xw[tr], cond[tr])
    q = geometry.project_out(Xw - Xw[tr].mean(0), V)
    s = np.linalg.norm(q[ev], axis=1)
    return roc_auc_score(y, s)


def main():
    D = build()
    fault, cond = D["fault"], D["cond"]
    reps = ["ms_curr", "amp_curr", "ms_vib", "amp_vib"]
    is_health = fault == "health"
    # per (rep, fault) averaged over held-out conditions
    res = {r: {fc: [] for fc in CLASSES if fc != "health"} for r in reps}
    for g in range(6):
        for fc in CLASSES:
            if fc == "health":
                continue
            sel = is_health | (fault == fc)
            for r in reps:
                X = D[r][sel]
                cnd = cond[sel]
                fa = fault[sel]
                tr = (fa == "health") & (cnd != g)
                ev = ((fa == "health") & (cnd == g)) | ((fa == fc) & (cnd == g))
                y = (fa[ev] == fc).astype(int)
                if y.sum() == 0 or y.sum() == len(y):
                    continue
                au = quotient_auroc(X, tr, cnd, ev, y)
                res[r][fc].append(au)
    summ = {r: {fc: float(np.mean(v)) for fc, v in d.items() if v}
            for r, d in res.items()}
    print("\n=== LOCO AUROC (mean over 6 held-out conditions) ===")
    print(f"{'fault':<18} {'ms_curr':>8} {'amp_curr':>8} {'ms_vib':>8} {'amp_vib':>8}")
    for fc in [c for c in CLASSES if c != "health"]:
        print(f"{fc:<18} " + " ".join(f"{summ[r].get(fc, float('nan')):>8.3f}"
                                       for r in reps))
    e_ms = np.mean([summ["ms_curr"][fc] for fc in ELECTRICAL])
    e_amp = np.mean([summ["amp_curr"][fc] for fc in ELECTRICAL])
    b_ms = np.mean([summ["ms_vib"][fc] for fc in BEARING])
    b_amp = np.mean([summ["amp_vib"][fc] for fc in BEARING])
    print(f"\nELECTRICAL current: ms_curr {e_ms:.3f} vs amp_curr {e_amp:.3f} "
          f"(diff {e_ms - e_amp:+.3f})")
    print(f"BEARING vibration : ms_vib  {b_ms:.3f} vs amp_vib  {b_amp:.3f} "
          f"(diff {b_ms - b_amp:+.3f})")
    print(f"L28-1 ms_curr beats amp_curr on electrical by >0.03: "
          f"{e_ms - e_amp > 0.03} ({e_ms - e_amp:+.3f})")
    print(f"L28-2 electrical-current win is opposite sign to bearing(exp26 neg): "
          f"{(e_ms - e_amp) > 0}")
    print(f"L28-3 ms_vib NOT > amp_vib on bearing (<=0.03): "
          f"{b_ms - b_amp <= 0.03} ({b_ms - b_amp:+.3f})")
    out = dict(per_fault=summ,
               electrical=dict(ms_curr=e_ms, amp_curr=e_amp, diff=e_ms - e_amp),
               bearing=dict(ms_vib=b_ms, amp_vib=b_amp, diff=b_ms - b_amp))
    with open(os.path.join(RESULTS, "exp28_motor_loco.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("saved -> exp28_motor_loco.json")


if __name__ == "__main__":
    main()
