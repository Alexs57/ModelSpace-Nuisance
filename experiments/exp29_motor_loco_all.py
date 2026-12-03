"""Exp29: motor leave-one-CONDITION-out detection over EVERY LOCO-eligible fault
class (anti-cherry-pick escalation of exp28).

WHY: exp28 ran motor LOCO on only 5 of the dataset's fault classes (the ones we
happened to extract under a disk constraint). The full MCC5-THU archive provides
22 fault classes with the COMPLETE 2x3 operating-condition grid (load {20,40} Nm
x speed {1000,2000,3000} rpm), i.e. 22 LOCO-eligible classes. Reporting 5 of 22
is a cherry-pick anyone can catch (the data is public). This experiment runs
the identical LOCO protocol on every class for which the dataset gives the full
grid -- selection is dataset-defined, not author-defined -- and reports all
classes, win or lose.

PROTOCOL (identical to exp28, only the class set changes): for each held-out
condition g, fit the geometry (standardize + whiten by condition + orbit span of
the 5 SEEN conditions) on healthy windows from the other 5 conditions; at
condition g, score healthy vs each fault's windows. quotient score = residual
after projecting out the seen-condition orbit (condition-invariant by
construction). AUROC = health-vs-fault separability. Mean over the 6 held-out
conditions. Every held-out condition is INTERPOLATED within the training span
(filled grid) -- Prop A.4 feasible region, model-space gets a fair shot.

Representations: ms_vib / amp_vib = AR(24)+log-scales / quantiles on the 3
vibration channels; ms_curr / amp_curr = same on the 3 current channels.

PRE-REGISTERED PREDICTIONS (committed before the all-class run; the prior 5-class
result was ms_vib=1.000 everywhere, amp_vib mean 0.72):
  P29-1 (the win generalizes): ms_vib beats amp_vib (diff > 0 AUROC) on a strict
        MAJORITY (> 50%) of LOCO-eligible classes. The vibration model-space
        condition-stripping advantage is not specific to the 5 originally chosen.
  P29-2 (honest softening, guards the suspicious perfect score): ms_vib does NOT
        reach AUROC >= 0.99 on ALL classes -- at least 3 classes fall below 0.99.
        The "1.000 everywhere" on the original 5 was an optimistic subset.
  P29-3 (fault-physics gradient): the mean (ms_vib - amp_vib) advantage is LARGER
        on the electromagnetic/distributed family (broken_bar, winding_*,
        *eccentricity*, voltage_*, bend) than on the pure-bearing family
        (localized impulsive). Continues the exp17/exp26 dichotomy: model-space's
        condition-robustness is stronger for distributed/dynamic faults.
  P29-4 (current-channel negative replicates exp28): on electromagnetic faults,
        ms_curr does NOT beat amp_curr under LOCO (mean diff <= 0). The
        fixed-condition current dynamics advantage (exp27, +0.074) does not
        survive condition shift (exp28 L28-1 already failed at -0.178).
  P29-5 (aggregate still wins): despite softening, mean ms_vib over ALL classes >
        mean amp_vib over ALL classes. Model-space still wins on average under
        interpolated LOCO.
  HONESTY / DOWNGRADE CLAUSE: if ms_vib loses to amp_vib on a majority of classes
        (P29-1 fails), the motor headline is downgraded from "decisive win" to
        "wins on a subset", reported as such in the paper; never forced as a win.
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
CONDS = [(20, 1000), (20, 2000), (20, 3000), (40, 1000), (40, 2000), (40, 3000)]
COND_IX = {c: i for i, c in enumerate(CONDS)}

# fault-physics families (for P29-3); membership by substring on the class name
def family(cls):
    if "_and_" in cls:
        return "compound"
    if cls.startswith("bearing"):
        return "bearing"
    return "electromagnetic"   # broken_bar, winding_*, *eccentricity*, voltage_*, bend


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
    cls = b.split("_torque_")[0].split("_speed_")[0]
    m = re.search(r"_(\d+)Nm_(\d+)rpm_", b)
    if not m:
        return cls, None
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


def discover_eligible(files):
    """Group files by class; a class is LOCO-eligible iff it has all 6 conditions
    of the filled grid. Returns (eligible_fault_classes, files_by_class)."""
    by_cls = {}
    for f in files:
        cls, cc = parse(f)
        if cc is None or cc not in COND_IX:
            continue
        by_cls.setdefault(cls, {})[COND_IX[cc]] = f
    eligible = sorted(c for c, d in by_cls.items()
                      if c != "health" and len(d) == len(CONDS))
    return eligible, by_cls


def build(eligible, by_cls):
    cache = os.path.join(RESULTS, "exp29_features.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    classes = ["health"] + eligible
    reps = {"ms_curr": ("ms", CURR), "amp_curr": ("amp", CURR),
            "ms_vib": ("ms", VIB), "amp_vib": ("amp", VIB)}
    acc = {k: [] for k in reps}
    fault, cond = [], []
    for cls in classes:
        for g, f in sorted(by_cls[cls].items()):
            arr = load_csv(f)
            nw = None
            for k, (kind, cols) in reps.items():
                fe = win_feats(arr, cols, kind)
                acc[k].append(fe)
                nw = len(fe)
            fault += [cls] * nw
            cond += [g] * nw
            print(f"  {cls:<42} cond{g} {nw} win", flush=True)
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


def loco_per_class(D, eligible):
    fault, cond = D["fault"], D["cond"]
    reps = ["ms_vib", "amp_vib", "ms_curr", "amp_curr"]
    is_health = fault == "health"
    out = {fc: {} for fc in eligible}
    for fc in eligible:
        sel = is_health | (fault == fc)
        for r in reps:
            X = D[r][sel]
            cnd = cond[sel]
            fa = fault[sel]
            aus = []
            for g in range(len(CONDS)):
                tr = (fa == "health") & (cnd != g)
                ev = ((fa == "health") & (cnd == g)) | ((fa == fc) & (cnd == g))
                y = (fa[ev] == fc).astype(int)
                if y.sum() == 0 or y.sum() == len(y):
                    continue
                aus.append(quotient_auroc(X, tr, cnd, ev, y))
            out[fc][r] = float(np.mean(aus)) if aus else float("nan")
    return out


def main():
    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.csv")))
    eligible, by_cls = discover_eligible(files)
    print(f"LOCO-eligible fault classes (full 6-condition grid): {len(eligible)}")
    for fc in eligible:
        print(f"  {fc:<42} [{family(fc)}]")
    D = build(eligible, by_cls)
    tab = loco_per_class(D, eligible)

    print("\n=== LOCO AUROC per class (mean over 6 held-out conditions) ===")
    print(f"{'fault':<42} {'fam':<14} {'ms_vib':>7} {'amp_vib':>7} "
          f"{'ms_curr':>7} {'amp_curr':>7}")
    for fc in eligible:
        t = tab[fc]
        print(f"{fc:<42} {family(fc):<14} "
              f"{t['ms_vib']:>7.3f} {t['amp_vib']:>7.3f} "
              f"{t['ms_curr']:>7.3f} {t['amp_curr']:>7.3f}")

    # ---- pre-registered scoring ----
    msv = {fc: tab[fc]["ms_vib"] for fc in eligible}
    ampv = {fc: tab[fc]["amp_vib"] for fc in eligible}
    win = [fc for fc in eligible if msv[fc] > ampv[fc]]
    below99 = [fc for fc in eligible if msv[fc] < 0.99]
    fams = {}
    for fam in ("electromagnetic", "bearing", "compound"):
        cs = [fc for fc in eligible if family(fc) == fam]
        if cs:
            fams[fam] = float(np.mean([msv[c] - ampv[c] for c in cs]))
    em = [fc for fc in eligible if family(fc) == "electromagnetic"]
    ms_curr_em = float(np.mean([tab[fc]["ms_curr"] for fc in em]))
    amp_curr_em = float(np.mean([tab[fc]["amp_curr"] for fc in em]))
    mean_msv = float(np.mean(list(msv.values())))
    mean_ampv = float(np.mean(list(ampv.values())))

    print("\n=== pre-registered checks ===")
    print(f"P29-1 ms_vib>amp_vib on >50% classes: "
          f"{len(win) > len(eligible) / 2}  ({len(win)}/{len(eligible)})")
    print(f"P29-2 >=3 classes ms_vib<0.99: {len(below99) >= 3}  "
          f"({len(below99)} below 0.99: {below99})")
    print(f"P29-3 EM advantage > bearing advantage: "
          f"{fams.get('electromagnetic', float('-inf')) > fams.get('bearing', float('inf'))}  "
          f"(EM {fams.get('electromagnetic', float('nan')):+.3f} vs "
          f"bearing {fams.get('bearing', float('nan')):+.3f})")
    print(f"P29-4 ms_curr NOT> amp_curr on EM (diff<=0): "
          f"{ms_curr_em - amp_curr_em <= 0}  "
          f"({ms_curr_em:.3f} vs {amp_curr_em:.3f}, diff {ms_curr_em - amp_curr_em:+.3f})")
    print(f"P29-5 mean ms_vib > mean amp_vib: {mean_msv > mean_ampv}  "
          f"({mean_msv:.3f} vs {mean_ampv:.3f})")

    out = dict(
        n_eligible=len(eligible), eligible=eligible,
        per_fault=tab,
        family_vib_advantage=fams,
        electromagnetic_current=dict(ms_curr=ms_curr_em, amp_curr=amp_curr_em,
                                     diff=ms_curr_em - amp_curr_em),
        mean_ms_vib=mean_msv, mean_amp_vib=mean_ampv,
        ms_vib_wins=len(win), n_classes=len(eligible),
        classes_below_0p99=below99,
        checks=dict(
            P29_1=bool(len(win) > len(eligible) / 2),
            P29_2=bool(len(below99) >= 3),
            P29_3=bool(fams.get("electromagnetic", float("-inf")) >
                       fams.get("bearing", float("inf"))),
            P29_4=bool(ms_curr_em - amp_curr_em <= 0),
            P29_5=bool(mean_msv > mean_ampv),
        ),
    )
    with open(os.path.join(RESULTS, "exp29_motor_loco_all.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("\nsaved -> exp29_motor_loco_all.json")


if __name__ == "__main__":
    main()
