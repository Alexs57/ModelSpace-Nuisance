"""Exp22: selective typing with calibrated abstention.

The attack: "label-free typing" is a forced argmax over OR/IR; it cannot
say "unknown" and so overclaims. The answer is to treat the anchor
margin as a confidence and ABSTAIN below a threshold, then report the
risk-coverage trade-off and show that out-of-taxonomy faults (cage,
mixed, weak-ball) concentrate at low confidence.

Confidence:
  Paderborn / XJTU single-mode (binary OR/IR): |log10(E_I/E_O)|.
  CWRU (3-class OR/IR/ball): log10(top1/top2) of the anchor energies.

Sources:
  Paderborn: recompute per-bearing margins (full-record order spectra,
             same machinery as exp05); 11 single-mode bearings.
  XJTU:      from exp18_xjtusy.json (15 bearings; 11 single-mode OR/IR,
             2 cage, 1 mixed, 1 IR+OR -> last 4 are out-of-taxonomy).
  CWRU:      from exp10_cwru.json record E-vectors (36 records,
             3-class; ball = documented weak-signature class).

PRE-REGISTERED PREDICTIONS (before run):
  V22-1: pooled single-mode (Paderborn 11 + XJTU 11) selective accuracy
         reaches 100% by coverage 0.85 (rejecting the least-confident
         15% removes every error).
  V22-2: the Paderborn error and the misclassified XJTU cage are both
         within the 3 lowest-confidence cases of the full pool.
  V22-3: out-of-taxonomy faults (2 cage + 1 mixed + 1 IR+OR) have median
         |margin| below the single-mode median.
  V22-4: CWRU ball records have lower mean top1-margin than OR/IR
         records (weak signatures = low confidence).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import anchors, data_paderborn, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
O_MAX, DO = 16.0, 0.005
TOL_REL, TOL_MIN = 0.025, 0.06
N_FILES = 20


def pad_file_order_spectrum(path, og):
    ch = data_paderborn._channels(path)
    vib = ch["vibration_1"].astype(np.float64)
    rpm = float(ch["speed"].mean())
    env = models._envelope(vib[None, :], BAND, 64000, (8, 4))[0]
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(env.size, np.prod((8, 4)) / 64000.0)
    return np.interp(og * (rpm / 60.0), freqs, spec)


def paderborn_margins():
    og = np.arange(DO, O_MAX, DO)
    bearings = ([(c, "OR") for c in data_paderborn.REAL_OR]
                + [(c, "IR") for c in data_paderborn.REAL_IR])
    out = {}
    for code, truth in bearings:
        specs = []
        for cname in data_paderborn.CONDS:
            for idx in range(1, N_FILES + 1):
                p = os.path.join(data_paderborn.ROOT, code,
                                 f"{cname}_{code}_{idx}.mat")
                specs.append(pad_file_order_spectrum(p, og))
        Sb = np.mean(specs, axis=0, keepdims=True)
        eo, ei = anchors.type_score(og, Sb, tol_rel=TOL_REL, tol_min=TOL_MIN)
        lr = float(np.log10((ei[0] + 1e-12) / (eo[0] + 1e-12)))
        out[code] = dict(truth=truth, pred="IR" if lr > 0 else "OR",
                         conf=abs(lr), margin=lr)
        print(f"  PAD {code} {truth} margin={lr:+.2f}", flush=True)
    return out


def risk_coverage(items):
    """items: list of (confidence, correct_bool). Returns coverage grid
    and selective accuracy (accuracy over the most-confident fraction)."""
    items = sorted(items, key=lambda t: -t[0])
    n = len(items)
    cov, sacc = [], []
    cum = 0
    for i, (_, ok) in enumerate(items, 1):
        cum += int(ok)
        cov.append(i / n)
        sacc.append(cum / i)
    return cov, sacc, items


def main():
    t0 = time.time()
    # ---- Paderborn ----
    pad = paderborn_margins()
    print(f"Paderborn done ({time.time()-t0:.0f}s)", flush=True)

    # ---- XJTU from cache ----
    xj = json.load(open(os.path.join(RESULTS, "exp18_xjtusy.json"),
                        encoding="utf-8"))["typing"]
    # ---- CWRU from cache ----
    cw = json.load(open(os.path.join(RESULTS, "exp10_cwru.json"),
                       encoding="utf-8"))["records"]

    # single-mode pool (binary): Paderborn 11 + XJTU OR/IR
    single = []
    for code, r in pad.items():
        single.append((r["conf"], r["pred"] == r["truth"], f"PAD:{code}",
                       r["truth"]))
    for nm, r in xj.items():
        if r["truth"] in ("OR", "IR"):
            single.append((abs(r["margin"]),
                           (("IR" if r["margin"] > 0 else "OR") == r["truth"]),
                           f"XJTU:{nm}", r["truth"]))
    # out-of-taxonomy (XJTU cage/mixed/IR+OR)
    oot = [(abs(r["margin"]), f"XJTU:{nm}", r["truth"])
           for nm, r in xj.items() if r["truth"] not in ("OR", "IR")]

    # ---- risk-coverage on single-mode pool ----
    cov, sacc, ordered = risk_coverage([(c, ok) for c, ok, _, _ in single])
    # coverage at which selective accuracy first hits 1.0 scanning down
    full_acc = sacc[-1]
    cov_100 = next((cov[i] for i in range(len(cov) - 1, -1, -1)
                    if sacc[i] < 1.0), 0.0)
    cov_100 = min([cov[i] for i in range(len(cov)) if sacc[i] == 1.0]
                  + [1.0]) if any(s == 1.0 for s in sacc) else 1.0
    # robust: largest coverage with sacc==1.0
    cov_all_correct = max([cov[i] for i in range(len(cov))
                           if sacc[i] == 1.0], default=0.0)

    confs_single = np.array([c for c, _, _, _ in single])
    median_single = float(np.median(confs_single))
    median_oot = float(np.median([c for c, _, _ in oot]))

    # lowest-confidence cases overall (single + oot), with error flags
    allcases = ([(c, lab, not ok) for c, ok, lab, _ in single]
                + [(c, lab + "(oot)", True) for c, lab, _ in oot])
    allcases.sort(key=lambda t: t[0])
    print("\nlowest-confidence cases (conf, label, is_error_or_oot):")
    for c, lab, flag in allcases[:5]:
        print(f"  {c:.3f}  {lab}  {'<-' if flag else ''}", flush=True)

    # ---- CWRU ball vs OR/IR margins ----
    ball_m, orir_m = [], []
    for rid, r in cw.items():
        E = sorted(r["E"], reverse=True)
        m = float(np.log10((E[0] + 1e-12) / (E[1] + 1e-12)))
        (ball_m if r["label"] == 3 else orir_m).append(m)
    cwru_ball_mean = float(np.mean(ball_m)) if ball_m else float("nan")
    cwru_orir_mean = float(np.mean(orir_m)) if orir_m else float("nan")

    print(f"\nsingle-mode pool n={len(single)} raw acc={full_acc:.3f}")
    print(f"V22-1 coverage with 100% selective acc = {cov_all_correct:.3f} "
          f"(>=0.85?) {cov_all_correct >= 0.85}")
    print(f"V22-2 lowest-3 labels: "
          + ", ".join(l for _, l, _ in allcases[:3]))
    print(f"V22-3 median |margin| single={median_single:.2f} "
          f"oot={median_oot:.2f} (oot<single?) {median_oot < median_single}")
    print(f"V22-4 CWRU ball mean margin={cwru_ball_mean:.3f} "
          f"OR/IR mean={cwru_orir_mean:.3f} "
          f"(ball<orir?) {cwru_ball_mean < cwru_orir_mean}")

    out = dict(
        paderborn=pad,
        single_pool=[dict(conf=c, correct=ok, label=l, truth=t)
                     for c, ok, l, t in single],
        out_of_taxonomy=[dict(conf=c, label=l, truth=t) for c, l, t in oot],
        risk_coverage=dict(coverage=cov, selective_acc=sacc),
        cov_all_correct=cov_all_correct, raw_acc=full_acc,
        median_conf_single=median_single, median_conf_oot=median_oot,
        cwru_ball_margin_mean=cwru_ball_mean,
        cwru_orir_margin_mean=cwru_orir_mean)
    with open(os.path.join(RESULTS, "exp22_selective_typing.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp22_selective_typing.json")


if __name__ == "__main__":
    main()
