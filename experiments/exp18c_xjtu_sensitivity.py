"""Exp18c: XJTU-SY threshold-sensitivity audit.

Question: are the run-to-failure results an artifact of the three
pre-registered choices (median+6MAD threshold, persistence 3, run-in =
min(20, n/4) files), and does 11/11 typing depend on the last-20%%
window? Sweep everything:

  threshold grid : k_sigma in {4,5,6,7,8} x persistence in {1,2,3,5}
                   (post-processing of fixed trajectories);
  run-in variants: SHORT  H = min(10, n//8)
                   DEFAULT H = min(20, n//4)
                   LONG   H = min(40, n//3)   (trajectories refit);
  typing windows : last {50, 30, 20, 10}%% of life.

Arms: fused109-self (deployed mechanism) with w1amp-self as reference.

PRE-REGISTERED PREDICTIONS (before run):
  T18c-1: at DEFAULT run-in, >= 18/20 threshold combos keep fused-self
          alarms >= 13/15, and all 20 combos keep false alarms <= 2/15.
  T18c-2: at persistence 3, median lead fraction of fused-self varies
          by < 0.10 across k_sigma in {4..8} (onset is steep, so the
          threshold level barely matters).
  T18c-3: across the three run-in variants at (6, 3), median lead
          fraction varies by < 0.10.
  T18c-4: typing stays 11/11 for last 30%% and 20%%; >= 10/11 at 50%%
          (early-life dilution) and >= 10/11 at 10%% (fewer averages).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import anchors, data_xjtusy, geometry, models  # noqa: E402
from experiments.exp18_xjtusy_leadtime import (  # noqa: E402
    BAND, STAGES, alarm_time, bearing_features)

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
RUNINS = {"short": lambda n: min(10, n // 8),
          "default": lambda n: min(20, n // 4),
          "long": lambda n: min(40, n // 3)}
KS = [4.0, 5.0, 6.0, 7.0, 8.0]
PERSISTS = [1, 2, 3, 5]
FRACS = [0.5, 0.3, 0.2, 0.1]


def robust_threshold(runin, ksig):
    med = float(np.median(runin))
    mad = float(np.median(np.abs(runin - med))) * 1.4826
    mad = max(mad, 0.05 * abs(med), 1e-9)
    return med + ksig * mad


def main():
    B = data_xjtusy.BEARINGS
    feats = {nm: bearing_features(c, nm, nf) for c, nm, nf, _ in B}

    # ---- trajectories per run-in variant -----------------------------
    traj = {rv: {} for rv in RUNINS}
    H_of = {rv: {nm: RUNINS[rv](nf) for _, nm, nf, _ in B} for rv in RUNINS}
    for rv, hfun in RUNINS.items():
        for c_h, nm_h, nf_h, _ in B:
            train = [b for b in B if b[1] != nm_h]
            Xc, Xq, cc = [], [], []
            for c, nm, nf, _ in train:
                ch, q, k = feats[nm]
                h = H_of[rv][nm]
                Xc.append(ch[:h]); Xq.append(q[:h]); cc.extend([c] * h)
            Xtr = np.hstack([np.concatenate(Xc), np.concatenate(Xq)])
            cc = np.asarray(cc)
            ch_h, q_h, k_h = feats[nm_h]
            Xte = np.hstack([ch_h, q_h])
            h = H_of[rv][nm_h]
            sc = geometry.Standardizer().fit(Xtr)
            W = geometry.fit_whitener(sc.transform(Xtr), cc)
            Xw = sc.transform(Xte) @ W
            traj[rv][nm_h] = dict(
                fused=np.linalg.norm(Xw - Xw[:h].mean(0), axis=1),
                w1amp=np.abs(q_h - q_h[:h].mean(0)).mean(1))
        print(f"trajectories ({rv}) done", flush=True)

    # ---- threshold grid at DEFAULT run-in ----------------------------
    out = {"grid": {}, "runin": {}, "typing": {}}
    for arm in ["fused", "w1amp"]:
        for ks in KS:
            for ps in PERSISTS:
                alarms, fas, fracs = 0, 0, []
                for _, nm, nf, _ in B:
                    h = H_of["default"][nm]
                    s = traj["default"][nm][arm]
                    t = alarm_time(s, robust_threshold(s[:h], ks), ps)
                    lead = 0 if t is None else nf - t + 1
                    alarms += int(lead > 0)
                    fas += int(t is not None and t <= h)
                    fracs.append(lead / nf)
                out["grid"][f"{arm}_k{ks}_p{ps}"] = dict(
                    alarms=alarms, fa=fas, medfrac=float(np.median(fracs)))
    g = out["grid"]
    ok_alarm = sum(1 for ks in KS for ps in PERSISTS
                   if g[f"fused_k{ks}_p{ps}"]["alarms"] >= 13)
    max_fa = max(g[f"fused_k{ks}_p{ps}"]["fa"] for ks in KS for ps in PERSISTS)
    fr_p3 = [g[f"fused_k{ks}_p3"]["medfrac"] for ks in KS]
    print(f"T18c-1 combos with alarms>=13: {ok_alarm}/20; max FA {max_fa}/15")
    print(f"T18c-2 medfrac across k (p=3): "
          + " ".join(f"{x:.3f}" for x in fr_p3)
          + f"  range {max(fr_p3)-min(fr_p3):.3f}")

    # ---- run-in variants at (6, 3) ------------------------------------
    for rv in RUNINS:
        fracs, alarms, fas = [], 0, 0
        for _, nm, nf, _ in B:
            h = H_of[rv][nm]
            s = traj[rv][nm]["fused"]
            t = alarm_time(s, robust_threshold(s[:h], 6.0), 3)
            lead = 0 if t is None else nf - t + 1
            alarms += int(lead > 0)
            fas += int(t is not None and t <= h)
            fracs.append(lead / nf)
        out["runin"][rv] = dict(alarms=alarms, fa=fas,
                                medfrac=float(np.median(fracs)))
        print(f"run-in {rv:<8} alarms {alarms}/15 FA {fas} "
              f"medfrac {np.median(fracs):.3f}", flush=True)

    # ---- typing window sweep ------------------------------------------
    for frac in FRACS:
        ok, n_single = 0, 0
        margins = {}
        for c, nm, nf, flt in B:
            Y = data_xjtusy.load_bearing(c, nm, nf)
            last = Y[int(np.ceil((1 - frac) * nf)):]
            env = models._envelope(last, BAND, data_xjtusy.FS, STAGES)
            env = env - env.mean(axis=1, keepdims=True)
            S = np.abs(np.fft.rfft(env, axis=1)) ** 2
            fs_env = data_xjtusy.FS / np.prod(STAGES)
            og = (np.fft.rfftfreq(env.shape[1], 1.0 / fs_env)
                  / data_xjtusy.CONDS[c][1])
            Sm = S.mean(0, keepdims=True)
            eo = anchors.anchor_energy(og, Sm, data_xjtusy.BPFO, 3, False)
            ei = anchors.anchor_energy(og, Sm, data_xjtusy.BPFI, 3, True)
            margin = float(np.log10((ei[0] + 1e-12) / (eo[0] + 1e-12)))
            margins[nm] = margin
            if flt in ("OR", "IR"):
                n_single += 1
                ok += int(("IR" if margin > 0 else "OR") == flt)
        out["typing"][frac] = dict(correct=ok, total=n_single,
                                   margins=margins)
        print(f"typing last {int(frac*100)}%: {ok}/{n_single}", flush=True)

    with open(os.path.join(RESULTS, "exp18c_sensitivity.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp18c_sensitivity.json")


if __name__ == "__main__":
    main()
