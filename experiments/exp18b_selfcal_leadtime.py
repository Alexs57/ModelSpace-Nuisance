"""Exp18b: per-unit calibration - the fix Prop A.7 PRESCRIBES.

exp18's ensemble-calibrated geometry failed to alarm (2/15 lead wins,
most bearings never alarmed) while raw quantile distance alarmed 14/15.
Diagnosis: with 3-4 training bearings per condition, the held-out unit's
offset explodes in whitened coordinates (directions unseen by the
covariance) and dominates the score, while degradation moves along
amplitude - the direction between-unit variation occupies and whitening
suppresses. This is exactly the regime Prop A.7 declares unidentifiable
from population data alone... and Remark A.2 names the cure: per-unit
calibration data. Run-to-failure monitoring HAS it - the new bearing's
own run-in.

Self-calibrated protocol (all arms identical):
  - deployed geometry (standardize + whiten(cond) via LW) from the 14
    training bearings' run-in windows, as exp18;
  - SELF-CENTER: score s_t = ||W(theta_t - mu_own)||, mu_own = mean of
    the bearing's own run-in in whitened coordinates (delta_u cancels;
    with one condition per bearing the orbit collapses to a point, so
    this dataset probes the METRIC, not the orbit);
  - self-threshold: tau = median + 6 * 1.4826 * MAD of own run-in
    scores (MAD floored at 5% of median), persistence 3;
  - arms: fused109-self, chart45-self, q64-self, w1amp-self (L1 to own
    run-in mean quantiles), kurt-self (classic FPT feature, same rule).

PRE-REGISTERED PREDICTIONS (before run):
  O18b-1: fused109-self alarms on >= 14/15 bearings (failure is a 10x
          amplitude event; with the offset cancelled it must fire).
  O18b-2: fused109-self lead >= w1amp-self lead on >= 9/15 bearings.
  O18b-3: fused109-self lead >= kurt-self lead on >= 10/15 (kurtosis is
          impulse-specific and misses wear-type degradation).
  O18b-4: median lead fraction of fused109-self >= 0.10.
  O18b-5 (mechanism diagnostic for exp18's failure): for >= 10/15
          bearings, the bearing's own run-in MEDIAN score under the
          exp18 (orbit-centered) statistic exceeds 50% of the exp18
          nested-99% threshold - i.e., the unit offset, not
          degradation, set the scale that buried the alarms.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_xjtusy, geometry  # noqa: E402
from experiments.exp18_xjtusy_leadtime import (  # noqa: E402
    FEAT_CACHE, alarm_time, bearing_features)

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
PERSIST = 3
KSIG = 6.0


def robust_threshold(runin):
    med = float(np.median(runin))
    mad = float(np.median(np.abs(runin - med))) * 1.4826
    mad = max(mad, 0.05 * abs(med), 1e-9)
    return med + KSIG * mad


def main():
    B = data_xjtusy.BEARINGS
    feats = {nm: bearing_features(c, nm, nf) for c, nm, nf, _ in B}
    H = {nm: min(20, nf // 4) for c, nm, nf, _ in B}

    with open(os.path.join(RESULTS, "exp18_xjtusy.json"), encoding="utf-8") as fh:
        exp18 = json.load(fh)

    arms = ["fused109", "chart45", "q64geo", "w1amp", "kurt"]
    out = {a: {} for a in arms}
    diag_ratio = {}
    for c_h, nm_h, nf_h, flt_h in B:
        train = [b for b in B if b[1] != nm_h]
        Xc, Xq, cc = [], [], []
        for c, nm, nf, _ in train:
            ch, q, k = feats[nm]
            h = H[nm]
            Xc.append(ch[:h]); Xq.append(q[:h]); cc.extend([c] * h)
        Xc, Xq, cc = np.concatenate(Xc), np.concatenate(Xq), np.asarray(cc)
        ch_h, q_h, k_h = feats[nm_h]
        h = H[nm_h]

        def self_scores(Xtr, Xte):
            sc = geometry.Standardizer().fit(Xtr)
            W = geometry.fit_whitener(sc.transform(Xtr), cc)
            Xw = sc.transform(Xte) @ W
            mu = Xw[:h].mean(0)
            return np.linalg.norm(Xw - mu, axis=1)

        traj = {
            "fused109": self_scores(np.hstack([Xc, Xq]),
                                    np.hstack([ch_h, q_h])),
            "chart45": self_scores(Xc, ch_h),
            "q64geo": self_scores(Xq, q_h),
            "w1amp": np.abs(q_h - q_h[:h].mean(0)).mean(1),
            "kurt": np.abs((k_h - k_h[:h].mean()) / (k_h[:h].std() + 1e-9)),
        }

        # O18b-5 diagnostic: orbit-centered (exp18) runin score vs nested thr
        sc = geometry.Standardizer().fit(np.hstack([Xc, Xq]))
        W = geometry.fit_whitener(sc.transform(np.hstack([Xc, Xq])), cc)
        cents = geometry.healthy_centroids(
            sc.transform(np.hstack([Xc, Xq])) @ W, cc)
        s18 = np.linalg.norm(geometry.nearest_centroid_center(
            sc.transform(np.hstack([ch_h, q_h])) @ W, cents)[:h], axis=1)
        thr18 = exp18["lead"]["fused109"][nm_h]["thr"]
        diag_ratio[nm_h] = float(np.median(s18) / thr18)

        line = f"{nm_h:<11} n={nf_h:<5}"
        for a in arms:
            thr = robust_threshold(traj[a][:h])
            t = alarm_time(traj[a], thr, PERSIST)
            fa = bool(t is not None and t <= h)
            lead = 0 if t is None else nf_h - t + 1
            out[a][nm_h] = dict(thr=float(thr), alarm=t, lead=int(lead),
                                false_alarm=fa, n=nf_h)
            line += f"  {a}:t={t if t else '-':>5} L={lead:<5}"
        print(line, flush=True)

    print("\n--- self-calibrated lead-time summary (minutes) ---")
    for a in arms:
        leads = np.array([out[a][nm]["lead"] for _, nm, _, _ in B])
        fas = sum(out[a][nm]["false_alarm"] for _, nm, _, _ in B)
        frac = np.array([out[a][nm]["lead"] / out[a][nm]["n"]
                         for _, nm, _, _ in B])
        alarmed = (leads > 0).sum()
        print(f"{a:<9} alarms {alarmed}/15  median lead {np.median(leads):6.0f}"
              f"  median frac {np.median(frac):.3f}  FA {fas}/15")
    lf = np.array([out["fused109"][nm]["lead"] for _, nm, _, _ in B])
    lw = np.array([out["w1amp"][nm]["lead"] for _, nm, _, _ in B])
    lk = np.array([out["kurt"][nm]["lead"] for _, nm, _, _ in B])
    print(f"O18b-1 fused alarms: {(lf > 0).sum()}/15")
    print(f"O18b-2 fused>=w1amp: {(lf >= lw).sum()}/15")
    print(f"O18b-3 fused>=kurt : {(lf >= lk).sum()}/15")
    print(f"O18b-4 median lead frac fused: "
          f"{np.median(lf / np.array([nf for _, _, nf, _ in B])):.3f}")
    r = np.array([diag_ratio[nm] for _, nm, _, _ in B])
    print(f"O18b-5 runin-median/nested-thr > 0.5: {(r > 0.5).sum()}/15 "
          f"(median ratio {np.median(r):.2f})")

    with open(os.path.join(RESULTS, "exp18b_selfcal.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(lead=out, diag_ratio=diag_ratio), fh, indent=2)
    print("saved -> exp18b_selfcal.json")


if __name__ == "__main__":
    main()
