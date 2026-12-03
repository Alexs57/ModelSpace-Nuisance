"""Exp18: XJTU-SY run-to-failure - the INCIPIENT-DAMAGE axis.

exp17 taught us that additive sensor noise is amplitude statistics' home
turf and is NOT the weak-fault axis the geometry targets: incipient
damage shrinks the signature under a fixed noise floor. This dataset
provides that axis naturally: 15 bearings run to failure (3 conditions x
5 bearings, 1.28 s @ 25.6 kHz once per minute, lifetimes 42-2538 min).
Question: does the orbit geometry raise the alarm EARLIER than amplitude
statistics at the same false-alarm discipline?

Protocol (leakage-free at the bearing level):
  - assumed-healthy run-in per bearing: first H_b = min(20, n/4) files.
  - LOO over 15 bearings: geometry (standardize + whiten(cond, LW) +
    3 condition centroids + nearest-centroid residual norm) fit on the
    14 training bearings' run-in windows (2 x 16384 per file).
  - threshold: nested leave-one-training-bearing 99% quantile of
    held-out run-in scores; alarm = first file with 3 consecutive
    exceedances; per-file score = mean of its 2 windows.
  - arms (identical rule): fused109 (chart45 + 64 quantiles @12.8k),
    chart45, q64geo, w1amp (L1 quantile distance, per-cond), kurtosis
    (the field's classic first-predicting-time feature).
  - metrics: alarm time t_a (min), lead time = n - t_a + 1, false alarm
    = alarm inside the run-in; plus zero-label typing on the last 20%
    files via order-domain anchors (BPFO 3.083 / BPFI 4.917, paired
    +-1-order sidebands for BPFI) for the 11 single-mode bearings.
Known risks, stated up front: the run-in-healthy assumption is weakest
for short-lived bearings (2_4 lived 42 min); only 4-5 bearings per
condition feed the whitener (exp16's between-unit tail caveat applies);
the orbit has just 3 centroids.

PRE-REGISTERED PREDICTIONS (before run):
  N18-1: fused109 lead time >= w1amp lead time on >= 9/15 bearings.
  N18-2: fused109 false alarms <= 1/15 at 99% + persistence 3.
  N18-3: fused109 alarm precedes the final 10% of life on >= 10/15.
  N18-4: anchor typing correct on >= 8/11 single-mode bearings.
  N18-5: kurtosis trails fused109 in median lead fraction.
"""
import json
import os
import sys

import numpy as np
from scipy.signal import decimate
from scipy.stats import kurtosis

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import anchors, data_xjtusy, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 10000.0)        # 25.6 kHz Nyquist is 12.8 k; keep 2 k floor
STAGES = (4, 2)                 # envelope rate 3.2 kHz (Paderborn: 2 kHz)
QS = np.linspace(0.01, 0.99, 64)
PERSIST = 3
ALPHA_Q = 0.99
FEAT_CACHE = os.path.join(os.path.dirname(data_xjtusy.CACHE), "cache_feat")


def bearing_features(cond, name, n_files):
    os.makedirs(FEAT_CACHE, exist_ok=True)
    cpath = os.path.join(FEAT_CACHE, f"{name}_v1.npz")
    if os.path.exists(cpath):
        z = np.load(cpath)
        return z["chart"], z["q"], z["kurt"]
    Y = data_xjtusy.load_bearing(cond, name, n_files)
    W = np.concatenate([Y[:, :16384], Y[:, 16384:]], axis=0)  # 2n windows
    A_c, S_c = models.ar_features(W, p=24)
    A_e, S_e = models.envelope_features(W, stages=STAGES, p=16, band=BAND,
                                        fs=data_xjtusy.FS)
    chart = np.hstack([A_c, S_c, A_e, S_e]).astype(np.float32)
    chart = 0.5 * (chart[:n_files] + chart[n_files:])     # per-file average
    Y128 = decimate(Y.astype(np.float64), 2, ftype="fir", axis=1)
    q = np.quantile(Y128, QS, axis=1).T.astype(np.float32)
    k = kurtosis(Y, axis=1).astype(np.float32)
    np.savez(cpath, chart=chart, q=q, kurt=k)
    return chart, q, k


def geo_scorer(Xtr, ctr):
    sc = geometry.Standardizer().fit(Xtr)
    W = geometry.fit_whitener(sc.transform(Xtr), ctr)
    cents = geometry.healthy_centroids(sc.transform(Xtr) @ W, ctr)
    def score(X):
        Xw = sc.transform(X) @ W
        return np.linalg.norm(geometry.nearest_centroid_center(Xw, cents),
                              axis=1)
    return score


def ref_scorer_w1(Qtr, ctr):
    refs = {g: Qtr[ctr == g].mean(0) for g in set(ctr)}
    def score(Q, c):
        return np.abs(Q - refs[c]).mean(1)
    return score


def alarm_time(s, thr, persist=PERSIST):
    above = s > thr
    run = 0
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        if run >= persist:
            return i - persist + 2          # 1-based file index of onset
    return None


def main():
    B = data_xjtusy.BEARINGS
    feats = {}
    for c, nm, nf, flt in B:
        feats[nm] = bearing_features(c, nm, nf)
        print(f"features {nm} done", flush=True)
    H = {nm: min(20, nf // 4) for c, nm, nf, flt in B}

    arms = ["fused109", "chart45", "q64geo", "w1amp", "kurt"]
    out = {a: {} for a in arms}
    for c_h, nm_h, nf_h, flt_h in B:
        train = [b for b in B if b[1] != nm_h]

        def healthy_block(bears, exclude=None):
            Xc, Xq, Xk, cc = [], [], [], []
            for c, nm, nf, _ in bears:
                if exclude and nm == exclude:
                    continue
                ch, q, k = feats[nm]
                h = H[nm]
                Xc.append(ch[:h]); Xq.append(q[:h]); Xk.append(k[:h])
                cc.extend([c] * h)
            return (np.concatenate(Xc), np.concatenate(Xq),
                    np.concatenate(Xk), np.asarray(cc))

        Xc, Xq, Xk, cc = healthy_block(train)
        fused_tr = np.hstack([Xc, Xq])
        scorers = {
            "fused109": geo_scorer(fused_tr, cc),
            "chart45": geo_scorer(Xc, cc),
            "q64geo": geo_scorer(Xq, cc),
        }
        w1 = ref_scorer_w1(Xq, cc)
        kref = {g: (Xk[cc == g].mean(), Xk[cc == g].std() + 1e-9)
                for g in set(cc)}

        ch_h, q_h, k_h = feats[nm_h]
        traj = {
            "fused109": scorers["fused109"](np.hstack([ch_h, q_h])),
            "chart45": scorers["chart45"](ch_h),
            "q64geo": scorers["q64geo"](q_h),
            "w1amp": w1(q_h, c_h),
            "kurt": (k_h - kref[c_h][0]) / kref[c_h][1],
        }

        # nested thresholds: hold each training bearing out, score its run-in
        nest = {a: [] for a in arms}
        for c2, nm2, nf2, _ in train:
            Xc2, Xq2, Xk2, cc2 = healthy_block(train, exclude=nm2)
            f2 = {
                "fused109": geo_scorer(np.hstack([Xc2, Xq2]), cc2),
                "chart45": geo_scorer(Xc2, cc2),
                "q64geo": geo_scorer(Xq2, cc2),
            }
            w12 = ref_scorer_w1(Xq2, cc2)
            kref2 = {g: (Xk2[cc2 == g].mean(), Xk2[cc2 == g].std() + 1e-9)
                     for g in set(cc2)}
            ch2, q2, k2 = feats[nm2]
            h2 = H[nm2]
            nest["fused109"].append(f2["fused109"](
                np.hstack([ch2[:h2], q2[:h2]])))
            nest["chart45"].append(f2["chart45"](ch2[:h2]))
            nest["q64geo"].append(f2["q64geo"](q2[:h2]))
            nest["w1amp"].append(w12(q2[:h2], c2))
            nest["kurt"].append((k2[:h2] - kref2[c2][0]) / kref2[c2][1])

        line = f"{nm_h:<11} n={nf_h:<5}"
        for a in arms:
            thr = float(np.quantile(np.concatenate(nest[a]), ALPHA_Q))
            t = alarm_time(traj[a], thr)
            fa = bool(t is not None and t <= H[nm_h])
            lead = 0 if t is None else nf_h - t + 1
            out[a][nm_h] = dict(thr=thr, alarm=t, lead=int(lead),
                                false_alarm=fa, n=nf_h)
            line += f"  {a}:t={t if t else '-':>5} L={lead:<5}"
        print(line, flush=True)

    # ---- summary vs predictions ----
    print("\n--- lead-time summary (minutes) ---")
    for a in arms:
        leads = np.array([out[a][nm]["lead"] for _, nm, _, _ in B])
        fas = sum(out[a][nm]["false_alarm"] for _, nm, _, _ in B)
        frac = np.array([out[a][nm]["lead"] / out[a][nm]["n"]
                         for _, nm, _, _ in B])
        print(f"{a:<9} median lead {np.median(leads):6.0f}  "
              f"median frac {np.median(frac):.3f}  false alarms {fas}/15")
    lf = np.array([out["fused109"][nm]["lead"] for _, nm, _, _ in B])
    lw = np.array([out["w1amp"][nm]["lead"] for _, nm, _, _ in B])
    print(f"N18-1 fused>=w1amp: {(lf >= lw).sum()}/15")
    tail10 = np.array([out['fused109'][nm]['lead'] >= 0.1 * out['fused109'][nm]['n']
                       for _, nm, _, _ in B])
    print(f"N18-3 alarm before final 10%: {tail10.sum()}/15")

    # ---- typing on last 20% of files ----
    print("\n--- zero-label typing (last 20% files, order anchors) ---")
    typing = {}
    for c, nm, nf, flt in B:
        Y = data_xjtusy.load_bearing(c, nm, nf)
        last = Y[int(np.ceil(0.8 * nf)):]
        env = models._envelope(last, BAND, data_xjtusy.FS, STAGES)
        env = env - env.mean(axis=1, keepdims=True)
        S = np.abs(np.fft.rfft(env, axis=1)) ** 2
        fs_env = data_xjtusy.FS / np.prod(STAGES)
        og = np.fft.rfftfreq(env.shape[1], 1.0 / fs_env) / data_xjtusy.CONDS[c][1]
        Sm = S.mean(0, keepdims=True)
        eo = anchors.anchor_energy(og, Sm, data_xjtusy.BPFO, 3, False)
        ei = anchors.anchor_energy(og, Sm, data_xjtusy.BPFI, 3, True)
        margin = float(np.log10((ei[0] + 1e-12) / (eo[0] + 1e-12)))
        pred = "IR" if margin > 0 else "OR"
        ok = (pred == flt) if flt in ("OR", "IR") else None
        typing[nm] = dict(margin=margin, pred=pred, truth=flt, correct=ok)
        print(f"{nm:<11} truth={flt:<6} pred={pred} margin={margin:+.2f}"
              f" {'OK' if ok else ('WRONG' if ok is False else '(excluded)')}",
              flush=True)
    okn = sum(1 for v in typing.values() if v["correct"])
    print(f"N18-4 single-mode typing: {okn}/11")

    with open(os.path.join(RESULTS, "exp18_xjtusy.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(lead=out, typing=typing), fh, indent=2)
    print("saved -> exp18_xjtusy.json")


if __name__ == "__main__":
    main()
