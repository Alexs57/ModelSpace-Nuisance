"""Exp05: full-record (4 s) order-domain typing - the IR weak-line lever.

exp04b localized the remaining typing errors to weak-margin IR units
(KI14/KI16/KI17, |log-ratio| <= 0.16). Identified cause: 0.256 s windows hold
only ~3.8 revolutions at 900 rpm -> broad noisy lines. Full 4 s records give
60-100 revolutions -> ~16x sharper order resolution (0.01-0.017 orders),
letting tolerances shrink (less background swallowed into anchors).

Pre-registered predictions (2026-06-10, before run):
  J1 per-bearing typing (mean full-record order spectrum, all 20 files x 4
     conditions) >= 10/11.
  J2 any residual error stays among {KI14, KI16, KI17}; OR stays 5/5.
  J3 per-file majority vote within ~1 bearing of the mean-spectrum decision.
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


def file_order_spectrum(path, og):
    ch = data_paderborn._channels(path)
    vib = ch["vibration_1"].astype(np.float64)
    rpm = float(ch["speed"].mean())
    env = models._envelope(vib[None, :], BAND, 64000, (8, 4))[0]
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(env.size, np.prod((8, 4)) / 64000.0)
    return np.interp(og * (rpm / 60.0), freqs, spec)


def main():
    og = np.arange(DO, O_MAX, DO)
    bearings = ([(c, 1) for c in data_paderborn.REAL_OR]
                + [(c, 2) for c in data_paderborn.REAL_IR])
    t0 = time.time()
    rows, correct, vote_correct = {}, 0, 0
    for code, truth in bearings:
        specs, votes = [], []
        for cname in data_paderborn.CONDS:
            for idx in range(1, N_FILES + 1):
                p = os.path.join(data_paderborn.ROOT, code,
                                 f"{cname}_{code}_{idx}.mat")
                s = file_order_spectrum(p, og)
                specs.append(s)
                eo, ei = anchors.type_score(og, s[None], tol_rel=TOL_REL,
                                            tol_min=TOL_MIN)
                votes.append(2 if ei[0] > eo[0] else 1)
        Sb = np.mean(specs, axis=0, keepdims=True)
        eo, ei = anchors.type_score(og, Sb, tol_rel=TOL_REL, tol_min=TOL_MIN)
        pred = 2 if ei[0] > eo[0] else 1
        vote = 2 if np.mean(np.asarray(votes) == 2) > 0.5 else 1
        lr = float(np.log10((ei[0] + 1e-12) / (eo[0] + 1e-12)))
        ok, vok = pred == truth, vote == truth
        correct += ok
        vote_correct += vok
        frac_ir = float(np.mean(np.asarray(votes) == 2))
        rows[code] = dict(truth=truth, pred=pred, vote=vote, log_ratio=lr,
                          frac_files_ir=frac_ir, ok=bool(ok))
        print(f"{code}: truth={'OR' if truth == 1 else 'IR'} "
              f"mean-spec={'OR' if pred == 1 else 'IR'} ({lr:+.2f}) "
              f"file-vote={'OR' if vote == 1 else 'IR'} (IR-frac {frac_ir:.2f}) "
              f"{'OK' if ok else 'X'}   [{time.time() - t0:.0f}s]")
    print(f"\nper-bearing (mean spectrum): {correct}/11   (exp04b short-window: 8/11)")
    print(f"per-bearing (file majority) : {vote_correct}/11")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp05_longwindow_typing.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(bearing=rows, acc_meanspec=f"{correct}/11",
                       acc_vote=f"{vote_correct}/11"), fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
