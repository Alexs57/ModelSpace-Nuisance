"""Exp10: second testbed - CWRU (12 kHz drive-end, 4 loads, EDM damage).

Role in the paper: CWRU has ONE physical machine -> no unit nuisance, so it
isolates the condition-orbit half of the mechanism; artificial EDM damage
with three fault locations (outer @6:00, inner, ball) extends zero-label
typing to a 3-class anchor problem (ball: 2xBSF harmonics with paired
cage-frequency FTF sidebands).

Protocol (single unit, stated honestly): healthy = 4 normal records, first
60% of each record trains the geometry, last 40% is healthy eval
(time-disjoint); all fault windows are eval. Typing is per-record on the
full-record order-domain envelope spectrum (manifest measured rpm).

Pre-registered predictions (2026-06-10, before run):
  C1 detection AUROC >= ~0.99 overall (EDM damage is loud; condition
     variation mild: 1730-1797 rpm).
  C2 transversality: inside_frac < 0.5 for every fault class; condition
     NMI of the nn residual low (< 0.15).
  C3 per-record typing (12 records per class): OR 12/12, IR >= 11/12,
     Ball <= 8/12 - CWRU ball faults are documented (Smith & Randall 2015
     benchmark study) to often LACK clear BSF signatures; if the anchor
     framework is honest, it should fail exactly there.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import anchors, data_cwru, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
WIN = 4096
BAND = (1000.0, 5500.0)
STAGES = (2, 2)
O_MAX, DO = 16.0, 0.005
TOL_REL, TOL_MIN = 0.025, 0.10


def windows_from(rec, train_frac=0.6):
    y = rec["y"]
    n = (y.size // WIN) * WIN
    W = y[:n].reshape(-1, WIN)
    if rec["label"] == 0:
        k = int(round(W.shape[0] * train_frac))
        return W[:k], W[k:]
    return None, W


def main():
    t0 = time.time()
    recs = data_cwru.load_records()
    Ytr, Yev, lab, load = [], [], [], []
    for r in recs:
        tr, ev = windows_from(r)
        if tr is not None:
            Ytr.append(tr)
        Yev.append(ev)
        lab += [r["label"]] * ev.shape[0]
        load += [r["load"]] * ev.shape[0]
    n_tr_per = [t.shape[0] for t in Ytr]
    tr_load = np.concatenate([[recs_i["load"]] * t.shape[0]
                              for recs_i, t in zip([r for r in recs
                                                    if r["label"] == 0], Ytr)])
    Ytr = np.concatenate(Ytr)
    Yev = np.concatenate(Yev)
    lab, load = np.asarray(lab), np.asarray(load)
    print(f"train {Ytr.shape}, eval {Yev.shape} ({time.time() - t0:.0f}s)")

    # charts (same pipeline, CWRU sampling/band)
    Y = np.concatenate([Ytr, Yev])
    A_c, S_c = models.ar_features(Y, p=24)
    A_e, S_e = models.envelope_features(Y, stages=STAGES, band=BAND, fs=12000)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    ntr = Ytr.shape[0]
    tr = np.zeros(Y.shape[0], bool)
    tr[:ntr] = True
    cond = np.concatenate([tr_load, load])

    sc = geometry.Standardizer().fit(fused[tr])
    Xs = sc.transform(fused)
    Xw = Xs @ geometry.fit_whitener(Xs[tr], cond[tr])
    cents = geometry.healthy_centroids(Xw[tr], cond[tr])
    R = geometry.nearest_centroid_center(Xw, cents)
    s = np.linalg.norm(R[~tr], axis=1)

    auroc = roc_auc_score((lab != 0).astype(int), s)
    per_class = {c: float(roc_auc_score(
        (lab[(lab == 0) | (lab == c)] != 0).astype(int),
        s[(lab == 0) | (lab == c)])) for c in (1, 2, 3)}
    km = KMeans(4, n_init=10, random_state=0).fit_predict(R[~tr])
    c_nmi = float(normalized_mutual_info_score(load, km))
    diags = geometry.displacement_diagnostics(
        Xw[~tr], lab, load,
        geometry.condition_subspace(Xw[tr], cond[tr]), cents)
    print(f"\ndetection AUROC overall={auroc:.3f} "
          + " ".join(f"class{c}={v:.3f}" for c, v in per_class.items()))
    print(f"condition NMI of nn residual: {c_nmi:.3f}")
    for f, dd in diags.items():
        print(f"  class{f}: inside_frac={dd['inside_frac']:.3f} "
              f"dir_cons={dd['dir_consistency']:.3f} norm={dd['norm']:.1f}")

    # --- per-record 3-class typing on full-record order spectra ---
    og = np.arange(DO, O_MAX, DO)
    correct = {1: 0, 2: 0, 3: 0}
    rows = {}
    for r in recs:
        if r["label"] == 0:
            continue
        env = models._envelope(r["y"][None, :], BAND, 12000, STAGES)[0]
        env -= env.mean()
        spec = np.abs(np.fft.rfft(env)) ** 2
        freqs = np.fft.rfftfreq(env.size, np.prod(STAGES) / 12000.0)
        S = np.interp(og * (r["rpm"] / 60.0), freqs, spec)[None]
        e_o = anchors.anchor_energy(og, S, data_cwru.BPFO,
                                    tol_rel=TOL_REL, tol_min=TOL_MIN)[0]
        e_i = anchors.anchor_energy(og, S, data_cwru.BPFI, pair_sidebands=True,
                                    tol_rel=TOL_REL, tol_min=TOL_MIN)[0]
        e_b = anchors.anchor_energy(og, S, data_cwru.BSF2, pair_sidebands=True,
                                    tol_rel=TOL_REL, tol_min=TOL_MIN,
                                    sideband_offset=data_cwru.FTF)[0]
        pred = int(np.argmax([e_o, e_i, e_b])) + 1
        ok = pred == r["label"]
        correct[r["label"]] += ok
        rows[f"{r['id']}"] = dict(label=r["label"], size=r["size"],
                                  load=r["load"], pred=pred, ok=bool(ok),
                                  E=[float(e_o), float(e_i), float(e_b)])
        names = {1: "OR", 2: "IR", 3: "B"}
        print(f"  rec {r['id']} ({names[r['label']]}{r['size']} L{r['load']}): "
              f"pred={names[pred]} {'OK' if ok else 'X'}")
    print(f"typing per-record: OR {correct[1]}/12, IR {correct[2]}/12, "
          f"Ball {correct[3]}/12")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp10_cwru.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(auroc_overall=float(auroc), auroc_per_class=per_class,
                       c_nmi=c_nmi,
                       transversality={str(k): v for k, v in diags.items()},
                       typing_correct={str(k): v for k, v in correct.items()},
                       records=rows), fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
