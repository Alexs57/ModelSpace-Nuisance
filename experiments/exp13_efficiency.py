"""Exp13: beyond accuracy - data hunger, compute cost, and state size.

Sweeps training windows per (unit, condition) cell, m in {5,10,20,40,80}
(train sizes 100..1600), under the same LOO protocol, for the top methods of
each family: ours, W1-amplitude, Chronos+kNN (per-cond), official SLAD,
Deep SVDD (our oracle config). Also measures wall-clock fit time, per-window
inference time, and persistent state size on one CPU machine.

Pre-registered predictions (2026-06-10, before run):
  H13-1 ours at m=10 (200 windows) within 0.01 of full; at m=5 within 0.03.
  H13-2 Deep SVDD and SLAD drop >= 0.05 at m=10 vs their full-data score.
  H13-3 Chronos+kNN degrades least among learned baselines (zero-shot
        embeddings; kNN needs few references): within 0.02 at m=10.
  H13-4 fit time: ours < 5 s/rotation; >= 100x faster than SLAD/SVDD.
        Inference: ours >= 5x faster per window than Chronos embedding.
  H13-5 at m=10 the ranking keeps ours on top.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, geometry, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)
MS = [5, 10, 20, 40, 80]
torch.set_num_threads(os.cpu_count() or 8)


def main():
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    n = ds["Y"].shape[0]

    # --- our chart, once; also per-window chart cost ---
    t0 = time.time()
    A_c, S_c = models.ar_features(ds["Y"], p=24)
    A_e, S_e = models.envelope_features(ds["Y"], band=BAND)
    fused = np.hstack([A_c, S_c, A_e, S_e])
    chart_ms = (time.time() - t0) / n * 1000
    print(f"chart: {chart_ms:.2f} ms/window", flush=True)

    QUANT = np.quantile(decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                                 axis=1), np.linspace(0.01, 0.99, 64),
                        axis=1).T.astype(np.float32)

    Y16k = decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                    axis=1).astype(np.float32)
    SPEC = np.empty((n, 256), np.float32)
    for i in range(0, n, 512):
        sp = np.abs(np.fft.rfft(Y16k[i:i + 512].astype(np.float64),
                                axis=1))**2
        SPEC[i:i + 512] = np.log(np.stack(
            [b.mean(1) for b in np.array_split(sp[:, 1:], 256, axis=1)],
            axis=1) + 1e-12)

    # --- Chronos embeddings, once (cache) ---
    emb_path = os.path.join(RESULTS, "chronos_emb.npy")
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small",
                                           device_map="cpu",
                                           torch_dtype=torch.float32)
    if os.path.exists(emb_path):
        E = np.load(emb_path)
        chronos_ms = float("nan")
    else:
        Y512 = decimate(Y16k.astype(np.float64), 8, ftype="fir",
                        axis=1).astype(np.float32)
        t0 = time.time()
        embs = []
        for i in range(0, n, 64):
            with torch.no_grad():
                e, _ = pipe.embed(torch.from_numpy(Y512[i:i + 64]))
            embs.append(e.mean(1).float().numpy())
        E = np.concatenate(embs)
        chronos_ms = (time.time() - t0) / n * 1000
        np.save(emb_path, E)
    print(f"chronos embed: {chronos_ms:.1f} ms/window", flush=True)

    from deepod.models.tabular import SLAD

    def subsample(tr_mask, m, seed):
        idx = []
        for u in set(unit[tr_mask]):
            for c in range(4):
                cell = np.flatnonzero(tr_mask & (unit == u) & (cond == c))
                idx.extend(cell[:m])
        return np.asarray(idx)

    def fit_ours(idx):
        sc = geometry.Standardizer().fit(fused[idx])
        Xs = sc.transform(fused)
        W = geometry.fit_whitener(Xs[idx], cond[idx])
        Xw = Xs @ W
        cents = geometry.healthy_centroids(Xw[idx], cond[idx])
        return lambda rows: np.linalg.norm(
            geometry.nearest_centroid_center(Xw[rows], cents), axis=1)

    def fit_w1(idx):
        refs = {g: QUANT[idx][cond[idx] == g].mean(0) for g in range(4)}
        def score(rows):
            s = np.empty(rows.size)
            for g in range(4):
                m_ = cond[rows] == g
                s[m_] = np.abs(QUANT[rows][m_] - refs[g]).mean(1)
            return s
        return score

    def fit_chronos(idx):
        nns = {g: NearestNeighbors(n_neighbors=5).fit(E[idx][cond[idx] == g])
               for g in range(4)}
        def score(rows):
            s = np.empty(rows.size)
            for g in range(4):
                m_ = cond[rows] == g
                if m_.any():
                    d, _ = nns[g].kneighbors(E[rows][m_])
                    s[m_] = d.mean(1)
            return s
        return score

    def fit_slad(idx):
        mu, sd = SPEC[idx].mean(0), SPEC[idx].std(0) + 1e-8
        clf = SLAD(device="cpu", verbose=0, random_state=42)
        clf.fit((SPEC[idx] - mu) / sd)
        return lambda rows: clf.decision_function((SPEC[rows] - mu) / sd)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib.util
    spec_ = importlib.util.spec_from_file_location(
        "exp11", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "exp11_fair_deep_baselines.py"))
    exp11 = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(exp11)

    def fit_svdd(idx):
        X = Y16k[idx]
        sd = X.std()
        score = exp11.train_svdd(X / sd, 4096, 16, 3e-4, 40, seed=0)
        return lambda rows: score(Y16k[rows] / sd)

    METHODS = dict(ours=fit_ours, w1amp=fit_w1, chronos=fit_chronos,
                   slad=fit_slad, svdd=fit_svdd)
    out = {k: {} for k in METHODS}
    fit_secs = {k: [] for k in METHODS}
    for m in MS:
        for name, fitter in METHODS.items():
            aurocs = []
            for h in healthy_ids:
                tr = (fault == 0) & (unit != h)
                evm = np.flatnonzero((unit == h) | (fault != 0))
                idx = subsample(tr, m, seed=h)
                t0 = time.time()
                score = fitter(idx)
                if m == 80:
                    fit_secs[name].append(time.time() - t0)
                s = score(evm)
                aurocs.append(roc_auc_score(
                    (fault[evm] != 0).astype(int), s))
            out[name][m] = dict(mean=float(np.mean(aurocs)),
                                sd=float(np.std(aurocs)))
            print(f"m={m:>2} {name:<8}: {out[name][m]['mean']:.3f}"
                  f"+-{out[name][m]['sd']:.3f}", flush=True)

    # --- inference timing (per window, scoring only; chart/embed separate) ---
    rows = np.arange(256)
    timing = dict(chart_ms_per_window=float(chart_ms),
                  chronos_embed_ms_per_window=float(chronos_ms))
    for name, fitter in METHODS.items():
        tr = (fault == 0) & (unit != healthy_ids[0])
        score = fitter(subsample(tr, 80, seed=0))
        t0 = time.time()
        for _ in range(5):
            score(rows)
        timing[f"{name}_score_ms_per_window"] = \
            (time.time() - t0) / (5 * rows.size) * 1000
    timing["fit_seconds_at_m80"] = {k: float(np.mean(v))
                                    for k, v in fit_secs.items()}
    print(json.dumps(timing, indent=2), flush=True)

    path = os.path.join(RESULTS, "exp13_efficiency.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(curves=out, timing=timing), fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
