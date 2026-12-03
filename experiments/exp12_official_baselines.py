"""Exp12: official-implementation baselines + a 2024 foundation model.

Addresses two fairness concerns directly:
  (1) implementation fidelity - all tabular one-class models below run via
      DeepOD (the author-maintained library of the DIF/SLAD authors), at
      package-default (= official) settings, our protocol only supplying
      train/eval splits;
  (2) recency - adds ICL (ICLR'22), SLAD (ICML'23) and Chronos (2024
      foundation model, official package, zero-shot embeddings + kNN).

Input to tabular models: 256-band log power spectrum of each decimated
(16 kHz, 4096-sample) window - the standard and favorable tabular
representation for vibration (exp11 already probed raw-waveform CNNs).
Chronos input: windows decimated to 512 samples; encoder embeddings are
mean-pooled; novelty score = mean distance to 5 nearest healthy training
embeddings (global and per-condition variants).

Pre-registered predictions (2026-06-10, before run):
  G12-1 official DeepSVDD (spectrum) within +-0.05 of our reimplementation
        zone (0.846-0.878).
  G12-2 official DIF > our 0.679 adaptation, landing in 0.70-0.85.
  G12-3 best of {GOAD, NeuTraL, ICL, SLAD} <= 0.92 (below naive 0.934).
  G12-4 Chronos embeddings + per-cond kNN in 0.80-0.93.
  G12-5 nothing beats W1-amp 0.957 or ours 0.969; otherwise it enters
        Table 2 and the claims are rewritten.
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
from src import data_paderborn  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")


def spectrum_features(Y, n_bands=256):
    out = np.empty((Y.shape[0], n_bands), np.float32)
    for i in range(0, Y.shape[0], 512):
        spec = np.abs(np.fft.rfft(Y[i:i + 512].astype(np.float64), axis=1))**2
        spec = spec[:, 1:]
        bands = np.stack([b.mean(1) for b in
                          np.array_split(spec, n_bands, axis=1)], axis=1)
        out[i:i + 512] = np.log(bands + 1e-12)
    return out


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    Y16k = decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                    axis=1).astype(np.float32)              # 4096 @ 16 kHz
    SPEC = spectrum_features(Y16k)
    print(f"spectrum features {SPEC.shape}", flush=True)

    from deepod.models.tabular import (DeepSVDD, GOAD, NeuTraL, ICL, SLAD,
                                       DeepIsolationForest)
    MODELS = {
        "deepod_dsvdd": DeepSVDD,
        "deepod_goad": GOAD,
        "deepod_neutral": NeuTraL,
        "deepod_icl": ICL,
        "deepod_slad": SLAD,
        "deepod_dif": DeepIsolationForest,
    }

    out = {}
    for name, cls in MODELS.items():
        aurocs = []
        t0 = time.time()
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            mu, sd = SPEC[tr].mean(0), SPEC[tr].std(0) + 1e-8
            Xtr, Xev = (SPEC[tr] - mu) / sd, (SPEC[evm] - mu) / sd
            try:
                clf = cls(device="cpu", verbose=0, random_state=42)
            except TypeError:
                clf = cls(device="cpu", verbose=0)
            clf.fit(Xtr)
            s = clf.decision_function(Xev)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
        out[name] = dict(mean=float(np.mean(aurocs)),
                         sd=float(np.std(aurocs)))
        print(f"{name}: {out[name]['mean']:.3f}+-{out[name]['sd']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    # --- Chronos (2024 foundation model): zero-shot embeddings + kNN ---
    t0 = time.time()
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-small", device_map="cpu",
        torch_dtype=torch.float32)
    Y512 = decimate(Y16k.astype(np.float64), 8, ftype="fir",
                    axis=1).astype(np.float32)              # 512 @ 2 kHz
    embs = []
    for i in range(0, Y512.shape[0], 64):
        ctx = torch.from_numpy(Y512[i:i + 64])
        with torch.no_grad():
            e, _ = pipe.embed(ctx)
        embs.append(e.mean(1).float().numpy())
        if i % 1024 == 0:
            print(f"  chronos embed {i}/{Y512.shape[0]}", flush=True)
    E = np.concatenate(embs)
    print(f"chronos embeddings {E.shape} ({time.time() - t0:.0f}s)", flush=True)

    for variant, per_cond in (("chronos_knn_global", False),
                              ("chronos_knn_percond", True)):
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            s = np.empty(int(evm.sum()))
            ce = cond[evm]
            groups = range(4) if per_cond else [None]
            for g in groups:
                trm = tr & (cond == g) if g is not None else tr
                em = (ce == g) if g is not None else np.ones(len(ce), bool)
                nn = NearestNeighbors(n_neighbors=5).fit(E[trm])
                dist, _ = nn.kneighbors(E[evm][em])
                s[em] = dist.mean(1)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
        out[variant] = dict(mean=float(np.mean(aurocs)),
                            sd=float(np.std(aurocs)))
        print(f"{variant}: {out[variant]['mean']:.3f}"
              f"+-{out[variant]['sd']:.3f}", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp12_official_baselines.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
