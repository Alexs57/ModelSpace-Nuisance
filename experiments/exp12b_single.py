"""Exp12b: run ONE official baseline (argv[1]) under the LOO protocol.
Same design as exp12 (DeepOD package defaults on 256-band log spectra;
Chronos zero-shot embeddings + kNN), parallelizable across processes.
Usage: python exp12b_single.py {goad|neutral|icl|slad|dif|dsvdd|chronos}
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
torch.set_num_threads(4)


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
    name = sys.argv[1]
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    Y16k = decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                    axis=1).astype(np.float32)
    out = {}

    if name == "chronos":
        from chronos import ChronosPipeline
        pipe = ChronosPipeline.from_pretrained(
            "amazon/chronos-t5-small", device_map="cpu",
            torch_dtype=torch.float32)
        Y512 = decimate(Y16k.astype(np.float64), 8, ftype="fir",
                        axis=1).astype(np.float32)
        embs = []
        t0 = time.time()
        for i in range(0, Y512.shape[0], 64):
            with torch.no_grad():
                e, _ = pipe.embed(torch.from_numpy(Y512[i:i + 64]))
            embs.append(e.mean(1).float().numpy())
        E = np.concatenate(embs)
        print(f"embeddings {E.shape} ({time.time() - t0:.0f}s)", flush=True)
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
    else:
        from deepod.models.tabular import (DeepSVDD, GOAD, NeuTraL, ICL,
                                           SLAD, DeepIsolationForest)
        cls = dict(dsvdd=DeepSVDD, goad=GOAD, neutral=NeuTraL, icl=ICL,
                   slad=SLAD, dif=DeepIsolationForest)[name]
        SPEC = spectrum_features(Y16k)
        aurocs = []
        for h in healthy_ids:
            t0 = time.time()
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
            print(f"  {name} holdout {codes[h]}: {aurocs[-1]:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        out[f"deepod_{name}"] = dict(mean=float(np.mean(aurocs)),
                                     sd=float(np.std(aurocs)))
        print(f"deepod_{name}: {out[f'deepod_{name}']['mean']:.3f}"
              f"+-{out[f'deepod_{name}']['sd']:.3f}", flush=True)

    path = os.path.join(RESULTS, f"exp12_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
