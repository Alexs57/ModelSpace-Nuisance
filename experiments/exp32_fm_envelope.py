"""Exp32: the decimation-confound control for the foundation-model comparison.

The FM baselines (Chronos/MOMENT/TTM) were fed vibration decimated 16x to 4 kHz
with NO envelope band -- exactly the resonance/envelope band the proposed chart
exploits. So "representation, not scale, is the bottleneck" is confounded with
"this decimated input carries little fault signal for any model." This control
removes the confound: feed Chronos the SAME demodulated envelope band the chart
uses (bandpass 2-12 kHz -> Hilbert -> decimate to 2 kHz, src.models._envelope,
which yields ~512 samples per window, matching Chronos's context), and run the
identical Paderborn leave-one-healthy-unit-out + per-condition kNN protocol as
the 0.940 raw-decimated Chronos. The ONLY change is the input band.

Two outcomes, both honest and reportable:
  - If envelope-Chronos stays near or below the raw-decimated 0.940, the original
    input band was NOT the bottleneck: the FM representation genuinely lacks the
    fault structure even when handed the band the chart demodulates. The
    "representation, not scale" claim is EARNED and strengthened.
  - If envelope-Chronos improves substantially (> 0.940 + 0.02), the
    decimation/no-envelope choice was a real confound: part of the FM gap was
    input crippling, not representation. We must disclose this and scope the
    claim to the raw-decimated input.

PRE-REGISTERED PREDICTIONS (committed before the run; references: raw-decimated
Chronos per-cond 0.940; dynamics-only chart 0.969; augmented chart 0.992; W1
amplitude 0.971):
  P32-1 (representation is the bottleneck, the claim-earning bet): even fed the
        envelope band the chart exploits, Chronos embedding + per-cond kNN does
        NOT reach the dynamics-only chart -- best Chronos-envelope AUROC < 0.969.
  P32-2 (confound magnitude, reported either way): the envelope input does NOT
        lift Chronos by more than 0.02 over its raw-decimated 0.940 (i.e.
        envelope-Chronos <= 0.960). If FALSE (envelope lifts it > 0.02), the
        decimation confound is real and the FM section must scope its claim.
  HONESTY: report the measured number regardless of direction; if P32-2 fails,
        the "representation not scale" wording is downgraded to "under the raw
        decimated input" and the confound is disclosed in the FM section.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BAND = (2000.0, 12000.0)        # the chart's excited-resonance band (exp03b/exp04)
FS = 64000
STAGES = (8, 4)                 # -> envelope at 2 kHz, ~512 samples/window


def chronos_embed(sig):
    """sig: (n, L) envelope windows -> (n, d) Chronos-T5 embeddings (mean-pooled),
    identical usage to exp12/exp23 (only the input band differs)."""
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small",
                                           device_map="cpu", torch_dtype=torch.float32)
    embs = []
    for i in range(0, sig.shape[0], 64):
        with torch.no_grad():
            e, _ = pipe.embed(torch.from_numpy(sig[i:i + 64].astype(np.float32)))
        embs.append(e.mean(1).float().numpy())
        if i % 1024 == 0:
            print(f"  chronos embed {i}/{sig.shape[0]}", flush=True)
    return np.concatenate(embs)


def build():
    cache = os.path.join(RESULTS, "exp32_envelope_emb.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    t0 = time.time()
    env = models._envelope(ds["Y"], BAND, FS, STAGES)     # (n, ~512) @ 2 kHz
    # standardize per window (Chronos expects scaled context), like exp23
    env = (env - env.mean(1, keepdims=True)) / (env.std(1, keepdims=True) + 1e-8)
    print(f"envelope windows {env.shape} ({time.time()-t0:.0f}s); embedding...", flush=True)
    E = chronos_embed(env)
    out = dict(E=E.astype(np.float32), fault=fault, unit=unit, cond=cond)
    np.savez(cache, **out)
    return out


def loo_auroc(E, fault, unit, cond, per_cond):
    healthy_units = sorted(set(unit[fault == 0].tolist()))
    aurocs = []
    for h in healthy_units:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        s = np.empty(int(evm.sum()))
        ce = cond[evm]
        groups = sorted(set(cond.tolist())) if per_cond else [None]
        for g in groups:
            trm = tr & (cond == g) if g is not None else tr
            em = (ce == g) if g is not None else np.ones(len(ce), bool)
            if trm.sum() < 5 or not em.any():
                if em.any():
                    s[em] = 0.0
                continue
            nn = NearestNeighbors(n_neighbors=5).fit(E[trm])
            s[em] = nn.kneighbors(E[evm][em])[0].mean(1)
        aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
    return float(np.mean(aurocs)), float(np.std(aurocs))


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    D = build()
    E, fault, unit, cond = D["E"], D["fault"], D["unit"], D["cond"]
    res = {}
    for name, pc in (("envelope_chronos_global", False),
                     ("envelope_chronos_percond", True)):
        m, sd = loo_auroc(E, fault, unit, cond, pc)
        res[name] = dict(mean=m, sd=sd)
        print(f"{name}: {m:.3f} +- {sd:.3f}", flush=True)

    best = max(res[k]["mean"] for k in res)
    raw_chronos = 0.940      # exp12 per-cond, raw decimated
    print(f"\nreferences: raw-decimated Chronos 0.940 | dynamics chart 0.969 | "
          f"augmented 0.992 | W1-amp 0.971")
    print(f"envelope-Chronos best {best:.3f}  (lift over raw {best-raw_chronos:+.3f})")
    p1 = best < 0.969
    p2 = best <= raw_chronos + 0.02
    print("\n=== pre-registered checks ===")
    print(f"P32-1 envelope-Chronos < dynamics chart 0.969 (representation is the bottleneck): "
          f"{p1} ({best:.3f})")
    print(f"P32-2 envelope does NOT lift Chronos >0.02 over raw 0.940 (no decimation confound): "
          f"{p2} (lift {best-raw_chronos:+.3f})")
    if not p2:
        print("  -> decimation confound REAL: scope the FM 'representation not scale' claim "
              "to raw-decimated input and disclose.")

    out = dict(variants=res, best=best, raw_decimated_chronos=raw_chronos,
               lift_over_raw=best - raw_chronos, band=BAND,
               checks=dict(P32_1=bool(p1), P32_2=bool(p2)))
    with open(os.path.join(RESULTS, "exp32_fm_envelope.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("\nsaved -> exp32_fm_envelope.json")


if __name__ == "__main__":
    main()
