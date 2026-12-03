"""Exp25: learned condition-invariant baseline -- the strongest SOTA
comparison to make. Domain-adversarial training on the WORKING CONDITION.

Every learned baseline so far (DeepOD suite, USAD, Conv-AE, the FMs) is
condition-AGNOSTIC in its representation: the per-condition variants use the
condition label only to PARTITION at scoring time, never to LEARN an invariant
representation. The obvious learned counterpart to our closed-form whitening is
to LEARN the invariance: a domain-adversarial autoencoder (Ganin & Lempitsky
2015) that confuses a condition discriminator through a gradient-reversal
layer, then detects by reconstruction error. Same label budget as ours
(condition labels yes, fault labels NO), same input (256-band log spectrum of
16 kHz-decimated windows, identical to the DeepOD suite, exp12), same
leave-one-healthy-unit-out protocol.

Two configs + an internal ablation that isolates the device:
  - plain AE  (adversarial weight lambda = 0): condition-AGNOSTIC learned AE.
  - DANN AE   (lambda ramps 0 -> 1):           condition-INVARIANT learned AE.
  scored by (a) reconstruction error and (b) per-condition kNN in the
  bottleneck (the same scoring-time condition label our method uses).
A logistic probe on the bottleneck reports condition-decodability for each:
if the adversary worked, DANN's drops toward chance (0.25).

We sweep the adversarial weight lambda over {0, 0.3, 1, 3, 10} (0 = plain AE)
to trace the invariance-vs-detection frontier: stronger lambda should drive the
condition probe toward chance, and the question is whether ANY lambda buys both
invariance AND detection that matches our closed-form chart.

PRE-REGISTERED PREDICTIONS (before run):
  W25-1: best DANN-on-condition AUROC (any lambda) < 0.992 (augmented chart).
  W25-2: best DANN-on-condition AUROC (any lambda) < 0.969 (dynamics-only
         chart) -- the real bet: a LEARNED invariance does not match the
         closed-form one.
  W25-3: at the standard lambda=1, the adversarial device does NOT beat the
         plain AE on the same input (|delta| < 0.05); it may even hurt, because
         fault and condition are entangled (the paper's head risk).
  W25-4: increasing lambda drives the condition probe down toward chance (the
         adversary can be made to enforce invariance).
  W25-5: per-fold adversarial training is orders of magnitude slower than our
         0.010 s closed-form fit (>> 1 s).
  W25-6 (pre-registered before the sweep, after seeing lambda=1): NO lambda
         achieves both invariance (probe below 0.50) AND detection >= 0.969;
         pushing lambda toward invariance trades away detection -- the
         entanglement frontier. Closed-form whitening removes the condition
         covariance direction WITHOUT this trade; an adversary cannot.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import decimate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
EPOCHS = int(os.environ.get("EXP25_EPOCHS", "150"))
BATCH = 256
ZDIM = 32
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]   # adversarial weight sweep (0 = plain AE)
SEED = 42


def spectrum_features(Y, n_bands=256):  # identical to exp12
    out = np.empty((Y.shape[0], n_bands), np.float32)
    for i in range(0, Y.shape[0], 512):
        spec = np.abs(np.fft.rfft(Y[i:i + 512].astype(np.float64), axis=1))**2
        spec = spec[:, 1:]
        bands = np.stack([b.mean(1) for b in
                          np.array_split(spec, n_bands, axis=1)], axis=1)
        out[i:i + 512] = np.log(bands + 1e-12)
    return out


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DAAE(nn.Module):
    """Domain-adversarial autoencoder: enc->z->dec (recon); z->GRL->cond disc."""
    def __init__(self, d_in=256, z=ZDIM, n_cond=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, z))
        self.dec = nn.Sequential(nn.Linear(z, 64), nn.ReLU(),
                                 nn.Linear(64, 128), nn.ReLU(),
                                 nn.Linear(128, d_in))
        self.disc = nn.Sequential(nn.Linear(z, 64), nn.ReLU(),
                                  nn.Linear(64, n_cond))

    def forward(self, x, lam=0.0):
        z = self.enc(x)
        xh = self.dec(z)
        c = self.disc(GRL.apply(z, lam))
        return z, xh, c


def cond_probe(z, c, seed=0):
    """Logistic-probe accuracy: how decodable is condition from z (chance .25)."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(c))
    k = int(0.7 * len(c))
    sc = StandardScaler().fit(z[idx[:k]])
    clf = LogisticRegression(max_iter=2000)
    clf.fit(sc.transform(z[idx[:k]]), c[idx[:k]])
    return float(clf.score(sc.transform(z[idx[k:]]), c[idx[k:]]))


def zknn_score(ztr, ctr, zev, cev):
    """Per-condition kNN novelty in the bottleneck (condition label at scoring)."""
    s = np.empty(zev.shape[0])
    for g in range(4):
        trg = ztr[ctr == g]
        mg = cev == g
        if len(trg) >= 5 and mg.any():
            nn = NearestNeighbors(n_neighbors=5).fit(trg)
            s[mg] = nn.kneighbors(zev[mg])[0].mean(1)
        elif mg.any():
            s[mg] = 0.0
    return s


def train_score(Xtr, ctr, Xev, lam_max):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    m = DAAE()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    Xt = torch.from_numpy(Xtr).float()
    Ct = torch.from_numpy(ctr).long()
    N = Xt.shape[0]
    t0 = time.time()
    for ep in range(EPOCHS):
        p = ep / max(EPOCHS - 1, 1)
        lam = lam_max * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)   # DANN ramp
        perm = torch.randperm(N)
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH]
            z, xh, cc = m(Xt[idx], lam)
            loss = mse(xh, Xt[idx]) + ce(cc, Ct[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    tt = time.time() - t0
    m.eval()
    with torch.no_grad():
        Xe = torch.from_numpy(Xev).float()
        ze, xhe, _ = m(Xe, 0.0)
        recon = ((xhe - Xe) ** 2).mean(1).numpy()
        zev = ze.numpy()
        ztr = m(Xt, 0.0)[0].numpy()
    return recon, zev, ztr, tt


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    Y16k = decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                    axis=1).astype(np.float32)
    SPEC = spectrum_features(Y16k)
    print(f"spectrum features {SPEC.shape}  EPOCHS={EPOCHS}", flush=True)

    # res[lam] = {recon:[], zknn:[], probe:[], time:[]} over the 6 LOO folds
    res = {lam: {k: [] for k in ("recon", "zknn", "probe", "time")}
           for lam in LAMS}
    for h in healthy_ids:
        tr = (fault == 0) & (unit != h)
        evm = (unit == h) | (fault != 0)
        y = (fault[evm] != 0).astype(int)
        mu, sd = SPEC[tr].mean(0), SPEC[tr].std(0) + 1e-8
        Xtr, Xev = (SPEC[tr] - mu) / sd, (SPEC[evm] - mu) / sd
        ctr, cev = cond[tr], cond[evm]
        for lam in LAMS:
            recon, zev, ztr, tt = train_score(Xtr, ctr, Xev, lam)
            res[lam]["time"].append(tt)
            res[lam]["recon"].append(roc_auc_score(y, recon))
            res[lam]["zknn"].append(roc_auc_score(y, zknn_score(ztr, ctr,
                                                                 zev, cev)))
            res[lam]["probe"].append(cond_probe(ztr, ctr))
        print(f"  unit {h} done: "
              + " ".join(f"L{lam}={res[lam]['recon'][-1]:.3f}/"
                         f"p{res[lam]['probe'][-1]:.2f}" for lam in LAMS),
              flush=True)

    summ = {}
    for lam in LAMS:
        r = res[lam]
        summ[lam] = dict(recon=(float(np.mean(r["recon"])),
                                float(np.std(r["recon"]))),
                         zknn=(float(np.mean(r["zknn"])),
                               float(np.std(r["zknn"]))),
                         probe=float(np.mean(r["probe"])),
                         time=float(np.mean(r["time"])),
                         best=float(max(np.mean(r["recon"]),
                                        np.mean(r["zknn"]))))
    print("\nlam   recon          zknn           probe  t/fold  best")
    for lam in LAMS:
        s = summ[lam]
        print(f"{lam:<5} {s['recon'][0]:.3f}+-{s['recon'][1]:.3f}  "
              f"{s['zknn'][0]:.3f}+-{s['zknn'][1]:.3f}  {s['probe']:.2f}   "
              f"{s['time']:.1f}s   {s['best']:.3f}")

    plain_best = summ[0.0]["best"]
    overall_best = max(summ[lam]["best"] for lam in LAMS)
    dann1_best = summ[1.0]["best"]
    min_probe = min(summ[lam]["probe"] for lam in LAMS)
    # any lambda with both invariance (probe<0.5) AND detection >= 0.969?
    both = any(summ[lam]["probe"] < 0.50 and summ[lam]["best"] >= 0.969
               for lam in LAMS)
    print(f"\nours: dynamics-only 0.969, augmented 0.992, closed-form fit 0.010s")
    print(f"plain-AE(lam0) best {plain_best:.3f} | DANN(lam1) best "
          f"{dann1_best:.3f} | sweep best {overall_best:.3f}")
    print(f"min cond-probe across sweep {min_probe:.2f} (chance .25)")
    print(f"W25-1 sweep-best<0.992: {overall_best < 0.992} ({overall_best:.3f})")
    print(f"W25-2 sweep-best<0.969: {overall_best < 0.969} ({overall_best:.3f})")
    print(f"W25-3 |DANN1-plain|<0.05: "
          f"{abs(dann1_best - plain_best) < 0.05} "
          f"({dann1_best - plain_best:+.3f})")
    print(f"W25-4 lambda drives probe down: "
          f"{summ[max(LAMS)]['probe'] < summ[0.0]['probe']} "
          f"({summ[0.0]['probe']:.2f}->{summ[max(LAMS)]['probe']:.2f})")
    print(f"W25-5 train>>0.010s: {summ[1.0]['time'] > 1.0} "
          f"({summ[1.0]['time']:.1f}s)")
    print(f"W25-6 NO lambda gives invariance(probe<.5)+detection(>=.969): "
          f"{not both}")

    out = dict(lams=LAMS,
               summary={str(lam): summ[lam] for lam in LAMS},
               plain_best=plain_best, dann1_best=dann1_best,
               overall_best=overall_best, min_probe=min_probe,
               invariance_and_detection=both,
               per_fold={str(lam): {k: [float(x) for x in res[lam][k]]
                                    for k in res[lam]} for lam in LAMS},
               epochs=EPOCHS, zdim=ZDIM)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp25_dann_invariance.json"), "w",
              encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved -> exp25_dann_invariance.json")


if __name__ == "__main__":
    main()
