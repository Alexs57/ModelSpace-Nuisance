"""Exp09: deep one-class baselines under the same LOO unit protocol.

Two standard healthy-only deep detectors, our implementation, CPU torch:
  (a) Deep SVDD (Ruff et al. 2018 prescription: bias-free encoder, fixed
      center from init pass, weight decay) on raw decimated windows;
  (b) 1D convolutional autoencoder, reconstruction-error score.
Inputs: windows decimated 16384 -> 4096 (fs 16 kHz), scaled by the
rotation's train-healthy global std (amplitude information preserved).

Pre-registered predictions (2026-06-10, before run):
  D1 Deep SVDD LOO AUROC in ~0.75-0.92 (unit shift + no labels is hard
     for one-class deep nets at this data size).
  D2 conv-AE similar or worse (reconstruction error tracks amplitude/
     condition as much as damage).
  D3 both below our 0.969 and below W1-amplitude 0.957. If either beats
     us, it goes into Table 2 regardless.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
EPOCHS, BATCH, LR, WD = 40, 128, 1e-3, 1e-5


def encoder(bias):
    return nn.Sequential(
        nn.Conv1d(1, 8, 32, 4, 14, bias=bias), nn.LeakyReLU(0.1),
        nn.Conv1d(8, 16, 16, 4, 6, bias=bias), nn.LeakyReLU(0.1),
        nn.Conv1d(16, 32, 8, 4, 2, bias=bias), nn.LeakyReLU(0.1),
        nn.Conv1d(32, 32, 8, 4, 2, bias=bias), nn.LeakyReLU(0.1),
        nn.Flatten(), nn.Linear(512, 64, bias=bias))


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = encoder(bias=True)
        self.lin = nn.Linear(64, 512)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(32, 32, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(32, 16, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(16, 8, 16, 4, 6), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(8, 1, 32, 4, 14))

    def forward(self, x):
        z = self.lin(self.enc(x))
        return self.dec(z.view(-1, 32, 16))


def batches(X, bs, shuffle, rng):
    idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
    for i in range(0, len(idx), bs):
        yield torch.from_numpy(X[idx[i:i + bs]][:, None, :])


def train_svdd(Xtr, seed):
    torch.manual_seed(seed)
    net = encoder(bias=False)
    with torch.no_grad():
        zs = torch.cat([net(b) for b in batches(Xtr, 256, False,
                                                np.random.default_rng(0))])
        c = zs.mean(0)
        c[c.abs() < 1e-3] = 1e-3
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for b in batches(Xtr, BATCH, True, rng):
            loss = ((net(b) - c) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    def score(X):
        with torch.no_grad():
            return np.concatenate([((net(b) - c) ** 2).sum(1).numpy()
                                   for b in batches(X, 256, False,
                                                    np.random.default_rng(0))])
    return score


def train_ae(Xtr, seed):
    torch.manual_seed(seed)
    net = ConvAE()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for b in batches(Xtr, BATCH, True, rng):
            loss = ((net(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    def score(X):
        with torch.no_grad():
            return np.concatenate([((net(b) - b) ** 2).mean((1, 2)).numpy()
                                   for b in batches(X, 256, False,
                                                    np.random.default_rng(0))])
    return score


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    ds = data_paderborn.load(subset="real")
    fault, unit = ds["fault"], ds["bearing"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    t0 = time.time()
    Y = decimate(ds["Y"].astype(np.float64), 4, ftype="fir", axis=1)
    Y = Y.astype(np.float32)
    print(f"decimated to {Y.shape} ({time.time() - t0:.0f}s)")

    out = {}
    for name, trainer in (("deep_svdd", train_svdd), ("conv_ae", train_ae)):
        aurocs = []
        for h in healthy_ids:
            t0 = time.time()
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            sd = Y[tr].std()
            score = trainer(Y[tr] / sd, seed=h)
            s = score(Y[evm] / sd)
            a = roc_auc_score((fault[evm] != 0).astype(int), s)
            aurocs.append(a)
            print(f"{name} holdout {codes[h]}: AUROC={a:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        out[name] = dict(per_rotation=[float(a) for a in aurocs],
                         mean=float(np.mean(aurocs)),
                         sd=float(np.std(aurocs)))
        print(f"{name}: AUROC={out[name]['mean']:.3f} +- {out[name]['sd']:.3f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp09_deep_baselines.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
