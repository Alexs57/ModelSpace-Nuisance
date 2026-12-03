"""Exp11: fair and modern deep baselines (hardening the comparison).

Upgrades over exp09 addressing two fairness gaps and one recency gap:
  (a) tuning: 4-config grid per method, AUGMENTED training (circular shift,
      amplitude jitter, additive noise), and ORACLE config selection on test
      (config-level: pick the config with best mean LOO AUROC) - reported as
      a generous upper bound for the baselines;
  (b) information parity: per-condition Deep SVDD (uses the same condition
      labels our centroids use) and envelope-band-input Deep SVDD (gets the
      same 2-12 kHz domain knowledge our chart gets);
  (c) recency: USAD (KDD 2020, conv variant) and Deep Isolation Forest
      (TKDE 2023, adapted: frozen random conv ensembles + iForest).

Pre-registered predictions (2026-06-10, before run):
  F11-1 oracle-tuned augmented Deep SVDD improves 0.846 -> 0.87-0.92,
        still below naive model space (0.934).
  F11-2 per-condition Deep SVDD >= global Deep SVDD.
  F11-3 envelope-input Deep SVDD > raw-input Deep SVDD.
  F11-4 USAD in 0.70-0.85; DIF between Isolation Forest (0.780) and SVDD.
  F11-5 none beats W1-amp (0.957) or ours (0.969). If any does, it goes
        into Table 2 and the claims are rewritten.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import decimate
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data_paderborn, models  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results")
BAND = (2000.0, 12000.0)


def encoder(L, ch, emb=64, bias=False):
    """Strided conv encoder for input length L (L = 4096 or 512)."""
    if L == 4096:
        spec = [(1, ch, 32, 4, 14), (ch, 2 * ch, 16, 4, 6),
                (2 * ch, 4 * ch, 8, 4, 2), (4 * ch, 4 * ch, 8, 4, 2)]
        flat = 4 * ch * 16
    elif L == 512:
        spec = [(1, ch, 16, 4, 6), (ch, 2 * ch, 8, 4, 2),
                (2 * ch, 4 * ch, 8, 4, 2)]
        flat = 4 * ch * 8
    else:
        raise ValueError(L)
    layers = []
    for ci, co, k, s, p in spec:
        layers += [nn.Conv1d(ci, co, k, s, p, bias=bias), nn.LeakyReLU(0.1)]
    layers += [nn.Flatten(), nn.Linear(flat, emb, bias=bias)]
    return nn.Sequential(*layers)


def augment(X, rng):
    n, L = X.shape
    shifts = rng.integers(0, L, n)
    idx = (np.arange(L)[None, :] + shifts[:, None]) % L
    X = np.take_along_axis(X, idx, axis=1)
    X = X * rng.uniform(0.9, 1.1, (n, 1)).astype(np.float32)
    return X + (0.05 * X.std() * rng.standard_normal(X.shape)).astype(np.float32)


def batches(X, bs, rng=None, aug=False):
    idx = np.arange(len(X)) if rng is None else rng.permutation(len(X))
    for i in range(0, len(idx), bs):
        xb = X[idx[i:i + bs]]
        if aug:
            xb = augment(xb, rng)
        yield torch.from_numpy(xb[:, None, :])


def train_svdd(Xtr, L, ch, lr, epochs, seed, aug=True):
    torch.manual_seed(seed)
    net = encoder(L, ch)
    with torch.no_grad():
        zs = torch.cat([net(b) for b in batches(Xtr, 256)])
        c = zs.mean(0)
        c[c.abs() < 1e-3] = 1e-3
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in batches(Xtr, 128, rng, aug=aug):
            loss = ((net(b) - c) ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    def score(X):
        with torch.no_grad():
            return np.concatenate([((net(b) - c) ** 2).sum(1).numpy()
                                   for b in batches(X, 256)])
    return score


class ConvAE(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.enc = encoder(4096, ch, bias=True)
        self.lin = nn.Linear(64, 4 * ch * 16)
        self.ch = ch
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(4 * ch, 4 * ch, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(4 * ch, 2 * ch, 8, 4, 2), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(2 * ch, ch, 16, 4, 6), nn.LeakyReLU(0.1),
            nn.ConvTranspose1d(ch, 1, 32, 4, 14))

    def forward(self, x):
        z = self.lin(self.enc(x))
        return self.dec(z.view(-1, 4 * self.ch, 16))


def train_usad(Xtr, ch, lr, epochs, seed):
    """USAD (Audibert et al., KDD 2020), conv variant: shared encoder E,
    decoders D1, D2 with the adversarial two-phase objectives."""
    torch.manual_seed(seed)
    ae1, ae2 = ConvAE(ch), ConvAE(ch)
    ae2.enc = ae1.enc  # shared encoder
    opt1 = torch.optim.Adam(list(ae1.parameters()), lr=lr)
    opt2 = torch.optim.Adam(list(ae2.lin.parameters())
                            + list(ae2.dec.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        a = 1.0 / ep
        for b in batches(Xtr, 128, rng, aug=True):
            w1 = ae1(b)
            w2 = ae2(b)
            w21 = ae2(w1)
            l1 = a * ((b - w1) ** 2).mean() + (1 - a) * ((b - w21) ** 2).mean()
            opt1.zero_grad(); l1.backward(retain_graph=True); opt1.step()
            w1 = ae1(b).detach()
            w2 = ae2(b)
            w21 = ae2(w1)
            l2 = a * ((b - w2) ** 2).mean() - (1 - a) * ((b - w21) ** 2).mean()
            opt2.zero_grad(); l2.backward(); opt2.step()
    def score(X):
        with torch.no_grad():
            out = []
            for b in batches(X, 256):
                w1 = ae1(b)
                w21 = ae2(w1)
                out.append((0.5 * ((b - w1) ** 2).mean((1, 2))
                            + 0.5 * ((b - w21) ** 2).mean((1, 2))).numpy())
            return np.concatenate(out)
    return score


def dif_score_fn(Xtr, n_nets=6, seed=0):
    """Deep Isolation Forest (Xu et al., TKDE 2023), adapted: frozen random
    conv encoders -> iForest per representation -> averaged scores."""
    nets, forests = [], []
    for i in range(n_nets):
        torch.manual_seed(seed * 100 + i)
        net = encoder(4096, 8, bias=True)
        with torch.no_grad():
            Z = torch.cat([net(b) for b in batches(Xtr, 256)]).numpy()
        f = IsolationForest(n_estimators=100, random_state=i).fit(Z)
        nets.append(net); forests.append(f)
    def score(X):
        out = np.zeros(len(X))
        for net, f in zip(nets, forests):
            with torch.no_grad():
                Z = torch.cat([net(b) for b in batches(X, 256)]).numpy()
            out += -f.score_samples(Z)
        return out / n_nets
    return score


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    ds = data_paderborn.load(subset="real")
    fault, unit, cond = ds["fault"], ds["bearing"], ds["cond"]
    codes = [str(c) for c in ds["codes"]]
    healthy_ids = [i for i, c in enumerate(codes) if c.startswith("K0")]
    Yraw = decimate(ds["Y"].astype(np.float64), 4, ftype="fir",
                    axis=1).astype(np.float32)                    # 4096 @16k
    env = models._envelope(ds["Y"].astype(np.float64), BAND, 64000, (8, 4))
    Yenv = (env - env.mean(1, keepdims=True)).astype(np.float32)  # 512 @2k
    print(f"inputs: raw {Yraw.shape}, envelope {Yenv.shape}")

    GRID = [(1e-3, 8, 40), (1e-3, 16, 80), (3e-4, 8, 80), (3e-4, 16, 40)]

    def loo(fn_factory, X, per_cond=False):
        aurocs = []
        for h in healthy_ids:
            tr = (fault == 0) & (unit != h)
            evm = (unit == h) | (fault != 0)
            sd = X[tr].std()
            if per_cond:
                s = np.zeros(int(evm.sum()))
                ce = cond[evm]
                for g in range(4):
                    sc = fn_factory(X[tr & (cond == g)] / sd, seed=h)
                    s[ce == g] = sc(X[evm][ce == g] / sd)
            else:
                sc = fn_factory(X[tr] / sd, seed=h)
                s = sc(X[evm] / sd)
            aurocs.append(roc_auc_score((fault[evm] != 0).astype(int), s))
        return float(np.mean(aurocs)), float(np.std(aurocs))

    out = {}

    def run_grid(name, X, L, per_cond=False):
        best = (-1, None, None)
        for lr, ch, ep in GRID:
            t0 = time.time()
            m, s = loo(lambda Xt, seed: train_svdd(Xt, L, ch, lr, ep, seed),
                       X, per_cond)
            print(f"  {name} lr={lr} ch={ch} ep={ep}: {m:.3f}+-{s:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if m > best[0]:
                best = (m, s, (lr, ch, ep))
        out[name] = dict(mean=best[0], sd=best[1], config=best[2])
        print(f"{name} ORACLE: {best[0]:.3f}+-{best[1]:.3f} cfg={best[2]}")

    run_grid("svdd_raw_aug", Yraw, 4096)
    run_grid("svdd_envelope_aug", Yenv, 512)
    run_grid("svdd_percond_aug", Yraw, 4096, per_cond=True)

    t0 = time.time()
    m, s = loo(lambda Xt, seed: train_usad(Xt, 8, 1e-3, 30, seed), Yraw)
    out["usad"] = dict(mean=m, sd=s)
    print(f"usad: {m:.3f}+-{s:.3f} ({time.time() - t0:.0f}s)")

    t0 = time.time()
    m, s = loo(lambda Xt, seed: dif_score_fn(Xt, seed=seed), Yraw)
    out["dif"] = dict(mean=m, sd=s)
    print(f"dif: {m:.3f}+-{s:.3f} ({time.time() - t0:.0f}s)")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "exp11_fair_deep_baselines.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
