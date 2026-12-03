"""Exp30: a STRONG learned baseline on the motor LOCO -- domain-adversarial
condition-invariance (DANN), to answer "is amplitude a strawman comparator?"

exp29's motor table compares the model-space chart only against amplitude
quantiles. Amplitude is the right same-pipeline ablation (it isolates the
representation), but it is not a strong LEARNED condition-invariance method, the
category that matters most under condition shift. This experiment puts the
strongest such baseline -- a domain-adversarial autoencoder (Ganin & Lempitsky
2015), the exact device of exp25 on bearings -- on the identical motor
leave-one-condition-out protocol. One run covers two baseline families at once:
the adversarial sweep includes lambda=0, which is a plain deep reconstruction
autoencoder (the deep one-class family); lambda>0 is the learned
condition-invariance family.

Same label budget as ours (condition labels yes, fault labels NO). Input: 256-
band log spectrum per vibration channel, 3 channels = 768 dims -- richer than
the AR chart's input, so the baseline is not handicapped. For each held-out
condition g, train the autoencoder on healthy windows from the other five
conditions (the discriminator confuses those five seen conditions through a
gradient-reversal layer); at g, score healthy vs each fault by reconstruction
error. AUROC per fault class, averaged over the six held-out conditions -- the
exact shape of exp29's table.

PRE-REGISTERED PREDICTIONS (committed before the run; exp29 reference: model-
space ms_vib mean 1.000, amplitude amp_vib mean 0.883):
  P30-1 (model-space not matched): best DANN AUROC over any lambda, mean over
        the 23 classes, stays below the model-space chart (< 0.99). A learned
        invariance does not match the closed-form quotient on the motor either
        (parallels exp25's bearing result).
  P30-2 (amplitude WAS a weak comparator): the best DANN mean AUROC exceeds
        amplitude's 0.883 by > 0.03 -- a strong learned baseline beats raw
        amplitude quantiles, so the exp29 gap was partly a weak-baseline gap,
        not all model-space superiority. (Reported honestly either way.)
  P30-3 (even the plain AE beats amplitude): the lambda=0 plain autoencoder mean
        AUROC > 0.883 -- a learned representation beats raw quantiles.
  P30-4 (cost): per-fold adversarial training is orders of magnitude slower than
        the 0.010 s closed-form fit (> 1 s/fold).
  HONESTY: if best DANN mean AUROC >= 0.99 (matches the model-space chart), the
        motor does not discriminate model-space from a strong learned method;
        the win over amplitude is real but model-space is not uniquely strong --
        state it plainly and downgrade the motor headline accordingly.
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SAMPLE_DIR = os.environ.get(
    "MOTOR_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "motor", "sample"),
)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
N_COL = 9
WIN = 12800
HOP = 12800
VIB = [3, 4, 5]
N_BANDS = 256
CONDS = [(20, 1000), (20, 2000), (20, 3000), (40, 1000), (40, 2000), (40, 3000)]
COND_IX = {c: i for i, c in enumerate(CONDS)}
EPOCHS = int(os.environ.get("EXP30_EPOCHS", "120"))
BATCH = 256
ZDIM = 32
LAMS = [0.0, 0.3, 1.0, 3.0, 10.0]
SEED = 42


def load_csv(path):
    cache = path + ".npy"
    if os.path.exists(cache):
        return np.load(cache)
    txt = open(path, "r").read()
    arr = np.array(txt.replace("\n", ",").rstrip(", \n").split(","), dtype=np.float32)
    arr = arr[: arr.size // N_COL * N_COL].reshape(-1, N_COL)
    np.save(cache, arr)
    return arr


def parse(fname):
    b = os.path.basename(fname)
    cls = b.split("_torque_")[0].split("_speed_")[0]
    m = re.search(r"_(\d+)Nm_(\d+)rpm_", b)
    return (cls, COND_IX[(int(m.group(1)), int(m.group(2)))]) if m and \
        (int(m.group(1)), int(m.group(2))) in COND_IX else (cls, None)


def spectrum(W, n_bands=N_BANDS):
    """(n_win, WIN) raw -> (n_win, n_bands) log band power."""
    spec = np.abs(np.fft.rfft(W.astype(np.float64), axis=1)) ** 2
    spec = spec[:, 1:]
    bands = np.stack([b.mean(1) for b in np.array_split(spec, n_bands, axis=1)],
                     axis=1)
    return np.log(bands + 1e-12).astype(np.float32)


def build():
    cache = os.path.join(RESULTS, "exp30_features.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.csv")))
    by = {}
    for f in files:
        cls, g = parse(f)
        if g is not None:
            by.setdefault(cls, {})[g] = f
    eligible = sorted(c for c, d in by.items() if c != "health" and len(d) == 6)
    classes = ["health"] + eligible
    feats, fault, cond = [], [], []
    for cls in classes:
        for g, f in sorted(by[cls].items()):
            arr = load_csv(f)
            n = (len(arr) - WIN) // HOP + 1
            wins = {c: np.stack([arr[i * HOP:i * HOP + WIN, c]
                                 for i in range(max(n, 0))]) for c in VIB}
            X = np.hstack([spectrum(wins[c]) for c in VIB])   # (n_win, 768)
            feats.append(X)
            fault += [cls] * len(X)
            cond += [g] * len(X)
            print(f"  {cls:<42} cond{g} {len(X)} win", flush=True)
    out = dict(X=np.vstack(feats), fault=np.array(fault), cond=np.array(cond),
               eligible=np.array(eligible))
    np.savez(cache, **out)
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
    def __init__(self, d_in, z=ZDIM, n_cond=5):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, z))
        self.dec = nn.Sequential(nn.Linear(z, 64), nn.ReLU(),
                                 nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, d_in))
        self.disc = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, n_cond))

    def forward(self, x, lam=0.0):
        z = self.enc(x)
        return z, self.dec(z), self.disc(GRL.apply(z, lam))


def train_score(Xtr, ctr, Xev, lam_max, d_in, n_cond):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    m = DAAE(d_in, n_cond=n_cond)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    Xt = torch.from_numpy(Xtr).float()
    Ct = torch.from_numpy(ctr).long()
    N = Xt.shape[0]
    t0 = time.time()
    for ep in range(EPOCHS):
        p = ep / max(EPOCHS - 1, 1)
        lam = lam_max * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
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
        ztr = m(Xt, 0.0)[0].numpy()
    return recon, ze.numpy(), ztr, tt


def cond_probe(z, c):
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(c))
    k = int(0.7 * len(c))
    sc = StandardScaler().fit(z[idx[:k]])
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(z[idx[:k]]), c[idx[:k]])
    return float(clf.score(sc.transform(z[idx[k:]]), c[idx[k:]]))


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    D = build()
    X, fault, cond = D["X"], D["fault"], D["cond"]
    eligible = [str(c) for c in D["eligible"]]
    d_in = X.shape[1]
    is_h = fault == "health"
    print(f"features {X.shape}  classes {len(eligible)}  EPOCHS={EPOCHS}", flush=True)

    # per (lam, fault) AUROC over 6 held-out conditions; plus probe/time
    auc = {lam: {fc: [] for fc in eligible} for lam in LAMS}
    probe = {lam: [] for lam in LAMS}
    times = {lam: [] for lam in LAMS}
    for g in range(6):
        tr = is_h & (cond != g)
        evm = (cond == g)                       # held-out healthy + all faults at g
        seen = sorted(set(cond[tr].tolist()))
        remap = {c: i for i, c in enumerate(seen)}
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xtr = (X[tr] - mu) / sd
        Xev = (X[evm] - mu) / sd
        ctr = np.array([remap[c] for c in cond[tr]])
        fa_ev = fault[evm]
        for lam in LAMS:
            recon, zev, ztr, tt = train_score(Xtr, ctr, Xev, lam, d_in, len(seen))
            times[lam].append(tt)
            probe[lam].append(cond_probe(ztr, ctr))
            s_h = recon[fa_ev == "health"]
            for fc in eligible:
                s_f = recon[fa_ev == fc]
                if len(s_h) and len(s_f):
                    y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
                    auc[lam][fc].append(roc_auc_score(y, np.r_[s_h, s_f]))
        print(f"  cond {g} done: " +
              " ".join(f"L{lam}={np.mean([auc[lam][fc][-1] for fc in eligible]):.3f}"
                       for lam in LAMS), flush=True)

    # aggregate
    mean_auc = {lam: float(np.mean([np.mean(auc[lam][fc]) for fc in eligible]))
                for lam in LAMS}
    per_class_best = {fc: max(np.mean(auc[lam][fc]) for lam in LAMS) for fc in eligible}
    plain = mean_auc[0.0]
    best_lam = max(LAMS, key=lambda l: mean_auc[l])
    best = mean_auc[best_lam]

    # reference: model-space + amplitude from exp29
    ref = {}
    try:
        e29 = json.load(open(os.path.join(RESULTS, "exp29_motor_loco_all.json")))
        ref = dict(ms_vib=e29["mean_ms_vib"], amp_vib=e29["mean_amp_vib"])
    except Exception:
        ref = dict(ms_vib=1.000, amp_vib=0.883)

    print("\nlam    mean_AUROC  probe  t/fold")
    for lam in LAMS:
        print(f"{lam:<5}  {mean_auc[lam]:.3f}      {np.mean(probe[lam]):.2f}   "
              f"{np.mean(times[lam]):.1f}s")
    print(f"\nreference  ms_vib {ref['ms_vib']:.3f}  amp_vib {ref['amp_vib']:.3f}")
    print(f"DANN plain-AE(lam0) {plain:.3f} | best(lam{best_lam}) {best:.3f}")

    p1 = best < 0.99
    p2 = best - ref["amp_vib"] > 0.03
    p3 = plain > ref["amp_vib"]
    p4 = np.mean(times[1.0]) > 1.0
    print("\n=== pre-registered checks ===")
    print(f"P30-1 best DANN < 0.99 (model-space not matched): {p1} ({best:.3f})")
    print(f"P30-2 best DANN > amp_vib+0.03 (amp was weak): {p2} "
          f"({best:.3f} vs {ref['amp_vib']:.3f})")
    print(f"P30-3 plain-AE > amp_vib: {p3} ({plain:.3f} vs {ref['amp_vib']:.3f})")
    print(f"P30-4 train >> 0.010s closed-form: {p4} ({np.mean(times[1.0]):.1f}s)")

    out = dict(eligible=eligible, mean_auc={str(l): mean_auc[l] for l in LAMS},
               probe={str(l): float(np.mean(probe[l])) for l in LAMS},
               time_per_fold={str(l): float(np.mean(times[l])) for l in LAMS},
               plain_ae=plain, best_lam=best_lam, best_auc=best,
               per_class_best={fc: float(per_class_best[fc]) for fc in eligible},
               reference=ref, epochs=EPOCHS,
               checks=dict(P30_1=bool(p1), P30_2=bool(p2), P30_3=bool(p3), P30_4=bool(p4)))
    with open(os.path.join(RESULTS, "exp30_motor_dann.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("\nsaved -> exp30_motor_dann.json")


if __name__ == "__main__":
    main()
