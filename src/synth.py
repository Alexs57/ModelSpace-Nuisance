"""Synthetic machine for the feasibility experiment (regimes R1-R4).

A driven second-order resonator stands in for rotating machinery. The regimes
control how fault and operating condition act on the dynamics:

  R1 orthogonal : condition -> drive color + gain; fault -> resonance damping.
  R2 partial    : condition -> speed (resonance frequency and impact rate)
                  + mild gain; fault -> damping shift + speed-locked impacts.
  R3 entangled  : condition -> speed scales the resonance frequency; fault
                  shifts the same frequency by less than the condition spread.
                  The fault still leaves the orbit because gain does not follow.
  R4 ghost      : fault acts as a ghost speed change: frequency and gain move
                  along the healthy curve g(s) = s + 0.05, so the displacement
                  lies on the condition orbit. Only a measured condition
                  separates it.

One window = one segment from one (condition, fault) cell.
"""
import numpy as np
from scipy.signal import lfilter

OMEGA0 = 0.3 * np.pi   # base resonance angle (rad/sample)
R0 = 0.92              # base pole radius (damping)
M_NOISE = 0.15         # measurement noise std
IMP_OMEGA0 = 0.07 * np.pi  # base impact rate (rad/sample), ~28.6 sample period

REG_ID = {"R1": 1, "R2": 2, "R3": 3, "R4": 4}

COND = {
    "R1": dict(color=[0.20, 0.45, 0.70, 0.85], gain=[0.6, 1.0, 1.5, 2.1],
               speed=[1.0, 1.0, 1.0, 1.0]),
    "R2": dict(color=[0.30] * 4, gain=[0.9, 1.0, 1.1, 1.2],
               speed=[0.80, 0.93, 1.07, 1.20]),
    "R3": dict(color=[0.30] * 4, gain=[0.9, 1.0, 1.1, 1.2],
               speed=[0.85, 0.95, 1.05, 1.15]),
    "R4": dict(color=[0.30] * 4, gain=None,  # gain tied to speed: g = s + 0.05
               speed=[0.85, 0.95, 1.05, 1.15]),
}

FAULT = {
    "R1": dict(dr=[0.0, 0.045, -0.07], domega=[0.0, 0.0, 0.0], imp=[0.0, 0.0, 0.0]),
    "R2": dict(dr=[0.0, 0.040, -0.06], domega=[0.0, 0.0, 0.0], imp=[0.0, 1.2, 2.4]),
    "R3": dict(dr=[0.0, 0.0, 0.0],
               domega=[0.0, 0.04 * np.pi, -0.04 * np.pi], imp=[0.0, 0.0, 0.0]),
    "R4": dict(ghost=[0.0, 0.05, -0.05]),
}


def params(regime, c, f):
    cond = COND[regime]
    s = cond["speed"][c]
    if regime == "R4":
        s_eff = s * (1.0 + FAULT["R4"]["ghost"][f])
        return dict(r=R0, omega=OMEGA0 * s_eff, gain=s_eff + 0.05,
                    color=cond["color"][c], imp_amp=0.0,
                    imp_period=(2.0 * np.pi) / (IMP_OMEGA0 * s))
    flt = FAULT[regime]
    return dict(
        r=R0 + flt["dr"][f],
        omega=(OMEGA0 + flt["domega"][f]) * s,
        gain=cond["gain"][c],
        color=cond["color"][c],
        imp_amp=flt["imp"][f],
        imp_period=(2.0 * np.pi) / (IMP_OMEGA0 * s),
    )


def _resonator(drive, r, omega):
    return lfilter([1.0], [1.0, -2.0 * r * np.cos(omega), r * r], drive)


def _colored(eps, a):
    return lfilter([1.0], [1.0, -a], eps)


def _impacts(L, period, amp, rng):
    if amp <= 0:
        return np.zeros(L)
    n = int(L / period) + 2
    times = (np.arange(n) * period + rng.uniform(0, period)
             + rng.normal(0.0, 0.02 * period, n))
    times = times[(times >= 0) & (times < L)].astype(int)
    x = np.zeros(L)
    x[times] += amp * (1.0 + 0.2 * rng.standard_normal(times.size))
    return x


def gen_window(regime, c, f, L, rng):
    p = params(regime, c, f)
    warm = 200
    eps = rng.standard_normal(L + warm)
    drive = p["gain"] * _colored(eps, p["color"])
    drive[warm:] += _impacts(L, p["imp_period"], p["imp_amp"], rng)
    y = _resonator(drive, p["r"], p["omega"])[warm:]
    return y + M_NOISE * rng.standard_normal(L)


def build_dataset(regime, L=1500, n_train_h=50, n_eval_h=30, n_fault=30, seed=2026):
    """Healthy windows: n_train_h per condition go to TRAIN (representation/geometry
    fitting); n_eval_h per condition go to EVAL. Faulty windows are EVAL only
    (open-world protocol: nothing about faults is used to build representations)."""
    Y, fault, cond, split = [], [], [], []
    for c in range(4):
        for f in range(3):
            n = (n_train_h + n_eval_h) if f == 0 else n_fault
            for i in range(n):
                ss = np.random.SeedSequence([seed, REG_ID[regime], c, f, i])
                rng = np.random.default_rng(ss)
                Y.append(gen_window(regime, c, f, L, rng))
                fault.append(f)
                cond.append(c)
                split.append("train" if (f == 0 and i < n_train_h) else "eval")
    return dict(Y=np.asarray(Y), fault=np.asarray(fault), cond=np.asarray(cond),
                train=np.asarray([s == "train" for s in split]),
                eval=np.asarray([s == "eval" for s in split]))
