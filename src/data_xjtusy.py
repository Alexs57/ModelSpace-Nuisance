"""XJTU-SY run-to-failure bearing dataset (Wang, Lei, Li, Li; IEEE
Trans. Reliability 2018, DOI 10.1109/TR.2018.2882682).

15 bearings x 3 conditions (2100rpm/12kN, 2250rpm/11kN, 2400rpm/10kN),
sampled 1.28 s (32768 pts) at 25.6 kHz once per minute until amplitude
exceeded 10x the healthy maximum. CSV: col0 horizontal, col1 vertical.
Fault elements are taken from Table 2 of the dataset documentation.

Bearing LDK UER204: 8 balls, d=7.92 mm, D=34.55 mm, contact angle 0.
Fault orders (x shaft rate): BPFO 3.083, BPFI 4.917, FTF 0.3854,
2xBSF 4.132.

Layout: <root>/<condition>/<bearing>/<i>.csv, e.g. 35Hz12kN/Bearing1_1/1.csv.
Root defaults to data/xjtu-sy; override with XJTU_ROOT. The first call caches
each bearing's horizontal channel as float32 .npy next to the root.
"""
import os

import numpy as np

ROOT = os.environ.get("XJTU_ROOT", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "xjtu-sy"))
CACHE = os.path.join(os.path.dirname(ROOT), "cache_npy")

FS = 25600.0
CONDS = {0: ("35Hz12kN", 35.0), 1: ("37.5Hz11kN", 37.5),
         2: ("40Hz10kN", 40.0)}
BPFO, BPFI, FTF, BSF2 = 3.083, 4.917, 0.3854, 4.132

# (cond, name, n_files, fault) - fault in {OR, IR, CAGE, IR+OR, MIX}
BEARINGS = [
    (0, "Bearing1_1", 123, "OR"),
    (0, "Bearing1_2", 161, "OR"),
    (0, "Bearing1_3", 158, "OR"),
    (0, "Bearing1_4", 122, "CAGE"),
    (0, "Bearing1_5", 52, "IR+OR"),
    (1, "Bearing2_1", 491, "IR"),
    (1, "Bearing2_2", 161, "OR"),
    (1, "Bearing2_3", 533, "CAGE"),
    (1, "Bearing2_4", 42, "OR"),
    (1, "Bearing2_5", 339, "OR"),
    (2, "Bearing3_1", 2538, "OR"),
    (2, "Bearing3_2", 2496, "MIX"),
    (2, "Bearing3_3", 371, "IR"),
    (2, "Bearing3_4", 1515, "IR"),
    (2, "Bearing3_5", 114, "OR"),
]


def load_bearing(cond, name, n_files):
    """Return (n_files, 32768) float32 horizontal vibration."""
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, f"{name}.npy")
    if os.path.exists(cpath):
        Y = np.load(cpath)
        if Y.shape[0] == n_files:
            return Y
    folder = os.path.join(ROOT, CONDS[cond][0], name)
    Y = np.empty((n_files, 32768), np.float32)
    for i in range(n_files):
        Y[i] = np.loadtxt(os.path.join(folder, f"{i + 1}.csv"),
                          delimiter=",", skiprows=1, usecols=0,
                          dtype=np.float32)
    np.save(cpath, Y)
    return Y


if __name__ == "__main__":
    for c, nm, nf, flt in BEARINGS:
        Y = load_bearing(c, nm, nf)
        print(f"{nm}: {Y.shape} {flt} rms0={np.sqrt((Y[0]**2).mean()):.3f}"
              f" rms-1={np.sqrt((Y[-1]**2).mean()):.3f}", flush=True)
