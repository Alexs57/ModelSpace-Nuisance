"""Paderborn (KAT) bearing dataset loader.

Labels follow Lessmeier et al. (2016): K = healthy, KA = outer ring,
KI = inner ring (KB, both rings, is not used). 'real' = accelerated-lifetime
damage, 'artificial' = EDM/engraver/drilling damage. The four operating
conditions are the nuisance. Per-window means of the measured speed, torque
and force are also returned. The train/eval fields encode the fixed split of
exp02; later experiments build leave-one-bearing-out splits themselves.

Layout: <root>/<code>/<cond>_<code>_<idx>.mat (the extracted per-bearing
archives). Root defaults to data/paderborn; override with PADERBORN_ROOT.
"""
import os

import numpy as np
import scipy.io as sio

ROOT = os.environ.get("PADERBORN_ROOT", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "paderborn"))
CACHE = os.path.join(os.path.dirname(ROOT), "_cache")

HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
REAL_OR = ["KA04", "KA15", "KA16", "KA22", "KA30"]
REAL_IR = ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]
ART_OR = ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09"]
ART_IR = ["KI01", "KI03", "KI05", "KI07", "KI08"]
CONDS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
TRAIN_HEALTHY = ["K001", "K002", "K003"]

FS_VIB = 64000
FS_AUX = 4000


def _channels(path):
    m = sio.loadmat(path)
    key = [k for k in m if not k.startswith("__")][0]
    return {str(c["Name"][0]): np.asarray(c["Data"]).ravel()
            for c in m[key][0, 0]["Y"][0]}


def load(subset="real", win=16384, wins_per_file=8, files_per_cell=10):
    os.makedirs(CACHE, exist_ok=True)
    tag = f"v2_{subset}_w{win}_n{wins_per_file}x{files_per_cell}"
    cache = os.path.join(CACHE, f"cache_{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}

    if subset == "real":
        groups = [(HEALTHY, 0), (REAL_OR, 1), (REAL_IR, 2)]
    elif subset == "artificial":
        groups = [(HEALTHY, 0), (ART_OR, 1), (ART_IR, 2)]
    else:
        raise ValueError(subset)

    Y, fault, cond, bearing, train = [], [], [], [], []
    speed, torque, force = [], [], []
    codes = sorted({c for cs, _ in groups for c in cs})
    code_id = {c: i for i, c in enumerate(codes)}
    for cs, flabel in groups:
        for code in cs:
            for ci, cname in enumerate(CONDS):
                for idx in range(1, files_per_cell + 1):
                    path = os.path.join(ROOT, code, f"{cname}_{code}_{idx}.mat")
                    ch = _channels(path)
                    vib = ch["vibration_1"].astype(np.float32)
                    n = vib.size
                    n_aux = ch["speed"].size  # vib/aux length ratio varies per file
                    starts = np.linspace(0, n - win, wins_per_file).astype(int)
                    for s in starts:
                        w = vib[s:s + win]
                        if not np.isfinite(w).all():
                            continue
                        a0 = min(int(s / n * n_aux), n_aux - 1)
                        a1 = max(min(int((s + win) / n * n_aux), n_aux), a0 + 1)
                        Y.append(w)
                        fault.append(flabel)
                        cond.append(ci)
                        bearing.append(code_id[code])
                        train.append(flabel == 0 and code in TRAIN_HEALTHY)
                        speed.append(float(ch["speed"][a0:a1].mean()))
                        torque.append(float(ch["torque"][a0:a1].mean()))
                        force.append(float(ch["force"][a0:a1].mean()))
    out = dict(Y=np.asarray(Y, np.float32), fault=np.asarray(fault),
               cond=np.asarray(cond), bearing=np.asarray(bearing),
               train=np.asarray(train), eval=~np.asarray(train),
               speed=np.asarray(speed), torque=np.asarray(torque),
               force=np.asarray(force),
               codes=np.asarray(codes))
    np.savez(cache, **out)
    return out
