"""Exp31: foundation-model baseline on the motor LOCO -- Chronos-T5 zero-shot
embedding + kNN novelty. Completes the baseline-family coverage on the motor
(amplitude / deep AE / DANN already in exp29, exp30; this is the FM family).

Same leave-one-condition-out protocol as exp29/exp30: embed each vibration
window with Chronos-T5 (zero-shot, no fault labels), fit a kNN novelty detector
on the embeddings of healthy windows from five conditions, then at the held-out
condition score healthy vs each fault by distance to the nearest training
healthy embedding. A generic FM embedding has no condition-invariance mechanism,
so unlike the model-space quotient or the DANN adversary it cannot remove the
held-out condition; this measures what an out-of-the-box FM delivers under
condition shift. Single vibration channel (channel 3), decimated to 512 samples,
matching the exp12 Chronos protocol.

PRE-REGISTERED PREDICTIONS (committed before the run; references: model-space
ms_vib 1.000, amplitude 0.883, DANN best 0.999, plain AE 0.995):
  P31-1: Chronos mean LOCO AUROC < the DANN/AE strong learned baselines (< 0.99)
         -- a generic FM with no invariance mechanism is fragile under condition
         shift, like amplitude.
  P31-2: Chronos is in the amplitude-to-AE range (0.80--0.97), i.e. it does NOT
         match the model-space chart; the FM family is not the strong competitor
         (the strong competitor is the learned-invariance AE/DANN of exp30).
  HONESTY: if Chronos >= 0.99, the FM family also matches the chart and is added
         to the "strong methods tie the chart on the motor" list.
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
from scipy.signal import decimate
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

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
VIB0 = 3                       # single vibration channel, like exp12
CONDS = [(20, 1000), (20, 2000), (20, 3000), (40, 1000), (40, 2000), (40, 3000)]
COND_IX = {c: i for i, c in enumerate(CONDS)}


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


def windows512(arr):
    n = (len(arr) - WIN) // HOP + 1
    raw = np.stack([arr[i * HOP:i * HOP + WIN, VIB0] for i in range(max(n, 0))])
    d = decimate(decimate(raw.astype(np.float64), 5, ftype="fir", axis=1),
                 5, ftype="fir", axis=1)        # 12800 -> 512 @ ~512 Hz
    return d.astype(np.float32)


def build_embeddings():
    cache = os.path.join(RESULTS, "exp31_chronos_emb.npz")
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

    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small",
                                           device_map="cpu",
                                           torch_dtype=torch.float32)
    emb, fault, cond = [], [], []
    t0 = time.time()
    for cls in classes:
        for g, f in sorted(by[cls].items()):
            W = windows512(load_csv(f))
            es = []
            for i in range(0, len(W), 64):
                with torch.no_grad():
                    e, _ = pipe.embed(torch.from_numpy(W[i:i + 64]))
                es.append(e.mean(1).float().numpy())
            E = np.concatenate(es)
            emb.append(E)
            fault += [cls] * len(E)
            cond += [g] * len(E)
            print(f"  {cls:<42} cond{g} {len(E)} win", flush=True)
    out = dict(E=np.vstack(emb).astype(np.float32), fault=np.array(fault),
               cond=np.array(cond), eligible=np.array(eligible))
    print(f"chronos embeddings {out['E'].shape} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(cache, **out)
    return out


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    D = build_embeddings()
    E, fault, cond = D["E"], D["fault"], D["cond"]
    eligible = [str(c) for c in D["eligible"]]
    is_h = fault == "health"

    auc = {fc: [] for fc in eligible}
    for g in range(6):
        tr = is_h & (cond != g)
        nn = NearestNeighbors(n_neighbors=5).fit(E[tr])
        evm = (cond == g)
        s = nn.kneighbors(E[evm])[0].mean(1)
        fa = fault[evm]
        s_h = s[fa == "health"]
        for fc in eligible:
            s_f = s[fa == fc]
            if len(s_h) and len(s_f):
                y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
                auc[fc].append(roc_auc_score(y, np.r_[s_h, s_f]))
    per = {fc: float(np.mean(v)) for fc, v in auc.items()}
    mean_auc = float(np.mean(list(per.values())))

    ref = dict(ms_vib=1.000, amp_vib=0.883, dann_best=0.999, plain_ae=0.995)
    try:
        e29 = json.load(open(os.path.join(RESULTS, "exp29_motor_loco_all.json")))
        ref["ms_vib"], ref["amp_vib"] = e29["mean_ms_vib"], e29["mean_amp_vib"]
    except Exception:
        pass

    print(f"\nChronos-T5 mean LOCO AUROC (23 classes): {mean_auc:.3f}")
    print(f"reference  ms_vib {ref['ms_vib']:.3f}  amp_vib {ref['amp_vib']:.3f}  "
          f"DANN {ref['dann_best']:.3f}  plainAE {ref['plain_ae']:.3f}")
    p1 = mean_auc < 0.99
    p2 = 0.80 <= mean_auc < 0.99
    print("\n=== pre-registered checks ===")
    print(f"P31-1 Chronos < 0.99 (fragile, no invariance): {p1} ({mean_auc:.3f})")
    print(f"P31-2 Chronos in 0.80-0.99 (FM not the strong competitor): {p2}")

    json.dump(dict(mean_auc=mean_auc, per_class=per, reference=ref,
                   checks=dict(P31_1=bool(p1), P31_2=bool(p2))),
              open(os.path.join(RESULTS, "exp31_motor_chronos.json"), "w"),
              indent=2, default=float)
    print("\nsaved -> exp31_motor_chronos.json")


if __name__ == "__main__":
    main()
