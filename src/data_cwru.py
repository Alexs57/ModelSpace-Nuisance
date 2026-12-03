"""CWRU bearing dataset loader (12 kHz drive-end files).

One physical machine, so there is no unit dimension. Conditions are the four
motor loads (0-3 hp). The drive-end bearing is an SKF 6205-2RS: BPFO ~ 3.585,
BPFI ~ 5.415, 2xBSF ~ 4.713, FTF ~ 0.398 orders (9 balls, d/D ~ 0.2034).

Layout: <root>/<file_number>.mat as downloaded from the CWRU Bearing Data
Center. Root defaults to data/cwru; override with CWRU_ROOT.
"""
import os

import numpy as np
import scipy.io as sio

ROOT = os.environ.get("CWRU_ROOT", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "cwru"))

BPFO, BPFI, BSF2, FTF = 3.585, 5.415, 4.713, 0.3983
FS = 12000

# label: 0 normal, 1 outer race (@6:00 centered), 2 inner race, 3 ball
IDMAP = {}
for load, fid in enumerate([97, 98, 99, 100]):
    IDMAP[fid] = (0, load, "000")
for size, ids in (("007", [130, 131, 132, 133]), ("014", [197, 198, 199, 200]),
                  ("021", [234, 235, 236, 237])):
    for load, fid in enumerate(ids):
        IDMAP[fid] = (1, load, size)
for size, ids in (("007", [105, 106, 107, 108]), ("014", [169, 170, 171, 172]),
                  ("021", [209, 210, 211, 212])):
    for load, fid in enumerate(ids):
        IDMAP[fid] = (2, load, size)
for size, ids in (("007", [118, 119, 120, 121]), ("014", [185, 186, 187, 188]),
                  ("021", [222, 223, 224, 225])):
    for load, fid in enumerate(ids):
        IDMAP[fid] = (3, load, size)

# measured shaft speed (rpm) listed per file; files 98 and 99 list none
RPM = {97: 1796, 100: 1725,
       105: 1797, 106: 1772, 107: 1748, 108: 1721,
       118: 1796, 119: 1772, 120: 1748, 121: 1722,
       130: 1796, 131: 1773, 132: 1750, 133: 1725,
       169: 1796, 170: 1774, 171: 1752, 172: 1728,
       185: 1796, 186: 1772, 187: 1749, 188: 1724,
       197: 1796, 198: 1772, 199: 1749, 200: 1723,
       209: 1797, 210: 1774, 211: 1752, 212: 1728,
       222: 1796, 223: 1774, 224: 1754, 225: 1729,
       234: 1796, 235: 1771, 236: 1748, 237: 1721}


def load_records():
    """Returns list of dicts: id, label, load, size, rpm, y (DE channel)."""
    out = []
    for fid, (label, load, size) in sorted(IDMAP.items()):
        m = sio.loadmat(os.path.join(ROOT, f"{fid}.mat"))
        key = [k for k in m if k.endswith("_DE_time")][0]
        y = np.asarray(m[key], np.float64).ravel()
        out.append(dict(id=fid, label=label, load=load, size=size,
                        rpm=float(RPM.get(fid, np.nan)), y=y))
    return out
