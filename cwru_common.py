"""
Shared helpers for the CWRU experiments (12 kHz drive-end data).

File names accepted (extension and a trailing ".txt" are ignored):
  Normal_<load>            e.g. Normal_0
  IR007_<load>             inner race, 0.007 in     (also IR014_, IR021_ ...)
  B007_<load>              ball fault               (also B014_, B021_ ...)
  OR007@6_<load>  or  OR007_6_<load>   outer race centered at 6:00 (also OR014@6_ ...)
Other outer-race positions (@3, @12) are ignored on purpose.
"""
import glob
import os
import re

import numpy as np
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

FS = 12000
WIN = 2048
HOP = 2048  # non-overlapping windows
CLASS_NAMES = ["Normal", "InnerRace", "Ball", "OuterRace@6"]
PREFIX = {"Normal": 0, "IR": 1, "B": 2, "OR": 3}
NAME_RE = re.compile(r"^(Normal|IR|B|OR)(\d{3})?(?:[@_]?6)?_(\d)(?!\d)")

FEATURE_NAMES = ["rms", "std", "peak", "ptp", "crest", "kurtosis", "skew", "shape",
                 "spec_centroid", "spec_spread", "peak_freq", "spec_entropy",
                 "band0", "band1", "band2", "band3"]


def parse_name(base):
    """Return (class, fault_size_in_thousandths or None, load_hp) or None."""
    m = NAME_RE.match(base)
    if not m:
        return None
    prefix, size, load = m.group(1), m.group(2), int(m.group(3))
    if prefix == "Normal":
        return (0, None, load) if not size else None
    return (PREFIX[prefix], int(size), load) if size else None


def find_files(folder, sizes=None):
    """List of (path, cls, size, load). `sizes` = allowed fault sizes (ints), Normal always kept."""
    seen, out = set(), []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        parsed = parse_name(os.path.basename(path))
        if parsed is None:
            continue
        cls, size, load = parsed
        if sizes is not None and size is not None and size not in sizes:
            continue
        key = (cls, size, load)
        if key in seen:  # duplicate download such as "B007_0 (1).mat"
            continue
        seen.add(key)
        out.append((path, cls, size, load))
    return sorted(out, key=lambda t: (t[1], t[2] or 0, t[3]))


def load_de(path):
    d = loadmat(path)
    key = [k for k in d if k.endswith("DE_time")][0]
    return d[key].ravel().astype(np.float64)


def features(w):
    """16 cheap, interpretable features per window."""
    w = w - w.mean()
    rms = np.sqrt(np.mean(w ** 2))
    peak = np.max(np.abs(w))
    mean_abs = np.mean(np.abs(w))
    td = [rms, w.std(), peak, np.ptp(w), peak / rms, kurtosis(w), skew(w), rms / mean_abs]
    P = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2
    f = np.fft.rfftfreq(len(w), 1 / FS)
    tot = P.sum() + 1e-12
    centroid = (f * P).sum() / tot
    spread = np.sqrt((((f - centroid) ** 2) * P).sum() / tot)
    peakf = f[np.argmax(P)]
    pn = P / tot
    entropy = -(pn * np.log(pn + 1e-12)).sum()
    be = [b.sum() / tot for b in np.array_split(P, 4)]
    return np.array(td + [centroid, spread, peakf, entropy] + be)


def load_windows(folder, sizes=None, with_raw=False):
    """Slice every recording into windows. Returns dict of arrays (size 0 = Normal)."""
    X, y, size, load, rec, raw = [], [], [], [], [], []
    for r, (path, cls, sz, ld) in enumerate(find_files(folder, sizes)):
        sig = load_de(path)
        for s in range(0, len(sig) - WIN + 1, HOP):
            w = sig[s:s + WIN]
            X.append(features(w))
            y.append(cls)
            size.append(0 if sz is None else sz)
            load.append(ld)
            rec.append(r)
            if with_raw:
                raw.append(w.astype(np.float32))
    out = dict(X=np.array(X), y=np.array(y), size=np.array(size),
               load=np.array(load), rec=np.array(rec))
    if with_raw:
        out["raw"] = np.array(raw)
    return out
