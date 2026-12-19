r"""
Paderborn (PU) bearing data -> a small feature file.

Reads every vibration recording (.mat) found under one or more folders, cuts the 64 kHz vibration signal
into non-overlapping windows (by default resampled to 12 kHz, 2048 samples = 170.7 ms, exactly like CWRU; with --rate 64000 the native rate and 8192 samples), computes the same 16 features as for CWRU, and
saves one compact file (pu_features.npz, a few MB) that can be uploaded or analysed on any machine.

File names look like  N15_M07_F10_KA04_1.mat  =  <condition>_<bearing>_<run>.mat
  condition: N = speed (rpm/100), M = load torque (Nm x 10), F = radial force (N / 100)
  bearing:   K001..K006 healthy,  KA.. outer-ring damage,  KI.. inner-ring damage
A prefix such as "cada065e-" added by a download or upload is ignored. Bearings with combined or
other damage (for example KB..) are skipped.

Usage (Windows):   py pu_extract.py "C:\path\to\PU data folder" --out pu_features.npz
Needs cwru_common.py in the same folder.  Several folders can be given.
"""
import argparse
import glob
import os
import re
import sys
import time

import numpy as np
from math import gcd
from scipy.io import loadmat
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C

PU_FS = 64000
NAME = re.compile(r"^(?:[0-9a-fA-F]{8}-)?(N\d{2}_M\d{2}_F\d{2})_(K[A-Z]?\d{2,3})_(\d+)\.mat$", re.I)
CLASS = {"Normal": 0, "InnerRace": 1, "OuterRace": 2}


def bearing_class(code):
    code = code.upper()
    if re.fullmatch(r"K00[1-6]", code):
        return CLASS["Normal"]
    if code.startswith("KI"):
        return CLASS["InnerRace"]
    if code.startswith("KA"):
        return CLASS["OuterRace"]
    return None            # KB (ball), mixed damage, ... are not used


def vibration(path):
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    key = [k for k in m if not k.startswith("__")][0]
    for y in m[key].Y:
        if str(y.Name) == "vibration_1":
            return np.asarray(y.Data, dtype=np.float64).ravel()
    raise ValueError("no vibration_1 channel in " + path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="pu_features.npz")
    ap.add_argument("--rate", type=int, default=12000, choices=[12000, 64000],
                    help="12000 (default): resample to 12 kHz and use 2048-sample windows, the same 0.17 s window "
                         "and frequency range as CWRU. 64000: keep the native rate, 8192-sample windows.")
    a = ap.parse_args()
    C.FS = a.rate          # the feature code reads the sampling rate from this module variable
    WIN = 2048 if a.rate == 12000 else 8192
    g = gcd(a.rate, PU_FS)
    files, seen = [], set()
    for f in a.folders:
        for p in sorted(glob.glob(os.path.join(f, "**", "*.mat"), recursive=True)):
            m = NAME.match(os.path.basename(p))
            if not m:
                continue
            cond, bearing, run = m.group(1).upper(), m.group(2).upper(), int(m.group(3))
            cls = bearing_class(bearing)
            key = (cond, bearing, run)
            if cls is None or key in seen:
                continue
            seen.add(key)
            files.append((p, cond, bearing, run, cls))
    if not files:
        sys.exit("No usable files found. File names must look like N15_M07_F10_KA04_1.mat")
    print(f"{len(files)} recordings; bearings: {sorted({f[2] for f in files})}; conditions: {sorted({f[1] for f in files})}", flush=True)
    X, y, bearing, cond, run, rec = [], [], [], [], [], []
    t0 = time.time()
    for r, (p, c, b, ru, cls) in enumerate(files):
        try:
            sig = vibration(p)
            if a.rate != PU_FS:
                sig = resample_poly(sig, a.rate // g, PU_FS // g)
        except Exception as e:
            print("  skipped", os.path.basename(p), e)
            continue
        for s in range(0, len(sig) - WIN + 1, WIN):
            X.append(C.features(sig[s:s + WIN]))
            y.append(cls); bearing.append(b); cond.append(c); run.append(ru); rec.append(r)
        if (r + 1) % 20 == 0 or r + 1 == len(files):
            print(f"  {r + 1}/{len(files)} files  [{time.time() - t0:.0f}s]", flush=True)
    np.savez_compressed(a.out, X=np.array(X), y=np.array(y), bearing=np.array(bearing), cond=np.array(cond),
                        run=np.array(run), rec=np.array(rec), feature_names=np.array(C.FEATURE_NAMES),
                        win=WIN, fs=a.rate)
    print(f"saved {a.out}: {len(y)} windows from {len(set(rec))} recordings")
    for b in sorted(set(bearing)):
        print("  ", b, int(sum(1 for q in bearing if q == b)), "windows")


if __name__ == "__main__":
    main()
