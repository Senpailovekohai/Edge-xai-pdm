"""
Descriptive statistics of the CWRU windows used in the study (class distribution and feature ranges).
Usage:  py dataset_overview.py data --out dataset_overview.json
Needs cwru_common.py in the same folder. Paste the whole printed output back into the chat.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C

ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--out", default="dataset_overview.json")
a = ap.parse_args()
d = C.load_windows(a.folder)
X, y, size, load = d["X"], d["y"], d["size"], d["load"]
rec = d.get("rec")
sizes = sorted(set(size[size > 0].tolist()))
print(f"total windows: {len(X)}; fault sizes (thousandths of an inch): {sizes}")
out = {"total_windows": int(len(X)), "windows": {}, "recordings": {}, "features": {}}
print("\nA) Windows per class (columns: Normal, then each fault size)")
cols = [("Normal", size == 0)] + [(f"0.{s:03d} in", size == s) for s in sizes]
print("class".ljust(14) + "".join(n.rjust(12) for n, _ in cols) + "total".rjust(10))
for c, name in enumerate(C.CLASS_NAMES):
    row = [int(((y == c) & m).sum()) for _, m in cols]
    print(name.ljust(14) + "".join(str(v).rjust(12) for v in row) + str(sum(row)).rjust(10))
    out["windows"][name] = dict(zip([n for n, _ in cols], row))
print("\nB) Windows per load (0-3 HP), all classes and sizes:", [int((load == l).sum()) for l in range(4)])
if rec is not None:
    print("recordings:", len(set(rec.tolist())))
    out["recordings_total"] = len(set(rec.tolist()))
print("\nC) Feature ranges over all windows (min / 5% / median / 95% / max)")
for i, n in enumerate(C.FEATURE_NAMES):
    q = np.percentile(X[:, i], [0, 5, 50, 95, 100])
    print(n.ljust(14) + "".join(f"{v:14.4g}" for v in q))
    out["features"][n] = [float(v) for v in q]
print("\nD) Median of RMS and kurtosis per class")
for c, name in enumerate(C.CLASS_NAMES):
    m = y == c
    print(name.ljust(14), "RMS", f"{np.median(X[m, C.FEATURE_NAMES.index('rms')]):.4g}", "kurtosis", f"{np.median(X[m, C.FEATURE_NAMES.index('kurtosis')]):.4g}")
    out.setdefault("medians", {})[name] = {"rms": float(np.median(X[m, 0])), "kurtosis": float(np.median(X[m, C.FEATURE_NAMES.index('kurtosis')]))}
json.dump(out, open(a.out, "w"), indent=2); print(f"\nsaved {a.out}")
