"""
Kernel SHAP: cost and stability against the number of samples (nsamples).

Question: Kernel SHAP (used for SVM and kNN) is a random approximation. A larger `nsamples` is
more accurate but slower. How does the time per explanation grow, and how stable is the
explanation when the same window is explained again with another random seed?

Protocol
  - train on fault size A (loads 0-2 + Normal loads 0-1), exactly as in cwru_severity_shift.py
  - explain NWIN fixed windows from the cross-size test set (size B, all loads + Normal loads 2-3),
    one window per call (the edge use case), for the class the model predicted
  - for each nsamples and each repeat r: np.random.seed(r), explain the same windows
  - cost      : median and p95 time per window
  - stability : between repeats (all pairs), mean per-window Spearman of the 16 SHAP values,
                Spearman of the global ranking (mean |SHAP| over windows), and how often the
                top-1 feature of a window is the same
  - error     : mean |phi - phi_ref| / mean |phi_ref|, where phi_ref = mean over repeats at the
                largest nsamples (a reference, not the truth)

Usage:
  python shap_nsamples.py <folder_with_mat_files> [--train 7] [--test 14] [--nwin 30]
         [--repeats 5] [--nsamples 100,500,2000] [--core 3] [--out nsamples_results.json]
Needs cwru_common.py in the same folder, shap, scikit-learn, scipy.
"""
import argparse
import itertools
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def env_info():
    return {"temp": sh("vcgencmd measure_temp"), "throttled": sh("vcgencmd get_throttled"),
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "clock_hz": sh("vcgencmd measure_clock arm")}


def make_models():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return {"SVM-RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
            "kNN5": make_pipeline(StandardScaler(), KNeighborsClassifier(5))}


def explain_class(sv, pred):
    """Return the (n_features,) SHAP vector of the predicted class for one window.
    Handles old shap (list of arrays per class) and new shap (array n x features x classes)."""
    if isinstance(sv, list):
        return np.asarray(sv[pred])[0]
    sv = np.asarray(sv)
    return sv[0, :, pred] if sv.ndim == 3 else sv[0]


def rank_corr(a, b):
    r = spearmanr(a, b)[0]
    return 0.0 if np.isnan(r) else float(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--train", type=int, default=7, help="training fault size in thousandths (7 = 0.007 in)")
    ap.add_argument("--test", type=int, default=14, help="cross-size test fault size")
    ap.add_argument("--nwin", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--nsamples", default="100,500,2000")
    ap.add_argument("--core", type=int, default=-1, help="pin to this CPU core (Linux only)")
    ap.add_argument("--out", default="nsamples_results.json")
    a = ap.parse_args()
    ns_list = [int(v) for v in a.nsamples.split(",")]

    if a.core >= 0 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {a.core})
    print("Loading SHAP (the first import can take a minute)...", flush=True)
    import shap

    d = C.load_windows(a.folder)
    X, y, size, load = d["X"], d["y"], d["size"], d["load"]
    normal = size == 0
    train = ((size == a.train) & (load <= 2)) | (normal & (load <= 1))
    test = (size == a.test) | (normal & (load >= 2))
    if train.sum() == 0 or test.sum() == 0:
        sys.exit(f"No windows for train size {a.train} or test size {a.test}. Found sizes: "
                 f"{sorted(set(size[size > 0].tolist()))}")
    rng = np.random.RandomState(0)
    bg = X[train][rng.choice(int(train.sum()), 50, replace=False)]
    Xt_all = X[test]
    # stratified-ish: fixed random windows of the cross-size test set
    idx = rng.choice(len(Xt_all), size=min(a.nwin, len(Xt_all)), replace=False)
    Xe = Xt_all[idx]

    out = {"env_before": env_info(), "python": platform.python_version(), "shap": shap.__version__,
           "train_size": a.train, "test_size": a.test, "nwin": len(Xe), "repeats": a.repeats,
           "nsamples": ns_list, "models": {}}
    print(f"train 0.{a.train:03d} in ({int(train.sum())} windows) -> explain {len(Xe)} windows of "
          f"0.{a.test:03d} in; repeats={a.repeats}; nsamples={ns_list}\n")

    for name, model in make_models().items():
        model.fit(X[train], y[train])
        pred = model.predict(Xe)
        f = model.predict_proba if hasattr(model, "predict_proba") else model.decision_function
        expl = shap.KernelExplainer(f, shap.kmeans(bg, 10))
        per_ns, raw = {}, {}
        for ns in ns_list:
            runs, times = [], []
            expl.shap_values(Xe[:1], nsamples=ns, silent=True)  # warm-up
            for r in range(a.repeats):
                np.random.seed(r)
                phi = np.zeros((len(Xe), len(C.FEATURE_NAMES)))
                for i in range(len(Xe)):
                    t0 = time.perf_counter_ns()
                    sv = expl.shap_values(Xe[i:i + 1], nsamples=ns, silent=True)
                    times.append((time.perf_counter_ns() - t0) / 1e6)
                    phi[i] = explain_class(sv, int(pred[i]))
                runs.append(phi)
            raw[ns] = np.array(runs)
            per_win, glob, top1 = [], [], []
            for r1, r2 in itertools.combinations(range(a.repeats), 2):
                per_win.append(np.mean([rank_corr(runs[r1][i], runs[r2][i]) for i in range(len(Xe))]))
                glob.append(rank_corr(np.abs(runs[r1]).mean(0), np.abs(runs[r2]).mean(0)))
                top1.append(float(np.mean(np.argmax(np.abs(runs[r1]), 1) == np.argmax(np.abs(runs[r2]), 1))))
            per_ns[ns] = {"ms_median": float(np.median(times)), "ms_p95": float(np.percentile(times, 95)),
                          "window_rank_corr": float(np.mean(per_win)), "global_rank_corr": float(np.mean(glob)),
                          "top1_same": float(np.mean(top1))}
            print(f"{name:8s} nsamples={ns:5d}  {per_ns[ns]['ms_median']:8.1f} ms (p95 {per_ns[ns]['ms_p95']:8.1f})  "
                  f"per-window rank corr {per_ns[ns]['window_rank_corr']:.3f}  "
                  f"global rank corr {per_ns[ns]['global_rank_corr']:.3f}  top-1 same {per_ns[ns]['top1_same']:.2f}",
                  flush=True)
        ref = raw[max(ns_list)].mean(0)
        scale = np.abs(ref).mean() + 1e-12
        smaller = [ns for ns in ns_list if ns != max(ns_list)]   # the reference itself is not scored
        for ns in smaller:
            per_ns[ns]["rel_error_vs_ref"] = float(np.mean(np.abs(raw[ns] - ref)) / scale)
        print(f"{name:8s} relative error vs reference (mean of {a.repeats} runs at nsamples={max(ns_list)}): " +
              ", ".join(f"{ns}: {per_ns[ns]['rel_error_vs_ref']:.3f}" for ns in smaller) + "\n")
        out["models"][name] = {str(k): v for k, v in per_ns.items()}

    out["env_after"] = env_info()
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("env before:", out["env_before"])
    print("env after: ", out["env_after"])
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
