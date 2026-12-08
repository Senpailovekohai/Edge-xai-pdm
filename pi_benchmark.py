"""
Edge benchmark for the CWRU feature-based classifiers (run it on the Raspberry Pi 5).

Step 1 (laptop or Pi):  python pi_benchmark.py train   <folder_with_mat_files> <outdir>
Step 2 (on the Pi):     python pi_benchmark.py measure <outdir> [--runs 1000] [--warmup 50] [--shap-runs 30]
                                                          [--repeats 3] [--core 3]

Each model is measured in its OWN fresh process that only loads the pickled model, so the memory
figures describe deployment, not training. Per model it reports:
  model_kb          size of the pickled model
  features_ms       time to compute the 16 features from one raw 2048-sample window (median / p95)
  predict_ms        time for one-window prediction (median / p95)
  total_ms          features + predict, measured together (median / p95)
  duty_pct          CPU time per window / window length (170.7 ms at 12 kHz) = share of ONE core
                    needed to keep up with the live signal
  rss_base_mb       process memory after the libraries are imported, before the model is loaded
  rss_model_mb      extra memory after loading the model
  rss_peak_mb       peak memory of the process (ru_maxrss) after inference
  SHAP columns      only if `shap` is installed: explainer build time, per-window SHAP time
                    (median / p95) and peak memory after SHAP. Tree models use TreeExplainer;
                    SVM and kNN use KernelExplainer (slow by design: that is a finding).
Every model is measured --repeats times (default 3), each time in a fresh process pinned to one CPU core
(--core, default 3; use --core -1 for no pinning). The table shows the median over repeats, and total_spread
shows min-max of the per-repeat median total time. With one core pinned, duty_pct is the share of that core.
The script also records Python and library versions, CPU governor, clock, temperature and the throttle flag
(vcgencmd) before and after, in results.json. Before the final run set the governor:
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
Needs cwru_common.py in the same folder. Results are also written to <outdir>/results.json.
"""
import json
import os
import pickle
try:
    import resource          # Linux/macOS only (the Pi has it); on Windows memory columns show nan
except ImportError:
    resource = None
import subprocess
import sys
import time

import numpy as np

import cwru_common as C

WINDOW_MS = C.WIN / C.FS * 1000.0


def make_models():
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    m = {
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
        "kNN5": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "HistGB": HistGradientBoostingClassifier(max_iter=100, random_state=0),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=4, random_state=0, verbosity=0)
    except Exception:
        pass
    return m


def vmrss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def peak_mb():
    if resource is None:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # KB on Linux


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def env_info():
    import platform
    from importlib import metadata
    def ver(p):
        try:
            return metadata.version(p)
        except Exception:
            return "n/a"
    gov = "n/a"
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            gov = f.read().strip()
    except OSError:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{p: ver(p) for p in ("numpy", "scipy", "scikit-learn", "xgboost", "shap")},
            "governor": gov, "temp": sh(["vcgencmd", "measure_temp"]),
            "throttled": sh(["vcgencmd", "get_throttled"]), "arm_clock": sh(["vcgencmd", "measure_clock", "arm"])}


def pct(a, q):
    return float(np.percentile(a, q))


def do_train(folder, outdir):
    os.makedirs(outdir, exist_ok=True)
    d = C.load_windows(folder, sizes={7}, with_raw=True)
    if len(d["X"]) == 0:
        sys.exit("No CWRU files found. Check the file names (see cwru_common.py).")
    X, y = d["X"], d["y"]
    for name, model in make_models().items():
        model.fit(X, y)
        with open(os.path.join(outdir, f"{name}.pkl"), "wb") as f:
            pickle.dump(model, f)
        print(f"trained {name}")
    rng = np.random.RandomState(0)
    idx = rng.choice(len(X), size=min(300, len(X)), replace=False)
    np.save(os.path.join(outdir, "raw_windows.npy"), d["raw"][idx])
    np.save(os.path.join(outdir, "features.npy"), X[idx])
    np.save(os.path.join(outdir, "background.npy"), X[rng.choice(len(X), 50, replace=False)])
    print(f"saved models and {len(idx)} sample windows to {outdir}")


def explain_stats(name, model, outdir, shap_runs, res):
    """SHAP timing; every failure is recorded, never fatal."""
    try:
        import shap
    except Exception:
        res["shap"] = "shap not installed"
        return
    feats = np.load(os.path.join(outdir, "features.npy"))
    bg = np.load(os.path.join(outdir, "background.npy"))
    try:
        t0 = time.perf_counter()
        if name in ("RandomForest", "XGBoost", "HistGB"):
            expl = shap.TreeExplainer(model)
            call = lambda x: expl.shap_values(x)
        else:
            f = model.predict_proba if hasattr(model, "predict_proba") else model.decision_function
            expl = shap.KernelExplainer(f, shap.kmeans(bg, 10))
            call = lambda x: expl.shap_values(x, nsamples=100, silent=True)
        res["shap_build_ms"] = (time.perf_counter() - t0) * 1000
        call(feats[:1])                                     # warm-up
        ts = []
        for i in range(shap_runs):
            x = feats[i % len(feats)][None, :]
            t0 = time.perf_counter_ns()
            call(x)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        res["shap_ms_median"], res["shap_ms_p95"] = pct(ts, 50), pct(ts, 95)
        res["shap_rss_peak_mb"] = peak_mb()
    except Exception as e:                                  # e.g. explainer does not support the model
        res["shap"] = f"failed: {type(e).__name__}: {e}"[:160]


def do_one(outdir, name, runs, warmup, shap_runs, core=-1):
    if core >= 0 and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {core})
        except OSError as e:
            print(f"could not pin to core {core}: {e}", file=sys.stderr)
    import sklearn.ensemble, sklearn.svm, sklearn.neighbors, sklearn.pipeline, sklearn.preprocessing  # noqa
    try:
        import xgboost  # noqa
    except Exception:
        pass
    raw = np.load(os.path.join(outdir, "raw_windows.npy")).astype(np.float64)
    res = {"model": name, "rss_base_mb": vmrss_mb()}
    with open(os.path.join(outdir, f"{name}.pkl"), "rb") as f:
        raw_bytes = f.read()
    model = pickle.loads(raw_bytes)
    res["model_kb"] = len(raw_bytes) / 1024.0
    res["rss_model_mb"] = vmrss_mb() - res["rss_base_mb"]
    ft, pt, tt, cpu = [], [], [], []
    for i in range(warmup + runs):
        w = raw[i % len(raw)]
        c0 = time.process_time()
        t0 = time.perf_counter_ns()
        x = C.features(w)
        t1 = time.perf_counter_ns()
        model.predict(x[None, :])
        t2 = time.perf_counter_ns()
        c1 = time.process_time()
        if i >= warmup:
            ft.append((t1 - t0) / 1e6); pt.append((t2 - t1) / 1e6); tt.append((t2 - t0) / 1e6)
            cpu.append((c1 - c0) * 1000)
    res.update(features_ms_median=pct(ft, 50), features_ms_p95=pct(ft, 95),
               predict_ms_median=pct(pt, 50), predict_ms_p95=pct(pt, 95),
               total_ms_median=pct(tt, 50), total_ms_p95=pct(tt, 95),
               duty_pct=float(np.mean(cpu)) / WINDOW_MS * 100, rss_peak_mb=peak_mb())
    if shap_runs > 0:
        explain_stats(name, model, outdir, shap_runs, res)
    print("RESULT " + json.dumps(res))


def do_measure(outdir, runs, warmup, shap_runs, repeats, core):
    names = sorted(f[:-4] for f in os.listdir(outdir) if f.endswith(".pkl"))
    env_before = env_info()
    print("environment:", json.dumps(env_before, indent=1))
    per_model = {n: [] for n in names}
    for rep in range(repeats):
        for name in names:
            print(f"repeat {rep + 1}/{repeats}: measuring {name} ...", flush=True)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "_one", outdir, name,
                                str(runs), str(warmup), str(shap_runs), str(core)],
                               capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print(f"  failed: {p.stderr[-300:]}")
                continue
            per_model[name].append(json.loads(line[0][7:]))
    env_after = env_info()
    rows = []
    for name in names:
        rs = per_model[name]
        if not rs:
            continue
        agg = {"model": name, "repeats": len(rs)}
        for k in rs[0]:
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
            if k != "model" and vals and len(vals) == len(rs):
                agg[k] = float(np.median(vals))
            elif k != "model":
                agg[k] = rs[0][k]
        agg["total_spread"] = "%.2f-%.2f" % (min(r["total_ms_median"] for r in rs),
                                              max(r["total_ms_median"] for r in rs))
        rows.append(agg)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump({"env_before": env_before, "env_after": env_after, "core": core, "repeats": repeats,
                   "summary": rows, "all_runs": per_model}, f, indent=2)
    hdr = ["model", "model_kb", "features_ms_median", "predict_ms_median", "predict_ms_p95",
           "total_ms_median", "total_ms_p95", "total_spread", "duty_pct", "rss_base_mb", "rss_model_mb", "rss_peak_mb"]
    print("\n" + " | ".join(hdr))
    for r in rows:
        print(" | ".join(f"{r[h]:.2f}" if isinstance(r[h], float) else str(r[h]) for h in hdr))
    print("\nSHAP:")
    for r in rows:
        if "shap_ms_median" in r:
            print(f"  {r['model']:13s} build {r['shap_build_ms']:.1f} ms | per window median "
                  f"{r['shap_ms_median']:.1f} ms, p95 {r['shap_ms_p95']:.1f} ms | peak {r['shap_rss_peak_mb']:.0f} MB")
        else:
            print(f"  {r['model']:13s} {r.get('shap', 'not run')}")
    print(f"\nWindow length is {WINDOW_MS:.1f} ms; duty_pct is the share of the pinned core (core {core}) needed in real time.")
    print("before:", env_before["temp"], env_before["throttled"], env_before["governor"], env_before["arm_clock"])
    print("after: ", env_after["temp"], env_after["throttled"], env_after["governor"], env_after["arm_clock"])
    print(f"Saved {os.path.join(outdir, 'results.json')}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = lambda flag, default: int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
    if cmd == "train" and len(sys.argv) >= 4:
        do_train(sys.argv[2], sys.argv[3])
    elif cmd == "measure" and len(sys.argv) >= 3:
        do_measure(sys.argv[2], arg("--runs", 1000), arg("--warmup", 50), arg("--shap-runs", 30),
                   arg("--repeats", 3), arg("--core", 3))
    elif cmd == "_one":
        do_one(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]),
               int(sys.argv[7]) if len(sys.argv) > 7 else -1)
    else:
        print(__doc__)
