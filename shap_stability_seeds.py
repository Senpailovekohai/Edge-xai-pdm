"""
Shift study with SEVERAL SEEDS, all five models, and a fault-size-only pool  (v4).

What this adds to shap_stability.py (v3), which the report used
  1. Several seeds. A seed changes: the random_state of each model, which windows are drawn into each pool,
     the Kernel SHAP background and its random sampling, and the bootstrap. Results are reported as mean, sd,
     min and max over seeds, so a claim can say "in 10 of 10 seeds".
  2. SVM-RBF and kNN (k=5) with Kernel SHAP, next to RF, XGBoost and HistGB with TreeSHAP.
     Kernel SHAP is slow, so it uses fewer windows per pool (--kernel-windows) and fewer seeds (--kernel-seeds).
  3. A fourth pool 'shifted (loads 0-2)': fault size B at the loads that were used in training (0 to 2).
     In this pool the fault size is the main thing that differs; it answers the limitation "fault size alone
     was not tested on seen loads". (Normal windows come from load 3, because the Normal recordings of the
     training loads are in the training set and may not be reused.)

Protocol is unchanged (no recording is in both train and test)
  train          : fault size A at loads 0-2  +  Normal loads 0-1
  in-domain pool : size A at load 3           +  Normal load 2
  shifted pools  : size B (all loads | load 3 | loads 0-2)  +  Normal load 3

Usage
  python shap_stability_seeds.py <folder_with_mat_files> --seeds 10 --out seeds_tree.json
  python shap_stability_seeds.py <folder> --models SVM-RBF,kNN5 --seeds 3 --kernel-windows 150 --nsamples 500 --out seeds_kernel.json
Options: --models  (default RandomForest,XGBoost,HistGB)   --max-windows 400   --kernel-windows 150
         --nsamples 500   --boot 200   --sizes 7,14,21
Needs cwru_common.py and shap_stability.py in the same folder, plus shap, scikit-learn, scipy, xgboost.
Seed 0 uses the same pool-sampling seed (1000*A + B) as shap_stability.py.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C
import shap_stability as S

warnings.filterwarnings("ignore")
NC = len(C.CLASS_NAMES)
TREE = {"RandomForest", "XGBoost", "HistGB"}
POOLS = ["in-domain", "shifted (all loads)", "shifted (load 3)", "shifted (loads 0-2)"]
SHIFTED = POOLS[1:]
MAIN = "shifted (all loads)"


def make_model(name, seed):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, random_state=seed, verbosity=0)
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    if name == "SVM-RBF":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=seed))
    if name == "kNN5":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    raise ValueError(f"unknown model {name}")


def make_explain(name, model, Xtrain, seed, nsamples, shap):
    """Return a function X -> SHAP array (n_windows, n_features, n_classes)."""
    if name in TREE:
        ex = shap.TreeExplainer(model)
        return lambda X: S.to_nfc(ex.shap_values(X), len(X))
    rs = np.random.RandomState(seed)
    bg = Xtrain[rs.choice(len(Xtrain), 50, replace=False)]
    ex = shap.KernelExplainer(model.predict_proba, shap.kmeans(bg, 10))
    np.random.seed(seed)  # Kernel SHAP draws its subsets from numpy's global generator
    return lambda X: S.to_nfc(ex.shap_values(X, nsamples=nsamples, silent=True), len(X))


def build_pools(A, B, d):
    size, load = d["size"], d["load"]
    normal = size == 0
    train = ((size == A) & (load <= 2)) | (normal & (load <= 1))
    n_id, n_sh = normal & (load == 2), normal & (load == 3)
    pools = {"in-domain": ((size == A) & (load == 3)) | n_id,
             "shifted (all loads)": (size == B) | n_sh,
             "shifted (load 3)": ((size == B) & (load == 3)) | n_sh,
             "shifted (loads 0-2)": ((size == B) & (load <= 2)) | n_sh}
    return train, pools


def one_run(A, B, name, seed, d, k, nsamples, boot, shap):
    """One direction, one model, one seed -> dict of compact metrics."""
    X, y, rec = d["X"], d["y"], d["rec"]
    train, pools = build_pools(A, B, d)
    base = 1000 * A + B + 100000 * seed
    prng = np.random.RandomState(base)                       # pool sampling: the same for every model of this seed
    idx = {p: S.sample_idx(m, k, prng) for p, m in pools.items()}
    mrng = np.random.RandomState(base + 7 + 13 * len(name))  # noise halves and bootstrap
    model = make_model(name, seed)
    model.fit(X[train], y[train])
    explain = make_explain(name, model, X[train], seed, nsamples, shap)

    Xp, yp, rp, pred, prob, sv = {}, {}, {}, {}, {}, {}
    for p, i in idx.items():
        Xp[p], yp[p], rp[p] = X[i], y[i], rec[i]
        pred[p], prob[p] = model.predict(Xp[p]), model.predict_proba(Xp[p])
        sv[p] = explain(Xp[p])
    out = {"macro_f1": {p: S.r3(f1_score(yp[p], pred[p], average="macro")) for p in idx},
           "n_windows": {p: int(len(idx[p])) for p in idx},
           "n_recordings": {p: int(len(np.unique(rp[p]))) for p in idx}}
    idm = "in-domain"
    fa = mrng.permutation(np.flatnonzero(yp[idm] > 0))
    h1, h2 = fa[: len(fa) // 2], fa[len(fa) // 2:]
    out["global_noise_reference"] = S.rho(np.abs(sv[idm][h1]).mean(axis=(0, 2)), np.abs(sv[idm][h2]).mean(axis=(0, 2)))
    phi = {p: np.stack([sv[p][i, :, pred[p][i]] for i in range(len(yp[p]))]) for p in idx}
    ok = pred[idm] == yp[idm]
    ref = {c: phi[idm][ok & (pred[idm] == c)].mean(0) for c in range(NC) if (ok & (pred[idm] == c)).sum() >= 3}
    pa = S.perm_imp(model, Xp[idm], yp[idm])
    a_glob = np.abs(sv[idm]).mean(axis=(0, 2))

    o = {k_: {} for k_ in ("global_shap_rho", "global_perm_rho", "top3", "classwise_rho", "auroc_shap", "auroc_conf",
                           "auroc_diff_ci", "wrong", "missed_faults", "windows_scored")}
    for p in SHIFTED:
        b_glob = np.abs(sv[p]).mean(axis=(0, 2))
        o["global_shap_rho"][p] = S.rho(a_glob, b_glob)
        o["top3"][p] = S.top3(a_glob, b_glob)
        o["global_perm_rho"][p] = S.rho(pa, S.perm_imp(model, Xp[p], yp[p]))
        cw = {}
        for c in range(NC):
            a_, b_ = yp[idm] == c, yp[p] == c
            if a_.sum() < 8 or b_.sum() < 5:
                continue
            cw[C.CLASS_NAMES[c]] = S.rho(np.abs(sv[idm][a_][:, :, c]).mean(0), np.abs(sv[p][b_][:, :, c]).mean(0))
        o["classwise_rho"][p] = cw
        sim = S.similarity(phi[p], pred[p], ref)
        wrong = pred[p] != yp[p]
        m = ~np.isnan(sim)
        conf = 1.0 - prob[p].max(axis=1)
        o["auroc_shap"][p] = S.r3(S.auroc(-sim[m], wrong[m]))
        o["auroc_conf"][p] = S.r3(S.auroc(conf[m], wrong[m]))
        o["auroc_diff_ci"][p] = S.boot_auroc_diff(sim[m], conf[m], wrong[m], rp[p][m], boot, mrng)
        o["wrong"][p] = int(wrong.sum())
        o["missed_faults"][p] = int((wrong & (yp[p] > 0) & (pred[p] == 0)).sum())
        o["windows_scored"][p] = int(m.sum())
    out.update(o)
    return out


# ---------- summary over seeds ----------
def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3),
            "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3)}


def summarise(runs):
    """runs: list of per-seed dicts for one direction and model."""
    s = {"seeds": len(runs)}
    s["macro_f1"] = {p: stats([r["macro_f1"][p] for r in runs]) for p in POOLS}
    s["global_noise_reference"] = stats([r["global_noise_reference"] for r in runs])
    for key in ("global_shap_rho", "global_perm_rho", "auroc_shap", "auroc_conf", "wrong", "missed_faults"):
        s[key] = {p: stats([r[key][p] for r in runs]) for p in SHIFTED}
    s["classwise_rho"] = {}
    for p in SHIFTED:
        names = sorted({c for r in runs for c in r["classwise_rho"][p]})
        s["classwise_rho"][p] = {c: stats([r["classwise_rho"][p].get(c) for r in runs]) for c in names}
    # seed counts for the headline claims (main pool)
    ci = [r["auroc_diff_ci"][MAIN] for r in runs]
    s["counts_main_pool"] = {
        "seeds_f1_below_0.6": sum(1 for r in runs if r["macro_f1"][MAIN] is not None and r["macro_f1"][MAIN] < 0.6),
        "seeds_global_rho_above_0.89": sum(1 for r in runs if (r["global_shap_rho"][MAIN] or 0) > 0.89),
        "seeds_with_missed_faults": sum(1 for r in runs if r["missed_faults"][MAIN] > 0),
        "seeds_shap_flag_worse": sum(1 for c in ci if c and c[1] < 0),
        "seeds_not_distinguishable": sum(1 for c in ci if c and c[0] <= 0 <= c[1]),
        "seeds_shap_flag_better": sum(1 for c in ci if c and c[0] > 0),
        "classwise_values_below_0.90": sum(1 for r in runs for v in r["classwise_rho"][MAIN].values() if v is not None and v < 0.90),
        "classwise_values_total": sum(1 for r in runs for v in r["classwise_rho"][MAIN].values() if v is not None)}
    return s


def fmt(st, nd=2):
    return "n/a" if not st else f"{st['mean']:.{nd}f} ±{st['sd']:.{nd}f} [{st['min']:.{nd}f}-{st['max']:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--models", default="RandomForest,XGBoost,HistGB")
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds (0..N-1)")
    ap.add_argument("--kernel-seeds", type=int, default=0, help="seeds for SVM/kNN; 0 = same as --seeds")
    ap.add_argument("--max-windows", type=int, default=400, help="windows per pool for tree models")
    ap.add_argument("--kernel-windows", type=int, default=150, help="windows per pool for Kernel SHAP models")
    ap.add_argument("--nsamples", type=int, default=500, help="Kernel SHAP samples per window")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--out", default="seeds_results.json")
    a = ap.parse_args()
    import shap
    d = C.load_windows(a.folder)
    sizes = sorted(set(d["size"][d["size"] > 0].tolist()))
    if a.sizes:
        sizes = [s for s in sizes if s in {int(v) for v in a.sizes.split(",")}]
    if len(sizes) < 2:
        sys.exit("Need at least two fault sizes.")
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    print(f"sizes {sizes}; windows {len(d['y'])}; models {names}; seeds {a.seeds}; shap {shap.__version__}", flush=True)
    res = {"shap": shap.__version__, "seeds": a.seeds, "models": names, "nsamples": a.nsamples,
           "max_windows": a.max_windows, "kernel_windows": a.kernel_windows, "runs": {}, "summary": {}}
    t0 = time.time()
    for A in sizes:
        for B in sizes:
            if A == B:
                continue
            dkey = f"{A}->{B}"
            res["runs"][dkey], res["summary"][dkey] = {}, {}
            for name in names:
                kern = name not in TREE
                ns = (a.kernel_seeds or a.seeds) if kern else a.seeds
                k = a.kernel_windows if kern else a.max_windows
                runs = []
                for sd in range(ns):
                    runs.append(one_run(A, B, name, sd, d, k, a.nsamples, a.boot, shap))
                    print(f"  {dkey} {name:12s} seed {sd}: macro-F1 shifted {runs[-1]['macro_f1'][MAIN]}  "
                          f"global rho {runs[-1]['global_shap_rho'][MAIN]}  [{time.time() - t0:.0f}s]", flush=True)
                res["runs"][dkey][name] = runs
                res["summary"][dkey][name] = summarise(runs)
            with open(a.out, "w") as fh:          # save after each direction
                json.dump(res, fh, indent=1)

    print("\n=== SUMMARY over seeds: mean ±sd [min-max], pool 'shifted (all loads)' ===")
    for dkey, per_model in res["summary"].items():
        print(f"\n{dkey} (thousandths of an inch)")
        for name, s in per_model.items():
            c = s["counts_main_pool"]
            print(f"  {name:12s} seeds {s['seeds']:2d} | macro-F1 {fmt(s['macro_f1'][MAIN])} | "
                  f"in-domain {fmt(s['macro_f1']['in-domain'])} | loads 0-2 {fmt(s['macro_f1']['shifted (loads 0-2)'])}")
            print(f"  {'':12s}  global SHAP rho {fmt(s['global_shap_rho'][MAIN], 3)} | permutation rho {fmt(s['global_perm_rho'][MAIN], 2)} "
                  f"| missed faults {fmt(s['missed_faults'][MAIN], 0)}")
            print(f"  {'':12s}  AUROC SHAP {fmt(s['auroc_shap'][MAIN])} vs confidence {fmt(s['auroc_conf'][MAIN])} | seeds: SHAP worse "
                  f"{c['seeds_shap_flag_worse']}, not distinguishable {c['seeds_not_distinguishable']}, better {c['seeds_shap_flag_better']}")
    print(f"\nsaved {a.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
