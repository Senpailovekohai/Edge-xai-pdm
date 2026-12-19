"""
Explanation stability under a real shift on a SECOND dataset: Paderborn University (PU) bearings.

Input : pu_features12k.npz  (made by pu_extract.py: 64 kHz -> 12 kHz, 2048-sample windows, the same 16 features as CWRU)
Needs : shap_stability_seeds.py, shap_stability.py, cwru_common.py in the same folder (their helper functions are reused,
        so metrics and models are exactly those of the CWRU study).

Classes (3): Normal, InnerRace, OuterRace.  PU has no ball-fault bearing in the data used here.
Six bearings: K001 and K002 (Normal), KA04 and KA15 (outer-race damage), KI04 and KI14 (inner-race damage).
Each bearing has 4 operating conditions x 20 recordings of 4 s.

Directions (every recording is in exactly one of train / in-domain pool / shifted pool; windows are never split):
  bearing  set1->set2 : train = K001+KA04+KI04, recordings 1-14 of every condition
                        in-domain pool = the same bearings, recordings 15-20 (held out)
                        shifted pool   = K002+KA15+KI14, all recordings  (other physical bearings, same conditions)
  bearing  set2->set1 : the reverse
  condition N15_M07_F10 -> other : train = all six bearings, condition N15_M07_F10, recordings 1-14
                        in-domain pool = same condition, recordings 15-20
                        shifted pool   = the other three conditions (speed, torque, radial force changed), all recordings

Same models, metrics and seeds logic as shap_stability_seeds.py. Seeds change the model random_state, the pool sampling,
the Kernel SHAP background and sampling, and the bootstrap. They do NOT change the recordings.

Usage
  python pu_stability.py pu_features12k.npz --seeds 10 --out pu_tree.json
  python pu_stability.py pu_features12k.npz --models SVM-RBF,kNN5 --seeds 3 --out pu_kernel.json
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shap_stability as S
import shap_stability_seeds as SS

warnings.filterwarnings("ignore")
CLASS_NAMES = ["Normal", "InnerRace", "OuterRace"]
NC = 3
TREE = SS.TREE
POOLS = ["in-domain", "shifted"]
MAIN = "shifted"
SET1, SET2 = ["K001", "KA04", "KI04"], ["K002", "KA15", "KI14"]
REF_COND = "N15_M07_F10"

DIRECTIONS = {
    "bearing set1->set2": ("bearing", SET1, SET2),
    "bearing set2->set1": ("bearing", SET2, SET1),
    "condition N15_M07_F10->other": ("condition", None, None),
}


def load(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in ("X", "y", "bearing", "cond", "run")}
    d["rec"] = np.array([f"{b}|{c}|{r}" for b, c, r in zip(d["bearing"], d["cond"], d["run"])])
    return d


def masks(kind, a_set, b_set, d):
    b, c, r = d["bearing"], d["cond"], d["run"]
    if kind == "bearing":
        A, B = np.isin(b, a_set), np.isin(b, b_set)
        return A & (r <= 14), {"in-domain": A & (r >= 15), "shifted": B}
    A = c == REF_COND
    return A & (r <= 14), {"in-domain": A & (r >= 15), "shifted": ~A}


def one_run(dkey, name, seed, d, k, nsamples, boot, shap):
    kind, a_set, b_set = DIRECTIONS[dkey]
    X, y, rec = d["X"], d["y"], d["rec"]
    train, pools = masks(kind, a_set, b_set, d)
    base = 1000 * (list(DIRECTIONS).index(dkey) + 1) + 100000 * seed
    prng = np.random.RandomState(base)
    idx = {p: S.sample_idx(m, k, prng) for p, m in pools.items()}
    mrng = np.random.RandomState(base + 7 + 13 * len(name))
    model = SS.make_model(name, seed)
    model.fit(X[train], y[train])
    explain = SS.make_explain(name, model, X[train], seed, nsamples, shap)

    Xp, yp, rp, pred, prob, sv = {}, {}, {}, {}, {}, {}
    for p, i in idx.items():
        Xp[p], yp[p], rp[p] = X[i], y[i], rec[i]
        pred[p], prob[p] = model.predict(Xp[p]), model.predict_proba(Xp[p])
        sv[p] = explain(Xp[p])
    labels = list(range(NC))
    out = {"macro_f1": {p: S.r3(f1_score(yp[p], pred[p], average="macro", labels=labels)) for p in idx},
           "n_train": int(train.sum()),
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

    p = MAIN
    b_glob = np.abs(sv[p]).mean(axis=(0, 2))
    out["global_shap_rho"] = S.rho(a_glob, b_glob)
    out["top3"] = S.top3(a_glob, b_glob)
    out["global_perm_rho"] = S.rho(pa, S.perm_imp(model, Xp[p], yp[p]))
    cw = {}
    for c in range(NC):
        a_, b_ = yp[idm] == c, yp[p] == c
        if a_.sum() < 8 or b_.sum() < 5:
            continue
        cw[CLASS_NAMES[c]] = S.rho(np.abs(sv[idm][a_][:, :, c]).mean(0), np.abs(sv[p][b_][:, :, c]).mean(0))
    out["classwise_rho"] = cw
    sim = S.similarity(phi[p], pred[p], ref)
    wrong = pred[p] != yp[p]
    m = ~np.isnan(sim)
    conf = 1.0 - prob[p].max(axis=1)
    out["auroc_shap"] = S.r3(S.auroc(-sim[m], wrong[m]))
    out["auroc_conf"] = S.r3(S.auroc(conf[m], wrong[m]))
    out["auroc_diff_ci"] = S.boot_auroc_diff(sim[m], conf[m], wrong[m], rp[p][m], boot, mrng)
    out["wrong"] = int(wrong.sum())
    out["missed_faults"] = int((wrong & (yp[p] > 0) & (pred[p] == 0)).sum())
    out["false_alarms"] = int((wrong & (yp[p] == 0) & (pred[p] > 0)).sum())
    out["confusion"] = confusion_matrix(yp[p], pred[p], labels=labels).tolist()
    out["windows_scored"] = int(m.sum())
    return out


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3),
            "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3)}


def summarise(runs):
    s = {"seeds": len(runs)}
    s["macro_f1"] = {p: stats([r["macro_f1"][p] for r in runs]) for p in POOLS}
    for key in ("global_noise_reference", "global_shap_rho", "global_perm_rho", "auroc_shap", "auroc_conf",
                "wrong", "missed_faults", "false_alarms"):
        s[key] = stats([r[key] for r in runs])
    names = sorted({c for r in runs for c in r["classwise_rho"]})
    s["classwise_rho"] = {c: stats([r["classwise_rho"].get(c) for r in runs]) for c in names}
    ci = [r["auroc_diff_ci"] for r in runs]
    s["counts"] = {
        "seeds_f1_below_0.6": sum(1 for r in runs if r["macro_f1"][MAIN] is not None and r["macro_f1"][MAIN] < 0.6),
        "seeds_global_rho_above_0.89": sum(1 for r in runs if (r["global_shap_rho"] or 0) > 0.89),
        "seeds_with_missed_faults": sum(1 for r in runs if r["missed_faults"] > 0),
        "seeds_shap_flag_worse": sum(1 for c in ci if c and c[1] < 0),
        "seeds_not_distinguishable": sum(1 for c in ci if c and c[0] <= 0 <= c[1]),
        "seeds_shap_flag_better": sum(1 for c in ci if c and c[0] > 0),
        "classwise_values_below_0.90": sum(1 for r in runs for v in r["classwise_rho"].values() if v is not None and v < 0.90),
        "classwise_values_total": sum(1 for r in runs for v in r["classwise_rho"].values() if v is not None)}
    return s


def fmt(st, nd=2):
    return "n/a" if not st else f"{st['mean']:.{nd}f} ±{st['sd']:.{nd}f} [{st['min']:.{nd}f}-{st['max']:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    ap.add_argument("--models", default="RandomForest,XGBoost,HistGB")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--max-windows", type=int, default=400)
    ap.add_argument("--kernel-windows", type=int, default=150)
    ap.add_argument("--nsamples", type=int, default=500)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--directions", default="", help="comma list of direction names; default all three")
    ap.add_argument("--out", default="pu_results.json")
    a = ap.parse_args()
    import shap
    d = load(a.features)
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    dirs = [x.strip() for x in a.directions.split(",") if x.strip()] or list(DIRECTIONS)
    print(f"windows {len(d['y'])}; recordings {len(set(d['rec']))}; models {names}; seeds {a.seeds}; shap {shap.__version__}", flush=True)
    res = {"shap": shap.__version__, "seeds": a.seeds, "models": names, "nsamples": a.nsamples,
           "max_windows": a.max_windows, "kernel_windows": a.kernel_windows, "runs": {}, "summary": {}}
    t0 = time.time()
    for dkey in dirs:
        res["runs"][dkey], res["summary"][dkey] = {}, {}
        for name in names:
            k = a.kernel_windows if name not in TREE else a.max_windows
            runs = []
            for sd in range(a.seeds):
                runs.append(one_run(dkey, name, sd, d, k, a.nsamples, a.boot, shap))
                print(f"  {dkey} {name:12s} seed {sd}: macro-F1 shifted {runs[-1]['macro_f1'][MAIN]}  "
                      f"global rho {runs[-1]['global_shap_rho']}  [{time.time() - t0:.0f}s]", flush=True)
            res["runs"][dkey][name] = runs
            res["summary"][dkey][name] = summarise(runs)
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)

    print("\n=== SUMMARY over seeds: mean ±sd [min-max], shifted pool ===")
    for dkey, per_model in res["summary"].items():
        print(f"\n{dkey}")
        for name, s in per_model.items():
            c = s["counts"]
            print(f"  {name:12s} seeds {s['seeds']:2d} | macro-F1 shifted {fmt(s['macro_f1'][MAIN])} | in-domain {fmt(s['macro_f1']['in-domain'])}")
            print(f"  {'':12s}  global SHAP rho {fmt(s['global_shap_rho'], 3)} (noise {fmt(s['global_noise_reference'], 3)}) | "
                  f"permutation rho {fmt(s['global_perm_rho'], 2)} | missed faults {fmt(s['missed_faults'], 0)}")
            print(f"  {'':12s}  AUROC SHAP {fmt(s['auroc_shap'])} vs confidence {fmt(s['auroc_conf'])} | seeds: SHAP worse "
                  f"{c['seeds_shap_flag_worse']}, not distinguishable {c['seeds_not_distinguishable']}, better {c['seeds_shap_flag_better']}")
    print(f"\nsaved {a.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
