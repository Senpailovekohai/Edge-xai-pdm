r"""
Leave-one-bearing-out (LOBO) on 17 Paderborn bearings: does the SHAP explanation stay stable on bearings the
model has never seen, and does SHAP flag the mistakes better than confidence?

Input : a feature file made by pu_extract.py from ALL 17 bearings, for example
          py pu_extract.py "data\paderborn" --out pu_features17.npz
Needs : shap_stability.py, shap_stability_seeds.py, cwru_common.py in the same folder. The models, Kernel SHAP
        settings and metric helpers are imported from them, exactly as pu_stability.py does.

Bearings (17)
  Normal     : K001 K002 K003 K004 K005 K006           (6)
  InnerRace  : KI04 KI14 KI16 KI17 KI18 KI21           (6)
  OuterRace  : KA04 KA15 KA16 KA22 KA30                (5)

Folds (6). Fold i holds out one bearing of each class and trains on the other 14:
  fold 1: K001 KI04 KA04    fold 2: K002 KI14 KA15    fold 3: K003 KI16 KA16
  fold 4: K004 KI17 KA22    fold 5: K005 KI18 KA30    fold 6: K006 KI21 KA04
Every bearing is tested at least once; outer race has only 5 bearings, so KA04 is tested twice (folds 1 and 6).
All 180 combinations were not used because each fold retrains every model for every seed.

Protocol per fold, the same as the 'bearing' directions of pu_stability.py (no recording is in two places)
  train          : the 14 training bearings, recordings (runs) 1-14 of every condition
  in-domain pool : the same 14 bearings, recordings 15-20
  shifted pool   : the 3 held-out bearings, all recordings
Per model and seed, the same metrics as pu_stability.py's one_run (macro-F1 per pool, global SHAP rho in-domain vs
shifted, split-half noise reference, top-3 overlap, permutation-importance rho, class-wise rho, AUROC of SHAP
similarity vs confidence with a 95% bootstrap interval over recordings, missed faults, false alarms, confusion).
Added here: per-class recall in the shifted pool. Each held-out bearing is the only one of its class in that pool,
so per-class recall is per-bearing recall.

Where this differs from pu_stability.py (check against yours)
  - The pool-sampling seed is 1000 * fold + 100000 * seed (pu_stability.py uses the direction's number in place of
    the fold).
  - Defaults: --seeds 10 for tree models; SVM and kNN use --kernel-seeds (default 3) when you pass them in --models.
  - Like pu_stability.py, macro-F1 and recall are computed on the sampled windows (400 per pool for trees, 150 for
    SVM/kNN), not on every window.

Usage (Windows, in the folder with this script and the helper scripts)
  py pu_lobo.py pu_features17.npz --check
  py pu_lobo.py pu_features17.npz --out pu_lobo_tree.json
  py pu_lobo.py pu_features17.npz --models SVM-RBF,kNN5 --out pu_lobo_kernel.json
Options: --seeds 10  --kernel-seeds 3  --folds 1,2,...  --max-windows 400  --kernel-windows 150  --nsamples 500  --boot 200
Writes: the --out JSON (all folds; saved after every fold, so a stopped run keeps finished folds) and a CSV next to it
        (same name, .csv): one row per fold and model with mean values over seeds.
"""
import argparse
import csv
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
HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
INNER = ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]
OUTER = ["KA04", "KA15", "KA16", "KA22", "KA30"]
EXPECTED = HEALTHY + INNER + OUTER
FOLDS = {i + 1: [HEALTHY[i], INNER[i], OUTER[i % len(OUTER)]] for i in range(6)}


def load(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in ("X", "y", "bearing", "cond", "run")}
    d["bearing"] = d["bearing"].astype(str)
    d["rec"] = np.array([f"{b}|{c}|{r}" for b, c, r in zip(d["bearing"], d["cond"], d["run"])])
    return d


def check(d):
    """List bearings and recordings; return False if any of the 17 is missing or has the wrong class."""
    ok = True
    print(f"{len(d['y'])} windows, {len(set(d['rec']))} recordings\n")
    print(f"{'bearing':8s} {'class':10s} {'recordings':>10s} {'windows':>8s}  conditions")
    for b in EXPECTED:
        m = d["bearing"] == b
        if not m.any():
            print(f"{b:8s} MISSING")
            ok = False
            continue
        cls = sorted(set(d["y"][m].tolist()))
        want = 0 if b in HEALTHY else 1 if b in INNER else 2
        name = "/".join(CLASS_NAMES[c] for c in cls)
        if cls != [want]:
            name += f"  <-- expected {CLASS_NAMES[want]}"
            ok = False
        conds = sorted(set(d["cond"][m].tolist()))
        print(f"{b:8s} {name:10s} {len(set(d['rec'][m])):10d} {int(m.sum()):8d}  {', '.join(conds)}")
    extra = sorted(set(d["bearing"].tolist()) - set(EXPECTED))
    if extra:
        print(f"\nIn the file but not used: {extra}")
    print("\nFolds (held-out bearings):")
    for f, held in FOLDS.items():
        print(f"  fold {f}: {' '.join(held)}")
    print("\nAll 17 bearings found. Run again without --check." if ok else "\nFix the problems above before running.")
    return ok


def masks(held, d):
    b, r = d["bearing"], d["run"]
    H = np.isin(b, held)
    A = np.isin(b, EXPECTED) & ~H
    return A & (r <= 14), {"in-domain": A & (r >= 15), "shifted": H}


def one_run(fold, name, seed, d, k, nsamples, boot, shap):
    X, y, rec = d["X"], d["y"], d["rec"]
    train, pools = masks(FOLDS[fold], d)
    base = 1000 * fold + 100000 * seed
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
    idm, p = "in-domain", MAIN
    fa = mrng.permutation(np.flatnonzero(yp[idm] > 0))
    h1, h2 = fa[: len(fa) // 2], fa[len(fa) // 2:]
    out["global_noise_reference"] = S.rho(np.abs(sv[idm][h1]).mean(axis=(0, 2)), np.abs(sv[idm][h2]).mean(axis=(0, 2)))
    phi = {q: np.stack([sv[q][i, :, pred[q][i]] for i in range(len(yp[q]))]) for q in idx}
    ok = pred[idm] == yp[idm]
    ref = {c: phi[idm][ok & (pred[idm] == c)].mean(0) for c in range(NC) if (ok & (pred[idm] == c)).sum() >= 3}
    pa = S.perm_imp(model, Xp[idm], yp[idm])
    a_glob = np.abs(sv[idm]).mean(axis=(0, 2))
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
    cm = confusion_matrix(yp[p], pred[p], labels=labels)
    out["confusion"] = cm.tolist()
    out["recall_shifted"] = {CLASS_NAMES[c]: (S.r3(cm[c, c] / cm[c].sum()) if cm[c].sum() else None) for c in labels}
    out["windows_scored"] = int(m.sum())
    out["global_in_domain"] = [round(float(v), 6) for v in a_glob]
    out["global_shifted"] = [round(float(v), 6) for v in b_glob]
    return out


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3),
            "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3)}


def summarise(runs):
    s = {"runs": len(runs)}
    s["macro_f1"] = {q: stats([r["macro_f1"][q] for r in runs]) for q in POOLS}
    for key in ("global_noise_reference", "global_shap_rho", "global_perm_rho", "top3", "auroc_shap", "auroc_conf",
                "wrong", "missed_faults", "false_alarms"):
        s[key] = stats([r[key] for r in runs])
    s["recall_shifted"] = {c: stats([r["recall_shifted"][c] for r in runs]) for c in CLASS_NAMES}
    names = sorted({c for r in runs for c in r["classwise_rho"]})
    s["classwise_rho"] = {c: stats([r["classwise_rho"].get(c) for r in runs]) for c in names}
    ci = [r["auroc_diff_ci"] for r in runs]
    s["counts"] = {
        "runs_rho_below_noise_reference": sum(1 for r in runs if None not in (r["global_shap_rho"], r["global_noise_reference"])
                                              and r["global_shap_rho"] < r["global_noise_reference"]),
        "runs_global_rho_above_0.89": sum(1 for r in runs if (r["global_shap_rho"] or 0) > 0.89),
        "runs_shap_flag_worse": sum(1 for c in ci if c and c[1] < 0),
        "runs_not_distinguishable": sum(1 for c in ci if c and c[0] <= 0 <= c[1]),
        "runs_shap_flag_better": sum(1 for c in ci if c and c[0] > 0)}
    return s


def fmt(st, nd=2):
    return "n/a" if not st else f"{st['mean']:.{nd}f} ±{st['sd']:.{nd}f} [{st['min']:.{nd}f}-{st['max']:.{nd}f}]"


def per_bearing(res, name):
    """Recall of each held-out bearing, over all folds and seeds it was tested in."""
    vals = {}
    for f, per_model in res["runs"].items():
        held = FOLDS[int(f)]
        for r in per_model.get(name, []):
            for b in held:
                c = 0 if b in HEALTHY else 1 if b in INNER else 2
                vals.setdefault(b, []).append(r["recall_shifted"][CLASS_NAMES[c]])
    return {b: stats(v) for b, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", help="pu_extract.py output with all 17 bearings")
    ap.add_argument("--check", action="store_true", help="list bearings and recordings, then stop")
    ap.add_argument("--models", default="RandomForest,XGBoost,HistGB")
    ap.add_argument("--seeds", type=int, default=10, help="seeds for tree models")
    ap.add_argument("--kernel-seeds", type=int, default=3, help="seeds for SVM-RBF and kNN5")
    ap.add_argument("--folds", default="", help="comma list, e.g. 1,2; default all six")
    ap.add_argument("--max-windows", type=int, default=400)
    ap.add_argument("--kernel-windows", type=int, default=150)
    ap.add_argument("--nsamples", type=int, default=500)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="pu_lobo.json")
    a = ap.parse_args()
    d = load(a.features)
    if not check(d):
        sys.exit(1)
    if a.check:
        return
    import shap
    names = [m.strip() for m in a.models.split(",") if m.strip()]
    folds = [int(f) for f in a.folds.split(",") if f.strip()] or list(FOLDS)
    print(f"\nmodels {names}; folds {folds}; seeds {a.seeds} (tree) / {a.kernel_seeds} (SVM, kNN); shap {shap.__version__}", flush=True)
    res = {"shap": shap.__version__, "models": names, "folds": {str(f): FOLDS[f] for f in folds},
           "seeds_tree": a.seeds, "seeds_kernel": a.kernel_seeds, "nsamples": a.nsamples,
           "max_windows": a.max_windows, "kernel_windows": a.kernel_windows,
           "feature_names": [str(x) for x in S.C.FEATURE_NAMES], "runs": {}, "summary": {}, "overall": {}}
    t0 = time.time()
    for f in folds:
        fk = str(f)
        res["runs"][fk], res["summary"][fk] = {}, {}
        for name in names:
            tree = name in TREE
            k = a.max_windows if tree else a.kernel_windows
            runs = []
            for sd in range(a.seeds if tree else a.kernel_seeds):
                r = one_run(f, name, sd, d, k, a.nsamples, a.boot, shap)
                runs.append(r)
                print(f"  fold {f} ({' '.join(FOLDS[f])}) {name:12s} seed {sd}: F1 seen {r['macro_f1']['in-domain']} "
                      f"-> held out {r['macro_f1'][MAIN]} | rho {r['global_shap_rho']} (noise {r['global_noise_reference']}) "
                      f"| AUROC shap {r['auroc_shap']} conf {r['auroc_conf']}  [{time.time() - t0:.0f}s]", flush=True)
            res["runs"][fk][name] = runs
            res["summary"][fk][name] = summarise(runs)
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    for name in names:
        allr = [r for f in res["runs"] for r in res["runs"][f][name]]
        res["overall"][name] = summarise(allr)
        res["overall"][name]["per_bearing_recall"] = per_bearing(res, name)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)

    csv_path = os.path.splitext(a.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "held_out", "model", "runs", "macro_f1_seen", "macro_f1_held_out", "recall_Normal",
                    "recall_InnerRace", "recall_OuterRace", "global_shap_rho", "noise_reference", "perm_rho",
                    "auroc_shap", "auroc_conf", "shap_flag_worse", "not_distinguishable", "shap_flag_better"])
        rows = [(f, " ".join(FOLDS[int(f)]), n, s) for f in res["summary"] for n, s in res["summary"][f].items()]
        rows += [("all", "", n, s) for n, s in res["overall"].items()]
        for f, held, n, s in rows:
            g = lambda st: "" if not st else st["mean"]
            c = s["counts"]
            w.writerow([f, held, n, s["runs"], g(s["macro_f1"]["in-domain"]), g(s["macro_f1"][MAIN]),
                        *[g(s["recall_shifted"][cn]) for cn in CLASS_NAMES], g(s["global_shap_rho"]),
                        g(s["global_noise_reference"]), g(s["global_perm_rho"]), g(s["auroc_shap"]), g(s["auroc_conf"]),
                        c["runs_shap_flag_worse"], c["runs_not_distinguishable"], c["runs_shap_flag_better"]])

    print("\n=== OVERALL, all folds and seeds: mean ±sd [min-max] ===")
    for name, s in res["overall"].items():
        c = s["counts"]
        print(f"\n{name} ({s['runs']} runs)")
        print(f"  macro-F1 seen {fmt(s['macro_f1']['in-domain'])} -> held-out bearings {fmt(s['macro_f1'][MAIN])}")
        print(f"  global SHAP rho {fmt(s['global_shap_rho'], 3)} | noise reference {fmt(s['global_noise_reference'], 3)} "
              f"| runs below noise reference {c['runs_rho_below_noise_reference']}/{s['runs']}")
        print(f"  AUROC SHAP {fmt(s['auroc_shap'])} vs confidence {fmt(s['auroc_conf'])} | runs: SHAP worse "
              f"{c['runs_shap_flag_worse']}, not distinguishable {c['runs_not_distinguishable']}, better {c['runs_shap_flag_better']}")
        pb = s["per_bearing_recall"]
        print("  recall per held-out bearing: " + ", ".join(f"{b} {pb[b]['mean']:.2f}" for b in EXPECTED if b in pb and pb[b]))
    print(f"\nsaved {a.out} and {csv_path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
