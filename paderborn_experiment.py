"""
Paderborn (PU) bearing data as the SECOND dataset, run the same way as the CWRU pipeline.

What it does
  1. Reads the six bearings in your plan: K001, K002 (healthy), KA04, KA15 (outer race, real wear),
     KI04, KI14 (inner race, real wear). That gives 3 classes: Normal, InnerRace, OuterRace (no ball faults).
  2. Takes the vibration channel ("vibration_1", 64 kHz) from each .mat file and, by default, resamples it
     to 12 kHz, so a 2048-sample window is the same 0.17 s as in CWRU and the 16 features
     (cwru_common.features) cover the same frequency range. Use --native to keep 64 kHz instead.
  3. Cuts non-overlapping 2048-sample windows and computes the SAME 16 features as CWRU.
  4. Trains your five models (RandomForest, SVM-RBF, kNN5, HistGB, XGBoost, same settings as
     shap_stability_seeds.py) on two splits. No recording is ever in both train and test:
       split A  "recording" : per bearing and condition, recordings 1-14 train, 15-20 test
       split B  "bearing"   : train on K001+KA04+KI04, test on K002+KA15+KI14, then the other way round
                              (unseen bearings, the harder and more realistic test)
  5. SHAP on split A: TreeSHAP for the three tree models, Kernel SHAP for SVM and kNN (same background
     and nsamples as your CWRU scripts). Saves the global feature ranking (mean |SHAP|).
  6. With --cwru <folder>: trains the same models on CWRU (train loads 0-2, test load 3) and compares the
     global SHAP ranking with Paderborn (Spearman rho and top-3 overlap), per model.
  7. Times fit, prediction per window and SHAP per window on this computer.

Optional (off by default, so the first run stays short)
  --cross-condition : train on N15_M07_F10 (recordings 1-14), test on the same condition (15-20) and on
                      each other condition (N09_M07_F10 speed, N15_M01_F10 load torque, N15_M07_F04 force),
                      with macro-F1 and global SHAP rho, like your CWRU shift study. Tree models only.
  --seeds N         : repeat models, Kernel SHAP sampling and window sampling with N seeds (default 1).

Usage (Windows, from the folder that holds cwru_common.py and this script)
  py paderborn_experiment.py "C:\\path\\to\\data\\paderborn" --check
  py paderborn_experiment.py "C:\\path\\to\\data\\paderborn" --cwru "C:\\path\\to\\data"
Options: --out-prefix paderborn   --max-windows 400   --kernel-windows 150   --nsamples 500
         --no-kernel   --native   --cross-condition   --seeds 1
Needs cwru_common.py in the same folder, plus numpy, scipy, scikit-learn, shap, xgboost.

Files written (in the folder you run it from)
  paderborn_features.npz        feature cache, so a rerun skips reading the .mat files (delete it to rebuild)
  paderborn_summary.csv         one row per split, fold and model: macro-F1, recall per class, timings
  paderborn_shap_ranking.csv    mean |SHAP| and rank of each feature, per model (split A)
  cwru_vs_paderborn_shap.csv    only with --cwru: rho and top-3 overlap between the two rankings
  paderborn_cross_condition.csv only with --cross-condition
  paderborn_results.json        everything above plus confusion matrices and skipped files
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
import warnings
from math import gcd

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C  # the same features() as your CWRU work

warnings.filterwarnings("ignore")

PU_FS = 64000
TARGET_FS = 12000                       # CWRU drive-end rate
CLASS_NAMES = ["Normal", "InnerRace", "OuterRace"]
BEARINGS = {"K001": 0, "K002": 0, "KI04": 1, "KI14": 1, "KA04": 2, "KA15": 2}
FOLD_1 = {"K001", "KI04", "KA04"}       # bearing split: fold 1 trains on these, tests on the rest
BASE_COND = "N15_M07_F10"
NAME_RE = re.compile(r"^(N\d{2})_(M\d{2})_(F\d{2})_(K\d{3}|K[AI]\d{2})_(\d+)\.mat$", re.IGNORECASE)
MODELS = ["RandomForest", "XGBoost", "HistGB", "SVM-RBF", "kNN5"]
TREE = {"RandomForest", "XGBoost", "HistGB"}


# ---------------------------------------------------------------- loading
def find_vibration(path):
    """Return the vibration_1 signal of one PU .mat file as float64.

    PU files hold one variable named after the file. Its field Y is a list of channels, each with a
    Name and a Data field (phase_current_1, phase_current_2, vibration_1 at 64 kHz, and slower ones).
    """
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in d if not k.startswith("__")]
    if not keys:
        raise ValueError("no variable in file")
    top = d[keys[0]]
    chans = np.atleast_1d(getattr(top, "Y"))
    names = [str(getattr(c, "Name", "")).strip() for c in chans]
    for c, n in zip(chans, names):
        if n.lower() == "vibration_1":
            return np.asarray(c.Data, dtype=np.float64).ravel(), names
    raise ValueError(f"no 'vibration_1' channel; channels are {names}")


def list_files(folder):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.mat"), recursive=True)):
        m = NAME_RE.match(os.path.basename(path))
        if not m:
            continue
        n, mm, f, bearing, rec = m.groups()
        bearing = bearing.upper()
        if bearing in BEARINGS:
            out.append(dict(path=path, cond=f"{n.upper()}_{mm.upper()}_{f.upper()}", bearing=bearing, rec=int(rec)))
    # same file unzipped twice in two places: keep the first
    seen, uniq = set(), []
    for r in out:
        key = (r["cond"], r["bearing"], r["rec"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def check(folder):
    files = list_files(folder)
    print(f"Found {len(files)} usable .mat files under {folder}")
    if not files:
        print("None found. Point the script at the folder that holds K001, K002, KA04, KA15, KI04, KI14.")
        return
    counts = {}
    for r in files:
        counts.setdefault(r["bearing"], {}).setdefault(r["cond"], 0)
        counts[r["bearing"]][r["cond"]] += 1
    for b in sorted(BEARINGS):
        print(f"  {b} ({CLASS_NAMES[BEARINGS[b]]:9s}): " +
              (", ".join(f"{c} x{n}" for c, n in sorted(counts.get(b, {}).items())) or "MISSING"))
    sig, names = find_vibration(files[0]["path"])
    print(f"\nFirst file: {os.path.basename(files[0]['path'])}")
    print(f"  channels in Y: {names}")
    print(f"  vibration_1: {len(sig)} samples = {len(sig) / PU_FS:.2f} s at 64 kHz, "
          f"mean {sig.mean():.4f}, std {sig.std():.4f}")
    print("If that looks right (about 256,000 samples, 4 s), run again without --check.")


def build_features(folder, native, cache):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if bool(z["native"]) == native:
            print(f"Using cached features from {cache} (delete it to rebuild)")
            return {k: z[k] for k in z.files}, list(z["skipped"])
        print("Cache was built with another sampling rate, rebuilding")
    files = list_files(folder)
    if not files:
        sys.exit("No Paderborn files found. Run with --check to see what the script sees.")
    fs = PU_FS if native else TARGET_FS
    C.FS = fs                              # features() reads this for its frequency axis
    g = gcd(TARGET_FS, PU_FS)
    X, y, bearing, cond, rec, fid, skipped = [], [], [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(files):
        try:
            sig, _ = find_vibration(r["path"])
        except Exception as e:             # a few PU files are known to be unreadable
            skipped.append(f"{os.path.basename(r['path'])}: {e}")
            continue
        if not native:
            sig = resample_poly(sig, TARGET_FS // g, PU_FS // g)
        for s in range(0, len(sig) - C.WIN + 1, C.HOP):
            X.append(C.features(sig[s:s + C.WIN]))
            y.append(BEARINGS[r["bearing"]])
            bearing.append(r["bearing"])
            cond.append(r["cond"])
            rec.append(r["rec"])
            fid.append(i)
        if (i + 1) % 50 == 0:
            print(f"  read {i + 1}/{len(files)} files  [{time.time() - t0:.0f}s]", flush=True)
    d = dict(X=np.array(X), y=np.array(y), bearing=np.array(bearing), cond=np.array(cond),
             rec=np.array(rec), fileid=np.array(fid))
    np.savez(cache, native=native, skipped=np.array(skipped, dtype=object), **d)
    return d, skipped


# ---------------------------------------------------------------- models and SHAP
def make_model(name, seed):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, random_state=seed, verbosity=0)
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    if name == "SVM-RBF":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, random_state=seed))
    if name == "kNN5":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    raise ValueError(name)


def to_nfc(sv, n):
    """SHAP output -> (n_windows, n_features, n_classes), for old and new shap versions."""
    if isinstance(sv, list):
        sv = np.stack([np.asarray(a) for a in sv], axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[:, :, None]
    if sv.shape[0] != n and sv.shape[-1] == n:
        sv = np.moveaxis(sv, -1, 0)
    return sv


def explain(name, model, Xtrain, Xexp, seed, nsamples, shap):
    if name in TREE:
        ex = shap.TreeExplainer(model)
        return to_nfc(ex.shap_values(Xexp), len(Xexp))
    rs = np.random.RandomState(seed)
    bg = Xtrain[rs.choice(len(Xtrain), 50, replace=False)]
    ex = shap.KernelExplainer(model.predict_proba, shap.kmeans(bg, 10))
    np.random.seed(seed)
    return to_nfc(ex.shap_values(Xexp, nsamples=nsamples, silent=True), len(Xexp))


def rho(a, b):
    r = spearmanr(a, b)[0]
    return None if np.isnan(r) else round(float(r), 3)


def top3(a, b):
    return int(len(set(np.argsort(a)[::-1][:3]) & set(np.argsort(b)[::-1][:3])))


def sample(idx, k, rng):
    return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))


def fit_eval(name, seed, Xtr, ytr, Xte, yte, n_classes):
    m = make_model(name, seed)
    t = time.time()
    m.fit(Xtr, ytr)
    fit_s = time.time() - t
    t = time.time()
    pred = m.predict(Xte)
    pred_ms = 1000 * (time.time() - t) / len(Xte)
    labels = list(range(n_classes))
    return m, dict(
        macro_f1=round(float(f1_score(yte, pred, average="macro", labels=labels)), 3),
        recall=[round(float(v), 3) for v in recall_score(yte, pred, average=None, labels=labels, zero_division=0)],
        confusion=confusion_matrix(yte, pred, labels=labels).tolist(),
        n_train=int(len(ytr)), n_test=int(len(yte)),
        fit_s=round(fit_s, 2), predict_ms_per_window=round(pred_ms, 4))


def global_shap(name, model, Xtr, Xte, k_tree, k_kernel, seed, nsamples, shap):
    rng = np.random.RandomState(seed + 11)
    idx = sample(np.arange(len(Xte)), k_tree if name in TREE else k_kernel, rng)
    t = time.time()
    sv = explain(name, model, Xtr, Xte[idx], seed, nsamples, shap)
    ms = 1000 * (time.time() - t) / len(idx)
    return np.abs(sv).mean(axis=(0, 2)), round(ms, 3), int(len(idx))


# ---------------------------------------------------------------- experiments
def run(a):
    import shap
    res = {"shap": shap.__version__, "native_64khz": a.native, "seeds": a.seeds,
           "settings": dict(window=C.WIN, hop=C.HOP, max_windows=a.max_windows,
                            kernel_windows=a.kernel_windows, nsamples=a.nsamples),
           "feature_names": C.FEATURE_NAMES, "class_names": CLASS_NAMES}
    d, skipped = build_features(a.folder, a.native, a.out_prefix + "_features.npz")
    res["skipped_files"] = [str(s) for s in skipped]
    X, y, bearing, cond, rec, fid = d["X"], d["y"], d["bearing"], d["cond"], d["rec"], d["fileid"]
    print(f"\nPaderborn: {len(y)} windows, {len(np.unique(fid))} recordings, "
          + ", ".join(f"{CLASS_NAMES[c]} {int((y == c).sum())}" for c in range(3)))
    if skipped:
        print(f"Skipped {len(skipped)} unreadable file(s): {skipped}")
    models = [m for m in MODELS if not (a.no_kernel and m not in TREE)]
    rows, shap_rank, t0 = [], {}, time.time()

    def add_row(split, fold, name, seed, r, shap_ms=None, n_shap=None):
        row = dict(split=split, fold=fold, model=name, seed=seed, macro_f1=r["macro_f1"],
                   **{f"recall_{CLASS_NAMES[c]}": r["recall"][c] for c in range(3)},
                   n_train=r["n_train"], n_test=r["n_test"], fit_s=r["fit_s"],
                   predict_ms_per_window=r["predict_ms_per_window"],
                   shap_ms_per_window=shap_ms, shap_windows=n_shap)
        rows.append(row)
        print(f"  {split:9s} {fold:22s} {name:12s} seed {seed}: macro-F1 {r['macro_f1']:.3f}  "
              f"recall {r['recall']}  [{time.time() - t0:.0f}s]", flush=True)

    # split A: recordings 1-14 train, 15-20 test (every bearing and condition on both sides)
    print("\nSplit A: recordings 1-14 train, 15-20 test")
    tr, te = rec <= 14, rec >= 15
    res["split_recording"] = {}
    for name in models:
        vecs = []
        for seed in range(a.seeds):
            m, r = fit_eval(name, seed, X[tr], y[tr], X[te], y[te], 3)
            g, ms, n = global_shap(name, m, X[tr], X[te], a.max_windows, a.kernel_windows, seed, a.nsamples, shap)
            r["global_shap"] = [round(float(v), 6) for v in g]
            r["shap_ms_per_window"] = ms
            vecs.append(g)
            add_row("recording", "rec1-14 -> rec15-20", name, seed, r, ms, n)
            res["split_recording"].setdefault(name, []).append(r)
        shap_rank[name] = np.mean(vecs, axis=0)

    # split B: unseen bearings, both directions
    print("\nSplit B: unseen bearings")
    res["split_bearing"] = {}
    in1 = np.isin(bearing, list(FOLD_1))
    for fold, (trm, tem) in {"K001,KI04,KA04 -> rest": (in1, ~in1),
                             "K002,KI14,KA15 -> rest": (~in1, in1)}.items():
        for name in models:
            for seed in range(a.seeds):
                _, r = fit_eval(name, seed, X[trm], y[trm], X[tem], y[tem], 3)
                add_row("bearing", fold, name, seed, r)
                res["split_bearing"].setdefault(fold, {}).setdefault(name, []).append(r)

    # ranking file
    res["shap_global_mean_abs"] = {n: [round(float(v), 6) for v in g] for n, g in shap_rank.items()}
    with open(a.out_prefix + "_shap_ranking.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature"] + [f"{n}_mean_abs_shap" for n in shap_rank] + [f"{n}_rank" for n in shap_rank])
        ranks = {n: np.argsort(np.argsort(-g)) + 1 for n, g in shap_rank.items()}
        for i, f in enumerate(C.FEATURE_NAMES):
            w.writerow([f] + [f"{shap_rank[n][i]:.6f}" for n in shap_rank] + [int(ranks[n][i]) for n in shap_rank])

    # optional: CWRU comparison
    if a.cwru:
        res["cwru_comparison"] = cwru_compare(a, models, shap_rank, shap)

    # optional: cross-condition
    if a.cross_condition:
        res["cross_condition"] = cross_condition(a, X, y, cond, rec, shap)

    with open(a.out_prefix + "_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(a.out_prefix + "_results.json", "w") as fh:
        json.dump(res, fh, indent=1)

    # short printout
    print("\n=== SUMMARY (macro-F1, mean over seeds) ===")
    print(f"{'model':12s} {'split A':>8s} {'split B fold1':>14s} {'split B fold2':>14s}")
    for name in models:
        fa = np.mean([r["macro_f1"] for r in res["split_recording"][name]])
        fb = [np.mean([r["macro_f1"] for r in res["split_bearing"][f][name]]) for f in res["split_bearing"]]
        print(f"{name:12s} {fa:8.3f} {fb[0]:14.3f} {fb[1]:14.3f}")
    print("\nTop 3 SHAP features on Paderborn (split A):")
    for n, g in shap_rank.items():
        print(f"  {n:12s} " + ", ".join(C.FEATURE_NAMES[i] for i in np.argsort(-g)[:3]))
    if a.cwru:
        print("\nCWRU vs Paderborn global SHAP ranking:")
        for n, c in res["cwru_comparison"]["per_model"].items():
            print(f"  {n:12s} rho {c['spearman_rho']}  top-3 shared {c['top3_shared']}/3  "
                  f"(CWRU top 3: {', '.join(c['cwru_top3'])})")
    print(f"\nDone in {time.time() - t0:.0f} s. Files: {a.out_prefix}_summary.csv, {a.out_prefix}_shap_ranking.csv, "
          f"{a.out_prefix}_results.json" + (", cwru_vs_paderborn_shap.csv" if a.cwru else "")
          + (f", {a.out_prefix}_cross_condition.csv" if a.cross_condition else ""))


def cwru_compare(a, models, pu_rank, shap):
    """Global SHAP ranking on CWRU (all fault sizes, train loads 0-2, test load 3) vs Paderborn."""
    print(f"\nCWRU comparison: loading {a.cwru}")
    C.FS = 12000                            # CWRU drive-end rate
    d = C.load_windows(a.cwru)
    if len(d["y"]) == 0:
        print("  No CWRU files found there, skipping the comparison.")
        return {"error": "no CWRU files found"}
    X, y, load = d["X"], d["y"], d["load"]
    tr, te = load <= 2, load == 3
    out = {"protocol": "CWRU all fault sizes, train loads 0-2, test load 3 (no recording in both)",
           "n_windows": int(len(y)), "per_model": {}}
    with open("cwru_vs_paderborn_shap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cwru_macro_f1_load3", "spearman_rho", "top3_shared", "cwru_top3", "paderborn_top3"])
        for name in models:
            vecs, f1s = [], []
            for seed in range(a.seeds):
                m, r = fit_eval(name, seed, X[tr], y[tr], X[te], y[te], len(C.CLASS_NAMES))
                g, _, _ = global_shap(name, m, X[tr], X[te], a.max_windows, a.kernel_windows, seed, a.nsamples, shap)
                vecs.append(g)
                f1s.append(r["macro_f1"])
            cg, pg = np.mean(vecs, axis=0), pu_rank[name]
            c = dict(cwru_macro_f1_load3=round(float(np.mean(f1s)), 3), spearman_rho=rho(cg, pg),
                     top3_shared=top3(cg, pg),
                     cwru_top3=[C.FEATURE_NAMES[i] for i in np.argsort(-cg)[:3]],
                     paderborn_top3=[C.FEATURE_NAMES[i] for i in np.argsort(-pg)[:3]],
                     cwru_global_mean_abs=[round(float(v), 6) for v in cg])
            out["per_model"][name] = c
            w.writerow([name, c["cwru_macro_f1_load3"], c["spearman_rho"], c["top3_shared"],
                        " | ".join(c["cwru_top3"]), " | ".join(c["paderborn_top3"])])
            print(f"  {name:12s} CWRU macro-F1 {c['cwru_macro_f1_load3']:.3f}  rho vs Paderborn {c['spearman_rho']}", flush=True)
    return out


def cross_condition(a, X, y, cond, rec, shap):
    """Train on N15_M07_F10 rec 1-14; test on rec 15-20 of the same condition and on each other condition."""
    print("\nCross-condition (tree models): train N15_M07_F10 recordings 1-14")
    tr = (cond == BASE_COND) & (rec <= 14)
    pools = {"same condition (rec 15-20)": (cond == BASE_COND) & (rec >= 15)}
    for c in sorted(set(cond.tolist()) - {BASE_COND}):
        pools[c] = cond == c
    out, rows = {}, []
    for name in [m for m in MODELS if m in TREE]:
        for seed in range(a.seeds):
            m = make_model(name, seed).fit(X[tr], y[tr])
            rng = np.random.RandomState(seed + 5)
            g = {}
            for p, mask in pools.items():
                idx = sample(np.flatnonzero(mask), a.max_windows, rng)
                pred = m.predict(X[mask])
                f1 = round(float(f1_score(y[mask], pred, average="macro", labels=[0, 1, 2])), 3)
                g[p] = np.abs(explain(name, m, X[tr], X[idx], seed, a.nsamples, shap)).mean(axis=(0, 2))
                ref = "same condition (rec 15-20)"
                r = dict(model=name, seed=seed, test_pool=p, macro_f1=f1,
                         global_shap_rho_vs_same=None if p == ref else rho(g[ref], g[p]),
                         top3_shared_vs_same=None if p == ref else top3(g[ref], g[p]))
                rows.append(r)
                out.setdefault(name, []).append(r)
                print(f"  {name:12s} seed {seed} {p:28s} macro-F1 {f1:.3f}  rho {r['global_shap_rho_vs_same']}", flush=True)
    with open(a.out_prefix + "_cross_condition.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description="Paderborn second-dataset experiment")
    ap.add_argument("folder", nargs="?", help="folder with the K001 ... KI14 bearing folders")
    ap.add_argument("--check", action="store_true", help="only list the files and show one signal")
    ap.add_argument("--cwru", default="", help="CWRU .mat folder, to compare SHAP rankings")
    ap.add_argument("--native", action="store_true", help="keep 64 kHz instead of resampling to 12 kHz")
    ap.add_argument("--no-kernel", action="store_true", help="skip SVM and kNN (Kernel SHAP is the slow part)")
    ap.add_argument("--cross-condition", action="store_true")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-windows", type=int, default=400, help="windows explained per tree model")
    ap.add_argument("--kernel-windows", type=int, default=150, help="windows explained per SVM/kNN")
    ap.add_argument("--nsamples", type=int, default=500, help="Kernel SHAP samples per window")
    ap.add_argument("--out-prefix", default="paderborn")
    a = ap.parse_args()
    if not a.folder:   # VS Code "Run" button: use data/paderborn next to this script
        a.folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "paderborn")
    if a.check:
        check(a.folder)
    else:
        run(a)


if __name__ == "__main__":
    main()
