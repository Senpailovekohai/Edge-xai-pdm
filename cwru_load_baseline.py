"""
Clean load-only baseline for the fault-size study (no SHAP needed, runs in about a minute).

Question: for each fault size A, how well do the models do when ONLY THE LOAD changes?
(fault size is the same in training and test, so any drop is caused by the load)

Part 1  "E4 in-domain split": exactly the split of shap_stability.py
        train = size A at loads 0-2 + Normal at loads 0-1
        test  = size A at load 3     + Normal at load 2           (all windows, not sampled)
Part 2  leave-one-load-out (4 folds): train on three loads, test on the fourth load
        (Normal windows of the held-out load are held out too)

Usage:  py cwru_load_baseline.py data --out load_baseline.json
        py cwru_load_baseline.py data --all-models --out load_baseline.json
Needs cwru_common.py in the same folder.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import cwru_common as C


def make_models(all_models):
    m = {"RandomForest": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = lambda: XGBClassifier(n_estimators=100, max_depth=4, random_state=0, verbosity=0)
    except ImportError:
        print("xgboost not installed: skipping XGBoost")
    m["HistGB"] = lambda: HistGradientBoostingClassifier(max_iter=100, random_state=0)
    if all_models:
        m["SVM-RBF"] = lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
        m["kNN(k=5)"] = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    return m


def evaluate(make, X, y, tr, te):
    """fit on tr, test on te -> macro-F1, per-class recall, confusion matrix (rows = true, cols = predicted)"""
    model = make()
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    cm = confusion_matrix(y[te], pred, labels=[0, 1, 2, 3])
    rec = [float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i in range(4)]
    return {"macro_f1": float(f1_score(y[te], pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
            "recall": rec, "confusion": cm.tolist(), "n_train": int(tr.sum()), "n_test": int(te.sum())}


def fmt(v):
    return "  n/a" if v is None else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--all-models", action="store_true", help="also SVM and kNN")
    ap.add_argument("--out", default="load_baseline.json")
    a = ap.parse_args()
    d = C.load_windows(a.folder)
    if len(d["y"]) == 0:
        sys.exit("No CWRU files found.")
    X, y, size, load = d["X"], d["y"], d["size"], d["load"]
    sizes = sorted(set(size[size > 0].tolist()))
    normal = size == 0
    print(f"windows {len(y)}; fault sizes {sizes}; Normal windows per load: "
          f"{[int((normal & (load == l)).sum()) for l in range(4)]}")
    models = make_models(a.all_models)
    out = {"sizes": {}}
    for A in sizes:
        fa = size == A
        print(f"\n================ fault size 0.{A:03d} in ================")
        res = {"e4_split": {}, "leave_one_load_out": {}}
        # Part 1: split of shap_stability.py
        tr = (fa & (load <= 2)) | (normal & (load <= 1))
        te = (fa & (load == 3)) | (normal & (load == 2))
        print(f"Part 1: E4 in-domain split (train {int(tr.sum())}, test {int(te.sum())} windows)")
        print("  model          macro-F1 | recall: Normal Inner Ball Outer")
        for name, mk in models.items():
            r = evaluate(mk, X, y, tr, te)
            res["e4_split"][name] = r
            print(f"  {name:13s}   {r['macro_f1']:.3f}   |         " + "  ".join(f"{fmt(v):>5s}" for v in r["recall"]))
        # Part 2: leave-one-load-out
        print("Part 2: leave-one-load-out (held-out load: macro-F1)")
        hdr = "  model          " + "  ".join(f"load{l}" for l in range(4)) + "    mean   min"
        print(hdr)
        for name, mk in models.items():
            folds = []
            for L in range(4):
                tr = (fa | normal) & (load != L)
                te = (fa | normal) & (load == L)
                folds.append(evaluate(mk, X, y, tr, te))
            f1s = [f["macro_f1"] for f in folds]
            res["leave_one_load_out"][name] = {"folds": folds, "mean": float(np.mean(f1s)), "min": float(np.min(f1s))}
            print(f"  {name:13s}  " + "  ".join(f"{v:.3f}" for v in f1s) + f"   {np.mean(f1s):.3f}  {np.min(f1s):.3f}")
        # recall per class of the worst fold (which class fails?)
        print("Recall per class in each held-out load (Normal Inner Ball Outer):")
        for name in models:
            for L, f in enumerate(res["leave_one_load_out"][name]["folds"]):
                if f["macro_f1"] < 0.95:
                    print(f"  {name:13s} load {L}: " + "  ".join(f"{fmt(v):>5s}" for v in f["recall"]))
        out["sizes"][f"{A}"] = res
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
