"""
CWRU fault-SIZE shift: train on one fault size, test on the others.

Protocol (the training set is identical for the in-domain and the cross-size test, so the
two scores are comparable, and no recording is ever in both train and test):
  train : fault windows of size A at loads 0-2  +  Normal windows from loads 0-1
  in-domain test : fault windows of size A at load 3  +  Normal windows from loads 2-3
  cross-size test: fault windows of size B (all loads) +  Normal windows from loads 2-3

Also reports how the *explanation* changes: global feature rankings of the Random Forest,
computed on the in-domain test set and on each cross-size test set, compared by Spearman
rank correlation (1.0 = same ranking). Uses SHAP if installed, else permutation importance.

Usage: python cwru_severity_shift.py <folder_with_mat_files> [--no-shap]
Needs cwru_common.py in the same folder and at least two fault sizes (e.g. 007 and 014).
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import cwru_common as C

try:
    print("Loading SHAP... the first time can take 1-3 minutes (matplotlib builds its cache). Do not press Ctrl+C.", flush=True)
    import shap
except Exception:
    shap = None
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def models():
    m = {
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
        "kNN(k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "HistGB": HistGradientBoostingClassifier(max_iter=100, random_state=0),
    }
    if XGBClassifier is not None:
        m["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=4, random_state=0, verbosity=0)
    return m


def shap_global(rf, X, max_rows=300):
    """Mean |SHAP| per feature for a fitted RandomForest (handles old and new shap output shapes)."""
    if len(X) > max_rows:
        X = X[np.random.RandomState(0).choice(len(X), max_rows, replace=False)]
    sv = shap.TreeExplainer(rf).shap_values(X)
    if isinstance(sv, list):                    # old shap: list of (n, f) per class
        return np.abs(np.array(sv)).mean(axis=(0, 1))
    sv = np.asarray(sv)
    return np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)


def global_importance(rf, X, y, use_shap):
    if use_shap:
        return shap_global(rf, X)
    return permutation_importance(rf, X, y, n_repeats=5, random_state=0,
                                  scoring="f1_macro").importances_mean


def top(imp, k=3):
    return ", ".join(C.FEATURE_NAMES[i] for i in np.argsort(imp)[::-1][:k])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    # no folder given (e.g. VS Code "Run" button): use the "data" folder next to this script
    folder = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    use_shap = shap is not None and "--no-shap" not in sys.argv
    d = C.load_windows(folder)
    X, y, size, load = d["X"], d["y"], d["size"], d["load"]
    sizes = sorted(set(size[size > 0].tolist()))
    print(f"fault sizes found (thousandths of an inch): {sizes}")
    if len(sizes) < 2:
        sys.exit("Need at least two fault sizes (e.g. 007 and 014). Download more CWRU files.")
    for s in sizes:
        print(f"  size 0.{s:03d} in: classes present =",
              sorted({C.CLASS_NAMES[c] for c in set(y[size == s].tolist())}))
    normal = size == 0
    print(f"explanation ranking method: {'SHAP (TreeExplainer)' if use_shap else 'permutation importance (SHAP not installed)'}\n")

    names = list(models())
    print("Macro-F1.  rows = train size, columns = test set")
    for A in sizes:
        train = ((size == A) & (load <= 2)) | (normal & (load <= 1))
        test_pools = {f"in-domain 0.{A:03d}": ((size == A) & (load == 3)) | (normal & (load >= 2))}
        for B in sizes:
            if B != A:
                test_pools[f"-> 0.{B:03d}"] = (size == B) | (normal & (load >= 2))
        print(f"\ntrain on 0.{A:03d} in  ({int(train.sum())} windows)")
        print("  " + "test set".ljust(18) + "".join(n.rjust(14) for n in names))
        fitted = {n: m.fit(X[train], y[train]) for n, m in models().items()}
        for label, mask in test_pools.items():
            row = [f1_score(y[mask], fitted[n].predict(X[mask]), average="macro") for n in names]
            print("  " + label.ljust(18) + "".join(f"{v:14.3f}" for v in row))
        rf = fitted["RandomForest"]
        for label, mask in list(test_pools.items())[1:]:
            rec = recall_score(y[mask], rf.predict(X[mask]), average=None, labels=[0, 1, 2, 3])
            print(f"  RF per-class recall {label}: " +
                  ", ".join(f"{C.CLASS_NAMES[c]}={rec[c]:.2f}" for c in range(4)))

        base_label = f"in-domain 0.{A:03d}"
        base = global_importance(rf, X[test_pools[base_label]], y[test_pools[base_label]], use_shap)
        print(f"  top-3 features, {base_label}: {top(base)}")
        for label, mask in list(test_pools.items())[1:]:
            imp = global_importance(rf, X[mask], y[mask], use_shap)
            rho = spearmanr(base, imp)[0]
            print(f"  top-3 features, {label}: {top(imp)}   rank correlation vs in-domain = {rho:.2f}")
