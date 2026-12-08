"""
CWRU baseline: 4 classes (Normal, Inner race, Ball, Outer race @6) x 4 loads (0-3 HP).
Drive-end channel, 12 kHz, 0.007" faults.

Compares two evaluation protocols:
  A) random window split (windows of the same recording appear in both train and test
     -> optimistic)
  B) leave-one-load-out (train on 3 loads, test on the unseen 4th load)

Usage: python cwru_baseline.py <folder_with_mat_files>
Needs cwru_common.py in the same folder.
"""
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import cwru_common as C


def models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
        "kNN(k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "HistGB": HistGradientBoostingClassifier(max_iter=100, random_state=0),
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    # no folder given (e.g. VS Code "Run" button): use the "data" folder next to this script
    folder = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    d = C.load_windows(folder, sizes={7})
    X, y, load, rec = d["X"], d["y"], d["load"], d["rec"]
    if len(X) == 0:
        sys.exit("No CWRU files found. Check the file names (see cwru_common.py).")
    print(f"windows: {len(X)}  features: {X.shape[1]}  recordings: {len(set(rec))}")
    for c in range(4):
        print(f"  {C.CLASS_NAMES[c]:12s} windows per load:",
              [int(((y == c) & (load == l)).sum()) for l in range(4)])

    print("\nA) Random window split (80/20, stratified) -- optimistic")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    for name, m in models().items():
        m.fit(Xtr, ytr)
        print(f"  {name:13s} macro-F1 = {f1_score(yte, m.predict(Xte), average='macro'):.4f}")

    print("\nB) Leave-one-load-out (train on 3 loads, test on unseen load)")
    res = {n: [] for n in models()}
    for L in range(4):
        tr, te = load != L, load == L
        row = []
        for name, m in models().items():
            m.fit(X[tr], y[tr])
            f = f1_score(y[te], m.predict(X[te]), average="macro")
            res[name].append(f)
            row.append(f"{name}={f:.3f}")
        print(f"  held-out load {L} HP: " + "  ".join(row))
    print("  mean +/- std over 4 folds:")
    for name, v in res.items():
        print(f"    {name:13s} {np.mean(v):.4f} +/- {np.std(v):.4f}")

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0).fit(X, y)
    order = np.argsort(rf.feature_importances_)[::-1][:6]
    print("\nTop RF impurity importances (not SHAP):")
    for i in order:
        print(f"    {C.FEATURE_NAMES[i]:14s} {rf.feature_importances_[i]:.3f}")
