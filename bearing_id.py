import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

d = np.load("pu_features17.npz", allow_pickle=True)
X, y, bearing, run = d["X"], d["y"], d["bearing"], d["run"]
names = np.unique(bearing)
b = np.searchsorted(names, bearing)

def cv_predict(labels):
    pred = np.empty_like(labels)
    for tr, te in GroupKFold(n_splits=5).split(X, labels, groups=run):
        m = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
        m.fit(X[tr], labels[tr])
        pred[te] = m.predict(X[te])
    return pred

for target, labels in [("bearing ID (17)", b), ("damage class", y)]:
    pred = cv_predict(labels)
    print(target, "| accuracy %.3f | macro-F1 %.3f"
          % (accuracy_score(labels, pred), f1_score(labels, pred, average="macro")))
    if target.startswith("bearing"):
        cm = confusion_matrix(labels, pred)
        for i, n in enumerate(names):
            row = cm[i].copy(); row[i] = 0
            print("  %s recall %.3f | most confused with %s"
                  % (n, cm[i, i] / cm[i].sum(), names[row.argmax()]))