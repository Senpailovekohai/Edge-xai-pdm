"""
SHAP stability under a fault-size shift: global, class-wise and single-window level  (v2).

What v1 showed (0.007 <-> 0.014 in): macro-F1 collapses, the global SHAP ranking barely moves, class-wise
and single-window results are mixed. Limits of v1: (a) in-domain and shifted pools shared the same Normal
windows; (b) the in-domain pool had one recording per fault class (load 3), so "fault size" and "another
recording" were mixed; (c) no uncertainty and no look at the kind of errors.

What v2 changes
  1. Normal windows are split by recording: in-domain gets Normal load 2, shifted pools get Normal load 3
     (use --shared-normal to reproduce v1).
  2. Two shifted pools are compared with the same in-domain pool:
       'shifted (all loads)' : size B at all loads + Normal load 3
       'shifted (load 3)'    : size B at load 3 only + Normal load 3   (same load as in-domain: fault size is
                                the main thing that differs; still a different recording)
  3. Class-wise results come with a noise reference (random halves of the in-domain windows of that class).
  4. Single-window: AUROC of SHAP-similarity vs a confidence baseline, with a 95% interval of the difference
     from resampling whole recordings; the share of errors that are "fault predicted as Normal"; and the AUROC
     restricted to windows predicted as a fault class.

Protocol (no recording is in both train and test)
  train          : fault size A at loads 0-2  +  Normal loads 0-1
  in-domain pool : size A at load 3           +  Normal load 2
  both directions are run (A -> B and B -> A)

Usage: python shap_stability.py <folder_with_mat_files> [--max-windows 400] [--out stability_results_v2.json]
                                [--shared-normal] [--boot 300]
Needs cwru_common.py in the same folder, shap, scikit-learn, scipy (xgboost optional).
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwru_common as C

warnings.filterwarnings("ignore", message="An input array is constant")  # a constant ranking gives no correlation (None)
NF = len(C.FEATURE_NAMES)
NC = len(C.CLASS_NAMES)


def make_models():
    m = {"RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=4, random_state=0, verbosity=0)
    except Exception:
        print("xgboost not installed: skipping XGBoost")
    m["HistGB"] = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    return m


def to_nfc(sv, n):
    """SHAP output -> array (n_windows, n_features, n_classes), for old and new shap formats."""
    if isinstance(sv, list):
        sv = np.stack([np.asarray(a) for a in sv], axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[:, :, None]
    if sv.shape[0] != n and sv.shape[-1] == n:
        sv = np.moveaxis(sv, -1, 0)
    return sv


def rho(a, b):
    r = spearmanr(a, b)[0]
    return None if np.isnan(r) else round(float(r), 3)


def top3(a, b):
    return len(set(np.argsort(a)[::-1][:3]) & set(np.argsort(b)[::-1][:3]))


def sample_idx(mask, k, rng):
    idx = np.flatnonzero(mask)
    return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))


def perm_imp(model, X, y):
    return permutation_importance(model, X, y, n_repeats=5, random_state=0, scoring="f1_macro").importances_mean


def auroc(score, wrong):
    """AUROC of `score` (higher = more suspicious) for detecting wrong predictions; None if one class only."""
    if wrong.sum() == 0 or wrong.sum() == len(wrong):
        return None
    return float(roc_auc_score(wrong, score))


def r3(x):
    return None if x is None else round(float(x), 3)


def similarity(phi, pred, ref):
    sim = np.full(len(pred), np.nan)
    for i in range(len(pred)):
        r = ref.get(int(pred[i]))
        if r is not None and np.std(phi[i]) > 0 and np.std(r) > 0:
            sim[i] = pearsonr(phi[i], r)[0]
    return sim


def boot_auroc_diff(sim, conf, wrong, rec, B, rng):
    """95% interval of AUROC(SHAP-similarity) - AUROC(confidence), resampling whole recordings."""
    ids = np.unique(rec)
    if len(ids) < 3:
        return None
    by = {r: np.flatnonzero(rec == r) for r in ids}
    diffs = []
    for _ in range(B):
        pick = np.concatenate([by[r] for r in rng.choice(ids, len(ids), replace=True)])
        a, b = auroc(-sim[pick], wrong[pick]), auroc(conf[pick], wrong[pick])
        if a is not None and b is not None:
            diffs.append(a - b)
    if len(diffs) < 20:
        return None
    return [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]


def run_direction(A, B, d, k, shap, rng, shared_normal, boot):
    X, y, size, load, rec = d["X"], d["y"], d["size"], d["load"], d["rec"]
    normal = size == 0
    train = ((size == A) & (load <= 2)) | (normal & (load <= 1))
    if shared_normal:
        n_id, n_sh = normal & (load >= 2), normal & (load >= 2)
    else:
        n_id, n_sh = normal & (load == 2), normal & (load == 3)
    pools = {"in-domain": ((size == A) & (load == 3)) | n_id,
             "shifted (all loads)": (size == B) | n_sh,
             "shifted (load 3)": ((size == B) & (load == 3)) | n_sh}
    idx = {n: sample_idx(m, k, rng) for n, m in pools.items()}
    res = {"train_windows": int(train.sum()),
           "pool_windows": {n: int(len(i)) for n, i in idx.items()},
           "pool_recordings": {n: int(len(np.unique(rec[i]))) for n, i in idx.items()},
           "models": {}}
    print(f"\n=== train on 0.{A:03d} in -> shift to 0.{B:03d} in  (train {int(train.sum())} windows) ===")
    print("  pools (windows / recordings): " +
          "; ".join(f"{n} {res['pool_windows'][n]}/{res['pool_recordings'][n]}" for n in idx))

    for name, model in make_models().items():
        model.fit(X[train], y[train])
        Xp, yp, rp, pred, prob = {}, {}, {}, {}, {}
        for pn, i in idx.items():
            Xp[pn], yp[pn], rp[pn] = X[i], y[i], rec[i]
            pred[pn] = model.predict(Xp[pn])
            prob[pn] = model.predict_proba(Xp[pn])
        out = {"macro_f1": {pn: r3(f1_score(yp[pn], pred[pn], average="macro")) for pn in idx}}
        print(f"\n{name}: macro-F1 " + ", ".join(f"{pn} {v:.3f}" for pn, v in out["macro_f1"].items()))

        try:
            sv = {pn: to_nfc(shap.TreeExplainer(model).shap_values(Xp[pn]), len(Xp[pn])) for pn in idx}
        except Exception as e:
            out["shap"] = f"failed: {type(e).__name__}: {str(e)[:150]}"
            print(f"  SHAP not available for this model: {out['shap']}")
            res["models"][name] = out
            continue
        if sv["in-domain"].shape[1:] != (NF, NC):
            out["shap"] = f"unexpected SHAP shape {sv['in-domain'].shape}"
            print("  " + out["shap"])
            res["models"][name] = out
            continue

        idm = "in-domain"
        # noise references from random halves of the in-domain pool
        fa = rng.permutation(np.flatnonzero(yp[idm] > 0))
        h1, h2 = fa[: len(fa) // 2], fa[len(fa) // 2:]
        noise_glob = rho(np.abs(sv[idm][h1]).mean(axis=(0, 2)), np.abs(sv[idm][h2]).mean(axis=(0, 2)))
        out["global_noise_reference_fault_windows"] = noise_glob
        # single-window reference profiles: correctly classified in-domain windows, per predicted class
        phi = {pn: np.stack([sv[pn][i, :, pred[pn][i]] for i in range(len(yp[pn]))]) for pn in idx}
        ok = pred[idm] == yp[idm]
        ref = {c: phi[idm][ok & (pred[idm] == c)].mean(0) for c in range(NC) if (ok & (pred[idm] == c)).sum() >= 3}

        out["shifted"] = {}
        for pn in [p for p in idx if p != idm]:
            o = {}
            # global
            g = {}
            for label, sel_id, sel_sh in (("all windows", np.ones(len(yp[idm]), bool), np.ones(len(yp[pn]), bool)),
                                          ("fault windows only", yp[idm] > 0, yp[pn] > 0)):
                a = np.abs(sv[idm][sel_id]).mean(axis=(0, 2))
                b = np.abs(sv[pn][sel_sh]).mean(axis=(0, 2))
                pa, pb = perm_imp(model, Xp[idm][sel_id], yp[idm][sel_id]), perm_imp(model, Xp[pn][sel_sh], yp[pn][sel_sh])
                g[label] = {"shap_rank_corr": rho(a, b), "shap_top3_overlap": top3(a, b), "perm_rank_corr": rho(pa, pb)}
            o["global"] = g
            # class-wise (with a noise reference from halves of the in-domain class windows)
            cw = {}
            for c in range(NC):
                a_, b_ = yp[idm] == c, yp[pn] == c
                if a_.sum() < 8 or b_.sum() < 5:
                    continue
                pa = np.abs(sv[idm][a_][:, :, c]).mean(0)
                pb = np.abs(sv[pn][b_][:, :, c]).mean(0)
                ia = rng.permutation(np.flatnonzero(a_))
                nz = rho(np.abs(sv[idm][ia[: len(ia) // 2]][:, :, c]).mean(0), np.abs(sv[idm][ia[len(ia) // 2:]][:, :, c]).mean(0))
                cw[C.CLASS_NAMES[c]] = {"rank_corr": rho(pa, pb), "top3_overlap": top3(pa, pb), "noise_reference": nz,
                                        "windows": [int(a_.sum()), int(b_.sum())],
                                        "recordings": [int(len(np.unique(rp[idm][a_]))), int(len(np.unique(rp[pn][b_])))]}
            o["class_wise"] = cw
            # single window
            sim = similarity(phi[pn], pred[pn], ref)
            wrong = pred[pn] != yp[pn]
            m = ~np.isnan(sim)
            conf = 1.0 - prob[pn].max(axis=1)
            a_s, a_c = auroc(-sim[m], wrong[m]), auroc(conf[m], wrong[m])
            fault_as_normal = wrong & (yp[pn] > 0) & (pred[pn] == 0)
            nn = m & (pred[pn] > 0)                              # windows predicted as a fault class
            o["single_window"] = {
                "windows": int(m.sum()), "wrong": int(wrong[m].sum()),
                "wrong_that_are_fault_predicted_as_normal": int(fault_as_normal[m].sum()),
                "mean_similarity_correct": r3(sim[m][~wrong[m]].mean()) if (~wrong[m]).any() else None,
                "mean_similarity_wrong": r3(sim[m][wrong[m]].mean()) if wrong[m].any() else None,
                "auroc_shap_similarity": r3(a_s), "auroc_confidence": r3(a_c),
                "auroc_diff_95ci_by_recording": boot_auroc_diff(sim[m], conf[m], wrong[m], rp[pn][m], boot, rng),
                "predicted_fault_only": {"windows": int(nn.sum()), "wrong": int(wrong[nn].sum()),
                                         "auroc_shap_similarity": r3(auroc(-sim[nn], wrong[nn])),
                                         "auroc_confidence": r3(auroc(conf[nn], wrong[nn]))}}
            out["shifted"][pn] = o

            print(f"  [{pn}]")
            for label, v in g.items():
                print(f"    global, {label:19s} SHAP rank corr {v['shap_rank_corr']} (top-3 {v['shap_top3_overlap']}/3); "
                      f"permutation importance {v['perm_rank_corr']}")
            print(f"    noise reference (in-domain halves, fault windows) {noise_glob}")
            for cn, v in cw.items():
                print(f"    class {cn:12s} rank corr {v['rank_corr']}  (noise {v['noise_reference']}, top-3 {v['top3_overlap']}/3, "
                      f"windows {v['windows']}, recordings {v['recordings']})")
            s = o["single_window"]
            print(f"    single window: wrong {s['wrong']}/{s['windows']} ({s['wrong_that_are_fault_predicted_as_normal']} are fault->Normal); "
                  f"similarity correct/wrong {s['mean_similarity_correct']}/{s['mean_similarity_wrong']}")
            print(f"      AUROC SHAP-similarity {s['auroc_shap_similarity']} vs confidence {s['auroc_confidence']}; "
                  f"difference 95% interval {s['auroc_diff_95ci_by_recording']}")
            p = s["predicted_fault_only"]
            print(f"      only windows predicted as a fault ({p['windows']}, wrong {p['wrong']}): "
                  f"AUROC SHAP-similarity {p['auroc_shap_similarity']} vs confidence {p['auroc_confidence']}")
        # confusion matrix of the main shifted pool, for reading the error types
        cm = confusion_matrix(yp["shifted (all loads)"], pred["shifted (all loads)"], labels=list(range(NC)))
        out["confusion_shifted_all_loads"] = {"labels": C.CLASS_NAMES, "rows_true_cols_pred": cm.tolist()}
        print("    confusion (rows true, cols predicted; " + ", ".join(C.CLASS_NAMES) + "): " + str(cm.tolist()))
        res["models"][name] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--max-windows", type=int, default=400, help="windows per pool to explain")
    ap.add_argument("--shared-normal", action="store_true", help="reproduce v1: same Normal windows in all pools")
    ap.add_argument("--boot", type=int, default=300, help="bootstrap repetitions (resampling recordings)")
    ap.add_argument("--sizes", default="", help="fault sizes to use, e.g. 7,14,21 (thousandths of an inch); default: all found")
    ap.add_argument("--out", default="stability_results_v2.json")
    a = ap.parse_args()
    print("Loading SHAP (the first import can take a minute)...", flush=True)
    import shap
    d = C.load_windows(a.folder)
    sizes = sorted(set(d["size"][d["size"] > 0].tolist()))
    if len(sizes) < 2:
        sys.exit("Need at least two fault sizes (e.g. 007 and 014).")
    print(f"fault sizes found (thousandths of an inch): {sizes}; windows: {len(d['y'])}; shap {shap.__version__}; "
          f"{'shared' if a.shared_normal else 'split by recording'} Normal windows")
    if a.sizes:
        sizes = [s for s in sizes if s in {int(v) for v in a.sizes.split(",")}]
        if len(sizes) < 2:
            sys.exit("--sizes leaves fewer than two fault sizes.")
    out = {"shap": shap.__version__, "max_windows": a.max_windows, "shared_normal": a.shared_normal, "directions": {}}
    for A in sizes:
        for B in sizes:
            if A != B:
                rng = np.random.RandomState(1000 * A + B)   # each direction has its own seed: results do not depend on which others are run
                out["directions"][f"{A}->{B}"] = run_direction(A, B, d, a.max_windows, shap, rng, a.shared_normal, a.boot)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
