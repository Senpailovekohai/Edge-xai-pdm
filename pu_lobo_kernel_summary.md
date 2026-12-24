# PU leave-bearings-out: kernel models (SVM-RBF, kNN5) vs tree models

Written 2026-12-22, after the run `py -u pu_lobo.py pu_features17.npz --models SVM-RBF,kNN5 --out pu_lobo_kernel.json`
finished (both output files written 03:54). Every number below is taken from `pu_lobo_kernel.json`, `pu_lobo_kernel.csv`,
`pu_lobo_tree.json` and `pu_lobo_tree.csv`. Nothing was rerun or recomputed except the fold-2 confusion matrices, which
are summed from the per-run `confusion` arrays stored in the JSON files.

**Setup differences to keep in mind (from the JSON headers):** each kernel model has 3 seeds per fold (18 runs) and
150 windows per pool. Each tree model has 10 seeds per fold (60 runs) and 400 windows per pool. Both use nsamples 500
and shap 0.53.0. The folds are the same for both: 6 folds, each holding out one healthy, one inner-race and one
outer-race bearing.

| fold | held-out bearings |
|---|---|
| 1 | K001 KI04 KA04 |
| 2 | K002 KI14 KA15 |
| 3 | K003 KI16 KA16 |
| 4 | K004 KI17 KA22 |
| 5 | K005 KI18 KA30 |
| 6 | K006 KI21 KA04 |

## 1. Held-out macro-F1

### Overall (all folds and seeds): mean ± sd [min–max]

| model | runs | F1 seen bearings | F1 held-out bearings |
|---|---|---|---|
| SVM-RBF | 18 | 0.981 ± 0.014 [0.944–1.0] | **0.554** ± 0.213 [0.208–0.853] |
| kNN5 | 18 | 0.983 ± 0.010 [0.96–1.0] | **0.602** ± 0.241 [0.277–0.98] |
| RandomForest | 60 | 0.983 ± 0.008 [0.956–0.997] | **0.575** ± 0.269 [0.144–0.937] |
| XGBoost | 60 | 0.991 ± 0.005 [0.974–1.0] | **0.553** ± 0.242 [0.159–0.922] |
| HistGB | 60 | 0.991 ± 0.005 [0.977–1.0] | **0.573** ± 0.225 [0.226–0.922] |

### Held-out F1 per fold (mean over seeds; sd for the kernel models)

| fold | SVM-RBF | kNN5 | RandomForest | XGBoost | HistGB |
|---|---|---|---|---|---|
| 1 | 0.645 (sd 0.048) | 0.673 (sd 0.039) | 0.747 | 0.636 | 0.649 |
| 2 | 0.221 (sd 0.009) | 0.312 (sd 0.029) | 0.191 | 0.202 | 0.266 |
| 3 | 0.828 (sd 0.022) | 0.971 (sd 0.008) | 0.893 | 0.898 | 0.895 |
| 4 | 0.535 (sd 0.028) | 0.509 (sd 0.025) | 0.488 | 0.503 | 0.506 |
| 5 | 0.357 (sd 0.014) | 0.340 (sd 0.022) | 0.295 | 0.317 | 0.346 |
| 6 | 0.737 (sd 0.018) | 0.807 (sd 0.009) | 0.833 | 0.760 | 0.774 |

Every model scores about 0.98–0.99 on bearings it has seen, and about 0.55–0.60 on held-out bearings. The ranking of
folds is the same for all five models: fold 3 is easiest and fold 2 hardest, with fold 5 close behind. Switching from
trees to kernel models changes the overall held-out F1 by at most about 0.05. kNN5 has the highest mean (0.602), but
the sd across runs (0.21–0.27) is several times larger than the gaps between models. Changing the model family does
not remove the drop on held-out bearings.

## 2. Recall for KA22 and KA30 (held-out outer-race bearings)

| model | KA22 (fold 4) mean [min–max] | KA30 (fold 5) mean [min–max] |
|---|---|---|
| SVM-RBF | 0.024 [0.0–0.05] (n 3) | 0.0 [0.0–0.0] (n 3) |
| kNN5 | 0.067 [0.042–0.085] (n 3) | 0.0 [0.0–0.0] (n 3) |
| RandomForest | 0.014 [0.0–0.038] (n 10) | 0.0 [0.0–0.0] (n 10) |
| XGBoost | 0.013 [0.0–0.033] (n 10) | 0.0 [0.0–0.0] (n 10) |
| HistGB | 0.008 [0.0–0.02] (n 10) | 0.0 [0.0–0.0] (n 10) |

KA30 is never recognised as an outer-race fault by any model in any run. KA22 is recognised in at most 8.5% of
windows (kNN5's best run). The kernel models do slightly better on KA22 (0.024 and 0.067, compared with 0.008–0.014
for the trees), but every model is close to zero. Both bearings fail in the same way for every model family.

Fold 2's outer-race bearing is also weak: KA15 recall is 0.051 for SVM-RBF, 0.195 for kNN5, and 0.029–0.099 for the
trees.

## 3. SHAP global rank correlation (seen vs held-out bearings) against the noise reference

The noise reference is the rank correlation between two random halves of the seen-bearing fault windows. A run "falls
below" when its seen-vs-held-out SHAP ρ is lower than its own noise reference.

### Per fold: ρ mean [min–max] / noise reference mean / runs below noise reference

| fold | SVM-RBF | kNN5 |
|---|---|---|
| 1 | 0.913 [0.897–0.941] / 0.935 / 2 of 3 | 0.727 [0.662–0.774] / 0.957 / 3 of 3 |
| 2 | 0.901 [0.888–0.918] / 0.966 / 3 of 3 | 0.790 [0.694–0.844] / 0.941 / 3 of 3 |
| 3 | 0.864 [0.818–0.906] / 0.959 / 3 of 3 | 0.716 [0.671–0.759] / 0.941 / 3 of 3 |
| 4 | 0.936 [0.912–0.953] / 0.969 / 2 of 3 | 0.797 [0.668–0.906] / 0.872 / 2 of 3 |
| 5 | 0.888 [0.868–0.912] / 0.960 / 3 of 3 | 0.848 [0.838–0.859] / 0.959 / 3 of 3 |
| 6 | 0.832 [0.809–0.847] / 0.942 / 3 of 3 | 0.576 [0.515–0.688] / 0.905 / 3 of 3 |
| **all** | 0.889 ± 0.040 / 0.955 / **16 of 18** | 0.742 ± 0.107 / 0.929 / **17 of 18** |

| fold | RandomForest ρ / noise / below | XGBoost ρ / noise / below | HistGB ρ / noise / below |
|---|---|---|---|
| 1 | 0.894 / 0.978 / 10 of 10 | 0.962 / 0.997 / 10 of 10 | 0.960 / 0.995 / 10 of 10 |
| 2 | 0.935 / 0.979 / 9 of 10 | 0.964 / 0.981 / 8 of 10 | 0.937 / 0.987 / 10 of 10 |
| 3 | 0.908 / 0.982 / 10 of 10 | 0.938 / 0.991 / 10 of 10 | 0.948 / 0.987 / 9 of 10 |
| 4 | 0.935 / 0.990 / 10 of 10 | 0.943 / 0.991 / 10 of 10 | 0.908 / 0.979 / 10 of 10 |
| 5 | 0.969 / 0.991 / 10 of 10 | 0.982 / 0.993 / 10 of 10 | 0.983 / 0.993 / 10 of 10 |
| 6 | 0.889 / 0.974 / 10 of 10 | 0.919 / 0.975 / 10 of 10 | 0.959 / 0.988 / 10 of 10 |
| **all** | 0.921 ± 0.035 / 0.982 / **59 of 60** | 0.951 ± 0.024 / 0.988 / **58 of 60** | 0.949 ± 0.027 / 0.988 / **59 of 60** |

All five models agree: in 209 of 216 runs, the global SHAP ranking on held-out bearings differs from the seen-bearing
ranking by more than sampling noise. Both kernel models have lower absolute ρ than the trees, especially kNN5 (mean
0.742, falling to 0.576 in fold 6). Their noise references are also lower (0.955 and 0.929, compared with 0.98–0.99),
because 150 windows per pool is a noisier estimate than 400. Compare ρ with each model's own noise reference rather
than ρ across model families.

**ρ does not track accuracy.** The fold with the highest ρ is not the one with the best F1. Fold 5 gives the highest ρ
for all three trees (0.969–0.983) and for kNN5 (0.848). For SVM-RBF it is mid-range at 0.888. Yet fold 5 is one of the
two worst folds for F1. A high global
ρ therefore did not indicate that the held-out bearings were classified well.

### Other columns, for reference (overall, from the CSVs)

| model | perm-importance ρ | AUROC SHAP | AUROC confidence | runs: SHAP worse / not distinguishable / SHAP better |
|---|---|---|---|---|
| SVM-RBF | 0.178 | 0.504 | 0.577 | 6 / 8 / 4 |
| kNN5 | 0.189 | 0.567 | 0.626 | 6 / 9 / 3 |
| RandomForest | 0.084 | 0.639 | 0.603 | 20 / 14 / 26 |
| XGBoost | 0.196 | 0.546 | 0.628 | 24 / 20 / 16 |
| HistGB | 0.205 | 0.517 | 0.608 | 30 / 19 / 11 |

For the kernel models, SHAP-similarity AUROC for spotting wrong predictions (0.504 and 0.567) is below the
confidence-based AUROC (0.577 and 0.626). In most runs the two are not distinguishable, or SHAP is worse. This matches
the tree results, except that RandomForest is the only model where SHAP comes out better more often (26 runs better,
20 worse).

## 4. Fold 2 (K002, KI14, KA15): what each bearing is predicted as — first hypothesis

`pu_lobo_confusion.py` was asked for but does not exist in `pdm` or anywhere under `Research materials`. This table
comes from the confusion matrices already stored per run in the JSON files (true class × predicted class on the
held-out pool, `pu_lobo.py:169`). Each fold holds out exactly one bearing per class (`pu_lobo.py:71`), so each
confusion row in fold 2 is one bearing. The tree output is saved in `pu_lobo_tree_fold2_confusion.txt`. The helper
script is kept outside the project, in the session scratchpad.

Windows summed over seeds, shown as share of that bearing's windows:

| bearing (true class) | model | → Normal | → InnerRace | → OuterRace | majority |
|---|---|---|---|---|---|
| K002 (Normal) | RandomForest | 19.7% | 2.8% | **77.4%** | OuterRace (10 of 10 seeds) |
| | XGBoost | 16.0% | 9.4% | **74.6%** | OuterRace (10 of 10) |
| | HistGB | 21.2% | 4.8% | **74.0%** | OuterRace (10 of 10) |
| | SVM-RBF | 11.3% | 2.5% | **86.2%** | OuterRace (3 of 3) |
| | kNN5 | 20.1% | 2.5% | **77.4%** | OuterRace (3 of 3) |
| KI14 (InnerRace) | RandomForest | **59.5%** | 28.3% | 12.2% | Normal (10 of 10) |
| | XGBoost | **67.7%** | 29.3% | 3.0% | Normal (10 of 10) |
| | HistGB | **48.8%** | 44.1% | 7.2% | Normal in 6, InnerRace in 4 |
| | SVM-RBF | 13.6% | **64.4%** | 22.0% | InnerRace (3 of 3) |
| | kNN5 | 19.5% | **63.6%** | 16.9% | InnerRace (3 of 3) |
| KA15 (OuterRace) | RandomForest | **87.0%** | 10.2% | 2.8% | Normal (10 of 10) |
| | XGBoost | **78.9%** | 11.9% | 9.1% | Normal (10 of 10) |
| | HistGB | **70.6%** | 19.5% | 10.0% | Normal (10 of 10) |
| | SVM-RBF | 16.8% | **78.0%** | 5.2% | InnerRace (3 of 3) |
| | kNN5 | 13.3% | **67.1%** | 19.7% | InnerRace (3 of 3) |

**First hypothesis (not yet tested):**

- **K002 looks like an outer-race fault to every model.** Between 74% and 86% of its windows are called OuterRace by
  all five models and in every seed. Because all model families agree so strongly, this most likely comes from the
  K002 recordings themselves, not from any one classifier. Possible causes include its operating conditions or
  something in the signal that resembles the outer-race bearings in training. A labelling or recording difference is
  also possible.
- **KA15 is not seen as an outer-race fault, but the wrong class depends on the model family.** The trees call it
  Normal (71–87%). SVM-RBF and kNN5 call it InnerRace (67–78%). So at least in feature space, the healthy K002 and the
  outer-race KA15 look like they have swapped places for the trees. The kernel models still reject KA15 as outer-race,
  but put it with inner-race instead of healthy. The likely cause is distance-based models responding to a different
  part of the feature space than the tree splits do.
- **KI14 is the one clear kernel advantage.** The kernel models identify it correctly in about 64% of windows; the
  trees mostly call it Normal. This partly explains why kNN5's fold-2 F1 (0.312) is higher than the trees'
  (0.191–0.266), even though K002 and KA15 still fail.
- **Next checks:** compare the K002 and KA15 feature distributions (rms, kurtosis, band energies) with the healthy and
  outer-race training bearings, split by operating condition; look at which features drive the OuterRace calls on K002
  (per-window SHAP); and check whether KA15's damage type or extent differs from the other KA bearings used for
  training. The kernel fold-2 runs have only 3 seeds × 150 windows (159–173 windows per bearing in total), so treat
  their percentages as rougher than the trees'.

## Bottom line

- Changing from trees to SVM-RBF or kNN5 does not fix the drop on held-out bearings: overall held-out F1 is 0.554–0.602
  for the kernel models and 0.553–0.575 for the trees.
- The same bearings fail for every model: KA30 has 0 recall everywhere, KA22 at most 0.085, and fold 2 is the worst
  fold for all five models.
- In 16 of 18 (SVM-RBF), 17 of 18 (kNN5) and 58–59 of 60 (trees) runs, the SHAP global ranking on held-out bearings
  falls below the noise reference. A high ρ does not indicate good held-out accuracy (fold 5).
- Because all models fail on the same bearings, the problem looks like the data (bearing-to-bearing differences), not
  the choice of model. Fold 2 (K002 predicted as outer-race; KA15 predicted as healthy or inner-race) is the first place
  to look.
