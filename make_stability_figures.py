"""Figures + summary CSV from stability_results_v3.json.  Usage: python make_stability_figures.py stability_results_v3.json outdir"""
import json, sys, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

J = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
POOL = "shifted (all loads)"
MODELS = ["RandomForest", "XGBoost", "HistGB"]
COL = {"RandomForest": "#2a78d6", "XGBoost": "#eb6834", "HistGB": "#1baf7a"}
MK = {"RandomForest": "o", "XGBoost": "s", "HistGB": "^"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
dirs = list(J["directions"])
lab = lambda d: "0.%03d→0.%03d" % tuple(int(v) for v in d.split("->"))

rows = []
for d in dirs:
    for m in MODELS:
        r = J["directions"][d]["models"][m]; s = r["shifted"][POOL]; sw = s["single_window"]
        cw = s["class_wise"]
        rows.append(dict(direction=lab(d), model=m, f1_in_domain=r["macro_f1"]["in-domain"], f1_shifted=r["macro_f1"][POOL],
            global_shap_rho=s["global"]["all windows"]["shap_rank_corr"], global_perm_rho=s["global"]["all windows"]["perm_rank_corr"],
            noise_ref=r["global_noise_reference_fault_windows"],
            cls_min_rho=min(cw[c]["rank_corr"] for c in cw if c != "Normal"),
            n_wrong=sw["wrong"], fault_to_normal=sw["wrong_that_are_fault_predicted_as_normal"],
            auroc_shap=sw["auroc_shap_similarity"], auroc_conf=sw["auroc_confidence"],
            diff_lo=(sw["auroc_diff_95ci_by_recording"] or [None, None])[0], diff_hi=(sw["auroc_diff_95ci_by_recording"] or [None, None])[1]))
with open(os.path.join(OUT, "stability_summary_v3.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- Fig 1: global SHAP ranking vs accuracy
fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
for m in MODELS:
    for r in [x for x in rows if x["model"] == m]:
        clean = r["f1_in_domain"] >= 0.9
        ax.scatter(r["f1_shifted"], r["global_shap_rho"], s=46, marker=MK[m], linewidths=1.4,
                   facecolors=COL[m] if clean else "white", edgecolors=COL[m], zorder=3)
ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3))); ax.text(0.745, 1.002, "same ranking (ρ = 1)", ha="right", va="bottom", color=MUTED, fontsize=8)
ax.set_xlim(0.1, 0.75); ax.set_ylim(0.86, 1.012)
ax.set_xlabel("Macro-F1 on the shifted fault size (lower = more accuracy lost)"); ax.set_ylabel("Spearman ρ of global SHAP ranking\nvs in-domain")
h = [Line2D([], [], marker=MK[m], ls="", color=COL[m], label=m) for m in MODELS]
h += [Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, label="in-domain F1 ≥ 0.9"), Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="in-domain F1 < 0.9")]
ax.legend(handles=h, loc="lower right", frameon=False, fontsize=8, ncol=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_global_shap_vs_f1.png")); plt.close(fig)

# ---- Fig 2: class-wise ranking, per model and fault class
CL = ["InnerRace", "Ball", "OuterRace@6"]
fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=200)
xs, ticks = 0, []
for m in MODELS:
    for c in CL:
        vals = [J["directions"][d]["models"][m]["shifted"][POOL]["class_wise"][c]["rank_corr"] for d in dirs]
        jit = np.linspace(-0.18, 0.18, len(vals))
        ax.scatter(xs + jit, vals, s=26, marker=MK[m], color=COL[m], zorder=3)
        ax.hlines(np.median(vals), xs - 0.3, xs + 0.3, color=INK, lw=1.4, zorder=4)
        ticks.append((xs, c)); xs += 1
    xs += 0.6
ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], rotation=0, fontsize=7.5)
ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
ax.set_ylim(0.35, 1.03); ax.set_ylabel("Spearman ρ, class-wise SHAP ranking\n(6 directions per column; bar = median)")
for i, m in enumerate(MODELS):
    ax.text(i * 3.6 + 1, 0.36, m, ha="center", va="bottom", fontsize=8.5, color=COL[m], fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_classwise_shap.png")); plt.close(fig)

# ---- Fig 3: AUROC(SHAP similarity) - AUROC(confidence)
fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=200)
y = 0; yt = []; yl = []
for m in MODELS:
    for r in [x for x in rows if x["model"] == m]:
        if r["diff_lo"] is None: y += 1; continue
        diff = r["auroc_shap"] - r["auroc_conf"]
        ax.hlines(y, r["diff_lo"], r["diff_hi"], color=COL[m], lw=2)
        ax.scatter([diff], [y], s=30, marker=MK[m], color=COL[m], zorder=3)
        yt.append(y); yl.append(r["direction"]); y += 1
    y += 0.8
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("AUROC(SHAP similarity) − AUROC(confidence)\n← SHAP worse at flagging errors       SHAP better →   (95% CI, bootstrap by recording)")
ax.grid(axis="y", visible=False)
yy = 0
for m in MODELS:
    ax.text(0.99, yy + 2.5, m, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=COL[m], fontweight="bold"); yy += 6.8
ax.set_xlim(-1.05, 1.05)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_error_detection_auroc.png")); plt.close(fig)
print("done", OUT)
