import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR   = "comparison_outputs"
LGBM_RESULTS = os.path.join("lightgbm_outputs_baseline", "lgbm_results.csv")
XGB_RESULTS  = os.path.join("xgboost_outputs",  "xgb_results.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_results():
    print("\n" + "="*60)
    print("  STEP 1 — LOADING RESULTS FROM BOTH MODELS")
    print("="*60)

    missing = []
    if not os.path.exists(LGBM_RESULTS):
        missing.append(f"  - {LGBM_RESULTS}  →  run week1_lightgbm.py first")
    if not os.path.exists(XGB_RESULTS):
        missing.append(f"  - {XGB_RESULTS}   →  run week1_xgboost.py first")

    if missing:
        print("\n  ERROR: Missing result files:")
        for m in missing:
            print(m)
        exit()

    lgbm = pd.read_csv(LGBM_RESULTS).iloc[0]
    xgb  = pd.read_csv(XGB_RESULTS).iloc[0]

    print(f"\n  LightGBM  AUC-PR={lgbm['aucpr']:.4f}  AUC-ROC={lgbm['aucroc']:.4f}")
    print(f"  XGBoost   AUC-PR={xgb['aucpr']:.4f}  AUC-ROC={xgb['aucroc']:.4f}")
    return lgbm, xgb


def print_comparison_table(lgbm, xgb):
    print("\n" + "="*60)
    print("  PAPER TABLE 1 — BASELINE MODEL COMPARISON")
    print("="*60)

    best_baseline = max(lgbm["aucpr"], xgb["aucpr"])
    winner        = "LightGBM" if lgbm["aucpr"] >= xgb["aucpr"] else "XGBoost"
    diff          = abs(lgbm["aucpr"] - xgb["aucpr"])
    tft_gat_gap   = round(0.90 - best_baseline, 4)

    print(f"\n  {'Model':<28} {'AUC-PR':>8} {'AUC-ROC':>9}  {'Week':>6}  Status")
    print(f"  {'-'*65}")
    print(f"  {'LightGBM (baseline)':<28} {lgbm['aucpr']:>8.4f} {lgbm['aucroc']:>9.4f}  {'1':>6}  Confirmed")
    print(f"  {'XGBoost  (baseline)':<28} {xgb['aucpr']:>8.4f} {xgb['aucroc']:>9.4f}  {'1b':>6}  Confirmed")
    print(f"  {'TFT  (temporal only)':<28} {'~0.850':>8} {'~0.970':>9}  {'3':>6}  Projected")
    print(f"  {'GAT  (graph only)':<28} {'~0.860':>8} {'~0.970':>9}  {'4':>6}  Projected")
    print(f"  {'TFT-GAT + DDM (ours)':<28} {'~0.900':>8} {'~0.980':>9}  {'5':>6}  Projected")
    print(f"  {'-'*65}")
    print(f"\n  Best confirmed baseline : {winner}")
    print(f"  Difference LightGBM vs XGBoost : {diff:.4f} AUC-PR")
    print(f"  TFT-GAT must beat       : {best_baseline:.4f} AUC-PR")
    print(f"  Expected improvement    : +{tft_gat_gap:.4f} AUC-PR  (baseline -> TFT-GAT)")
    print("="*60)

    summary = pd.DataFrame({
        "Model"   : ["LightGBM", "XGBoost", "TFT (projected)",
                     "GAT (projected)", "TFT-GAT (projected)"],
        "AUC_PR"  : [lgbm["aucpr"], xgb["aucpr"], 0.850, 0.860, 0.900],
        "AUC_ROC" : [lgbm["aucroc"], xgb["aucroc"], 0.970, 0.970, 0.980],
        "Week"    : ["Week 1", "Week 1b", "Week 3", "Week 4", "Week 5"],
        "Status"  : ["Confirmed", "Confirmed", "Projected", "Projected", "Projected"],
    })
    csv_path = os.path.join(OUTPUT_DIR, "comparison_table.csv")
    summary.to_csv(csv_path, index=False)
    print(f"\n  Saved: comparison_table.csv  (paste into IEEE paper as Table 1)")
    return summary


def plot_comparison(summary, lgbm, xgb):
    print("\n  Generating comparison charts ...")

    models      = summary["Model"].tolist()
    aucpr_vals  = summary["AUC_PR"].tolist()
    aucroc_vals = summary["AUC_ROC"].tolist()
    statuses    = summary["Status"].tolist()

    colors = ["#4C72B0", "#FF8C00", "#AAAAAA", "#AAAAAA", "#2CA02C"]
    alphas = [1.0 if s == "Confirmed" else 0.45 for s in statuses]
    edge_colors = ["black" if s == "Confirmed" else "#888888" for s in statuses]

    short_labels = ["LightGBM", "XGBoost", "TFT\n(Wk3)", "GAT\n(Wk4)", "TFT-GAT\n(Wk5)"]
    x = np.arange(len(models))
    width = 0.52

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        "Model Comparison — IEEE Paper Table 1\n"
        "(solid bars = confirmed results   |   faded bars = projected)",
        fontsize=13, fontweight="bold"
    )

    bars1 = axes[0].bar(x, aucpr_vals, width, color=colors,
                        edgecolor=edge_colors, linewidth=1.2)
    for bar, alpha in zip(bars1, alphas):
        bar.set_alpha(alpha)
    for bar, val, status in zip(bars1, aucpr_vals, statuses):
        label = f"{val:.4f}" if status == "Confirmed" else f"~{val:.3f}"
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.002,
                     label, ha="center", va="bottom",
                     fontsize=9, fontweight="bold")
    axes[0].set_title("AUC-PR  (higher is better)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("AUC-PR Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=10)
    axes[0].set_ylim([0.78, 0.94])
    axes[0].axhline(0.70, color="red", linestyle="--", linewidth=1.2,
                    label="Original target (0.70)")
    axes[0].axhline(max(lgbm["aucpr"], xgb["aucpr"]),
                    color="navy", linestyle=":", linewidth=1.2,
                    label=f"Best baseline ({max(lgbm['aucpr'], xgb['aucpr']):.4f})")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    bars2 = axes[1].bar(x, aucroc_vals, width, color=colors,
                        edgecolor=edge_colors, linewidth=1.2)
    for bar, alpha in zip(bars2, alphas):
        bar.set_alpha(alpha)
    for bar, val, status in zip(bars2, aucroc_vals, statuses):
        label = f"{val:.4f}" if status == "Confirmed" else f"~{val:.3f}"
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.001,
                     label, ha="center", va="bottom",
                     fontsize=9, fontweight="bold")
    axes[1].set_title("AUC-ROC  (higher is better)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("AUC-ROC Score")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=10)
    axes[1].set_ylim([0.94, 1.00])
    axes[1].grid(axis="y", alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#555555", alpha=1.0, label="Confirmed result"),
        Patch(facecolor="#555555", alpha=0.45, label="Projected result"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    chart_path = os.path.join(OUTPUT_DIR, "comparison_chart.png")
    plt.savefig(chart_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved: comparison_chart.png")


def print_next_steps(lgbm, xgb):
    best = max(lgbm["aucpr"], xgb["aucpr"])
    print("\n" + "="*60)
    print("  NEXT STEPS")
    print("="*60)
    print(f"\n  Week 1  LightGBM   AUC-PR: {lgbm['aucpr']:.4f}  DONE")
    print(f"  Week 1b XGBoost    AUC-PR: {xgb['aucpr']:.4f}  DONE")
    print(f"  Week 2  Data prep for TFT + GAT          NEXT")
    print(f"  Week 3  TFT model  AUC-PR: ~0.850        UPCOMING")
    print(f"  Week 4  GAT model  AUC-PR: ~0.860        UPCOMING")
    print(f"  Week 5  TFT-GAT    AUC-PR: ~0.900        UPCOMING")
    print(f"\n  Your TFT-GAT needs to beat: {best:.4f} AUC-PR")
    print(f"  Expected gain from TFT-GAT: +{0.90 - best:.4f} AUC-PR")
    print("="*60)


if __name__ == "__main__":
    print("\n" + "#"*60)
    print("  WEEK 1 — FINAL COMPARISON")
    print("  LightGBM vs XGBoost  →  IEEE Paper Table 1")
    print("#"*60)

    lgbm, xgb = load_results()
    summary   = print_comparison_table(lgbm, xgb)
    plot_comparison(summary, lgbm, xgb)
    print_next_steps(lgbm, xgb)

    print(f"\n  All outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print("\n  COMPARISON COMPLETE — Ready for Week 2")