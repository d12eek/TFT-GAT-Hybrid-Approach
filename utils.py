import os
import gc
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 80)

DATA_DIR   = "Data"
SEED       = 42
N_FOLDS    = 5
THRESHOLD  = 0.5


def reduce_memory(df, label=""):
    before = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object:
            continue
        col_min = df[col].min()
        col_max = df[col].max()
        if np.issubdtype(dtype, np.integer):
            for int_type in [np.int8, np.int16, np.int32, np.int64]:
                info = np.iinfo(int_type)
                if col_min >= info.min and col_max <= info.max:
                    df[col] = df[col].astype(int_type)
                    break
        else:
            for float_type in [np.float32, np.float64]:
                info = np.finfo(float_type)
                if col_min >= info.min and col_max <= info.max:
                    df[col] = df[col].astype(float_type)
                    break
    after = df.memory_usage(deep=True).sum() / 1024**2
    pct = 100 * (before - after) / before
    print(f"    [{label}] Memory: {before:.1f} MB -> {after:.1f} MB ({pct:.1f}% saved)")
    return df


def save_fig(filename, output_dir):
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"    Saved: {filename}")


def load_data():
    print("\n" + "="*60)
    print("  STEP 1 — LOADING DATA")
    print("="*60)
    t0 = time.time()
    train_txn = pd.read_csv(os.path.join(DATA_DIR, "train_transaction.csv"))
    train_id  = pd.read_csv(os.path.join(DATA_DIR, "train_identity.csv"))
    test_txn  = pd.read_csv(os.path.join(DATA_DIR, "test_transaction.csv"))
    test_id   = pd.read_csv(os.path.join(DATA_DIR, "test_identity.csv"))
    print(f"  train_transaction : {train_txn.shape[0]:>7,} rows x {train_txn.shape[1]} cols")
    print(f"  train_identity    : {train_id.shape[0]:>7,} rows x {train_id.shape[1]} cols")
    print(f"  test_transaction  : {test_txn.shape[0]:>7,} rows x {test_txn.shape[1]} cols")
    print(f"  test_identity     : {test_id.shape[0]:>7,} rows x {test_id.shape[1]} cols")
    print(f"  Loaded in {time.time() - t0:.1f}s")
    return train_txn, train_id, test_txn, test_id


def run_eda(train_txn, train_id, output_dir):
    print("\n" + "="*60)
    print("  STEP 2 — EDA")
    print("="*60)

    fraud_rate = train_txn["isFraud"].mean()
    counts     = train_txn["isFraud"].value_counts().sort_index()
    print(f"\n  Legitimate : {counts[0]:>7,}  ({100*(1-fraud_rate):.2f}%)")
    print(f"  Fraud      : {counts[1]:>7,}  ({100*fraud_rate:.2f}%)")
    print(f"  Ratio      : 1 fraud per ~{counts[0]//counts[1]} legit txns")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("EDA 1 — Class Balance", fontsize=14, fontweight="bold")
    axes[0].bar(["Legitimate (0)", "Fraud (1)"], counts.values,
                color=["#4C72B0", "#DD4444"], edgecolor="black", width=0.5)
    axes[0].set_title("Transaction Counts")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 1000, f"{v:,}", ha="center", fontsize=11, fontweight="bold")
    axes[1].pie(counts.values,
                labels=[f"Legitimate\n{counts[0]:,}", f"Fraud\n{counts[1]:,}"],
                autopct="%1.2f%%", colors=["#4C72B0", "#DD4444"],
                startangle=90, explode=(0, 0.08))
    axes[1].set_title("Proportion")
    save_fig("eda_1_class_balance.png", output_dir)

    missing_txn = train_txn.drop(columns=["isFraud"]).isnull().mean()
    missing_id  = train_id.isnull().mean()
    combined_missing = (
        pd.concat([missing_txn, missing_id])
        .sort_values(ascending=False)
    )
    top_missing = combined_missing[combined_missing > 0].head(40)
    print(f"\n  Top 5 columns with most missing data:")
    print(top_missing.head(5).to_string())

    fig, ax = plt.subplots(figsize=(16, 6))
    colors = ["#DD4444" if v > 0.9 else "#FF8C00" if v > 0.5 else "#4C72B0"
              for v in top_missing.values]
    top_missing.plot(kind="bar", ax=ax, color=colors, edgecolor="black", width=0.8)
    ax.set_title("EDA 2 — Missing Value Fraction (Top 40 Columns)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Fraction Missing")
    ax.axhline(0.9, color="darkred",    linestyle="--", linewidth=1.5, label="90% drop threshold")
    ax.axhline(0.5, color="darkorange", linestyle="--", linewidth=1.5, label="50% high-missing")
    ax.legend(fontsize=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    save_fig("eda_2_missing_values.png", output_dir)

    legit = train_txn[train_txn["isFraud"] == 0]["TransactionAmt"]
    fraud = train_txn[train_txn["isFraud"] == 1]["TransactionAmt"]
    print(f"\n  Legit  median=${legit.median():.2f}  mean=${legit.mean():.2f}")
    print(f"  Fraud  median=${fraud.median():.2f}  mean=${fraud.mean():.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("EDA 3 — Transaction Amount Distribution", fontsize=14, fontweight="bold")
    axes[0].hist(legit.clip(0, 1500), bins=60, alpha=0.65, color="#4C72B0", label="Legitimate", density=True)
    axes[0].hist(fraud.clip(0, 1500), bins=60, alpha=0.65, color="#DD4444", label="Fraud", density=True)
    axes[0].set_title("Raw Amount (clipped at $1500)")
    axes[0].set_xlabel("Amount ($)"); axes[0].set_ylabel("Density"); axes[0].legend()
    axes[1].hist(np.log1p(legit), bins=60, alpha=0.65, color="#4C72B0", label="Legitimate", density=True)
    axes[1].hist(np.log1p(fraud), bins=60, alpha=0.65, color="#DD4444", label="Fraud", density=True)
    axes[1].set_title("log(1 + Amount)"); axes[1].set_xlabel("log Amount"); axes[1].legend()
    axes[2].boxplot([np.log1p(legit), np.log1p(fraud)],
                    labels=["Legitimate", "Fraud"], patch_artist=True,
                    boxprops=dict(facecolor="#AEC6E8"),
                    medianprops=dict(color="black", linewidth=2))
    axes[2].set_title("Box-plot: log(1 + Amount)"); axes[2].set_ylabel("log Amount")
    save_fig("eda_3_transaction_amount.png", output_dir)

    train_copy = train_txn.copy()
    train_copy["day"]  = train_copy["TransactionDT"] // 86400
    train_copy["hour"] = (train_copy["TransactionDT"] // 3600) % 24

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("EDA 4 — Temporal Patterns", fontsize=14, fontweight="bold")
    axes[0, 0].hist(train_copy["day"], bins=100, color="#4C72B0", edgecolor="none")
    axes[0, 0].set_title("All Transactions — Daily Volume")
    axes[0, 0].set_xlabel("Day"); axes[0, 0].set_ylabel("Count")
    axes[0, 1].hist(train_copy[train_copy["isFraud"] == 1]["day"], bins=100, color="#DD4444", edgecolor="none")
    axes[0, 1].set_title("Fraud Transactions — Daily Volume")
    axes[0, 1].set_xlabel("Day"); axes[0, 1].set_ylabel("Count")
    hourly_rate = train_copy.groupby("hour")["isFraud"].mean()
    axes[1, 0].bar(hourly_rate.index, hourly_rate.values, color="#FF8C00", edgecolor="black", width=0.8)
    axes[1, 0].axhline(fraud_rate, color="red", linestyle="--", label=f"Overall {fraud_rate:.3f}")
    axes[1, 0].set_title("Fraud Rate by Hour"); axes[1, 0].set_xlabel("Hour"); axes[1, 0].legend()
    h_legit = train_copy[train_copy["isFraud"] == 0].groupby("hour").size()
    h_fraud = train_copy[train_copy["isFraud"] == 1].groupby("hour").size()
    axes[1, 1].plot(h_legit.index, h_legit.values, color="#4C72B0", label="Legitimate", linewidth=2)
    axes[1, 1].plot(h_fraud.index, h_fraud.values, color="#DD4444", label="Fraud", linewidth=2)
    axes[1, 1].set_title("Volume by Hour"); axes[1, 1].set_xlabel("Hour"); axes[1, 1].legend()
    plt.tight_layout()
    save_fig("eda_4_temporal_patterns.png", output_dir)

    cat_cols = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    fig, axes = plt.subplots(1, len(cat_cols), figsize=(22, 6))
    fig.suptitle("EDA 5 — Fraud Rate by Categorical Feature", fontsize=14, fontweight="bold")
    for ax, col in zip(axes, cat_cols):
        if col not in train_txn.columns:
            ax.set_visible(False)
            continue
        rates = (train_txn.groupby(col)["isFraud"]
                 .agg(["mean", "count"]).query("count >= 100")
                 .sort_values("mean", ascending=False).head(10))
        ax.bar(range(len(rates)), rates["mean"].values, color="#DD4444", edgecolor="black")
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels(rates.index, rotation=45, ha="right", fontsize=8)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_ylabel("Fraud Rate")
        ax.axhline(fraud_rate, color="black", linestyle="--", linewidth=1, alpha=0.6)
    plt.tight_layout()
    save_fig("eda_5_categorical_fraud_rates.png", output_dir)
    print("\n  EDA complete — 5 plots saved.")


def preprocess(train_txn, train_id, test_txn, test_id):
    print("\n" + "="*60)
    print("  STEP 3 — PRE-PROCESSING")
    print("="*60)

    print("\n  A. Merging ...")
    train = train_txn.merge(train_id, on="TransactionID", how="left")
    test  = test_txn.merge(test_id,  on="TransactionID", how="left")
    print(f"     Train: {train.shape}  |  Test: {test.shape}")

    y_train = train["isFraud"].astype(np.int8)
    for df in [train, test]:
        df.drop(columns=["isFraud", "TransactionID"], errors="ignore", inplace=True)

    print("\n  B. Reducing memory ...")
    train = reduce_memory(train, "train")
    test  = reduce_memory(test,  "test")
    gc.collect()

    miss_frac = train.isnull().mean()
    drop_cols = miss_frac[miss_frac > 0.90].index.tolist()
    print(f"\n  C. Dropping {len(drop_cols)} columns with >90% missing")
    train.drop(columns=drop_cols, inplace=True)
    test.drop(columns=[c for c in drop_cols if c in test.columns], inplace=True)
    shared = [c for c in train.columns if c in test.columns]
    train = train[shared]; test = test[shared]
    print(f"     Features remaining: {len(shared)}")

    print("\n  D. Imputing ...")
    num_cols = train.select_dtypes(include=np.number).columns.tolist()
    obj_cols = train.select_dtypes(include="object").columns.tolist()
    medians  = train[num_cols].median()
    train[num_cols] = train[num_cols].fillna(medians)
    test[num_cols]  = test[num_cols].fillna(medians)
    train[obj_cols] = train[obj_cols].fillna("Unknown")
    test[obj_cols]  = test[obj_cols].fillna("Unknown")

    print(f"\n  E. Label-encoding {len(obj_cols)} categorical columns ...")
    le = LabelEncoder()
    for col in obj_cols:
        combined = pd.concat([train[col].astype(str), test[col].astype(str)], ignore_index=True)
        le.fit(combined)
        train[col] = le.transform(train[col].astype(str))
        test[col]  = le.transform(test[col].astype(str))

    print(f"\n  Pre-processing done. Train: {train.shape}  Test: {test.shape}")
    return train, y_train, test


def feature_engineering(X_train, X_test):
    print("\n" + "="*60)
    print("  STEP 4 — FEATURE ENGINEERING")
    print("="*60)

    card1_agg = (X_train.groupby("card1")["TransactionAmt"]
                 .agg(card1_mean="mean", card1_std="std", card1_count="count")
                 .reset_index())
    card1_agg["card1_std"] = card1_agg["card1_std"].fillna(0)
    global_median = X_train["TransactionAmt"].median()

    def _add_features(df, lookup):
        df = df.copy()
        df["hour"]           = (df["TransactionDT"] // 3600) % 24
        df["day_of_week"]    = (df["TransactionDT"] // 86400) % 7
        df["week"]           = (df["TransactionDT"] // (86400 * 7))
        df["is_night"]       = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(np.int8)
        df["is_weekend"]     = (df["day_of_week"] >= 5).astype(np.int8)
        df["log_amount"]     = np.log1p(df["TransactionAmt"])
        df = df.merge(lookup, on="card1", how="left")
        df["card1_mean"]     = df["card1_mean"].fillna(global_median)
        df["card1_std"]      = df["card1_std"].fillna(0)
        df["card1_count"]    = df["card1_count"].fillna(1)
        df["amount_z_score"] = (df["TransactionAmt"] - df["card1_mean"]) / (df["card1_std"] + 1e-6)
        df["day_bucket"]     = df["TransactionDT"] // 86400
        df = df.sort_values("TransactionDT")
        df["card_daily_velocity"] = df.groupby(["card1", "day_bucket"]).cumcount() + 1
        df.drop(columns=["day_bucket"], inplace=True)
        if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
            df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype(np.int8)
        return df

    print("  Building training features ...")
    X_train_eng = _add_features(X_train, card1_agg)
    print("  Building test features ...")
    X_test_eng  = _add_features(X_test, card1_agg)

    shared = [c for c in X_train_eng.columns if c in X_test_eng.columns]
    X_train_eng = X_train_eng[shared]
    X_test_eng  = X_test_eng[shared]

    print(f"\n  Done. Original: {X_train.shape[1]}  Added: {X_train_eng.shape[1] - X_train.shape[1]}  Total: {X_train_eng.shape[1]}")
    return X_train_eng, X_test_eng


def plot_evaluation(y_train, oof_preds, feat_imp_df, output_dir, model_name, color):
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                  confusion_matrix, classification_report,
                                  precision_recall_curve, roc_curve)

    aucpr  = average_precision_score(y_train, oof_preds)
    aucroc = roc_auc_score(y_train, oof_preds)

    precision, recall, _ = precision_recall_curve(y_train, oof_preds)
    fpr, tpr, _          = roc_curve(y_train, oof_preds)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{model_name} — PR Curve and ROC Curve", fontsize=14, fontweight="bold")
    axes[0].plot(recall, precision, color=color, linewidth=2, label=f"{model_name}  AUC-PR={aucpr:.4f}")
    axes[0].axhline(y_train.mean(), color="gray", linestyle="--", label=f"Random ({y_train.mean():.3f})")
    axes[0].fill_between(recall, precision, alpha=0.15, color=color)
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0, 1]); axes[0].set_ylim([0, 1])
    axes[1].plot(fpr, tpr, color=color, linewidth=2, label=f"{model_name}  AUC-ROC={aucroc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random (0.50)")
    axes[1].fill_between(fpr, tpr, alpha=0.15, color=color)
    axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1])
    save_fig("eval_1_pr_roc_curves.png", output_dir)

    y_pred_bin = (oof_preds >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_train, y_pred_bin)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  True  Negatives : {tn:>7,}")
    print(f"  False Positives : {fp:>7,}")
    print(f"  False Negatives : {fn:>7,}")
    print(f"  True  Positives : {tp:>7,}")
    print(f"\n{classification_report(y_train, y_pred_bin, target_names=['Legitimate', 'Fraud'])}")

    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array([
        [f"{tn:,}\n({cm_pct[0,0]:.1f}%)", f"{fp:,}\n({cm_pct[0,1]:.1f}%)"],
        [f"{fn:,}\n({cm_pct[1,0]:.1f}%)", f"{tp:,}\n({cm_pct[1,1]:.1f}%)"],
    ])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", ax=ax,
                xticklabels=["Predicted: Legit", "Predicted: Fraud"],
                yticklabels=["Actual: Legit",    "Actual: Fraud"],
                linewidths=1, linecolor="gray", annot_kws={"size": 13})
    ax.set_title(f"{model_name} — Confusion Matrix (threshold={THRESHOLD})", fontsize=13, fontweight="bold")
    save_fig("eval_2_confusion_matrix.png", output_dir)

    top30 = feat_imp_df.head(30)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.barh(top30["feature"][::-1], top30["importance"][::-1], color=color, edgecolor="black")
    ax.set_title(f"{model_name} — Top 30 Features by Gain Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean Gain Importance"); ax.grid(axis="x", alpha=0.3)
    save_fig("eval_3_feature_importance.png", output_dir)

    feat_imp_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)

    print(f"\n  FINAL AUC-PR  : {aucpr:.4f}")
    print(f"  FINAL AUC-ROC : {aucroc:.4f}")
    return aucpr, aucroc