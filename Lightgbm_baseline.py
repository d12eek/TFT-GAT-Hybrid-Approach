import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

from utils import (
    load_data, run_eda, preprocess,
    feature_engineering, plot_evaluation,
    SEED, N_FOLDS
)

warnings.filterwarnings("ignore")

OUTPUT_DIR    = "lightgbm_outputs_baseline"
PROCESSED_DIR = "processed_data"

os.makedirs(OUTPUT_DIR,    exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


def save_processed_data(X_train, y_train, X_test, test_txn_ids):
    print("\n" + "="*60)
    print("  SAVING PROCESSED DATA FOR ALL FUTURE MODELS")
    print("="*60)
    X_train.to_parquet(os.path.join(PROCESSED_DIR, "X_train.parquet"),       index=False)
    X_test.to_parquet(os.path.join(PROCESSED_DIR, "X_test.parquet"),         index=False)
    y_train.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "y_train.parquet"), index=False)
    test_txn_ids.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "test_ids.parquet"), index=False)
    print(f"  X_train   saved  {X_train.shape[0]:,} rows x {X_train.shape[1]} cols")
    print(f"  X_test    saved  {X_test.shape[0]:,} rows x {X_test.shape[1]} cols")
    print(f"  y_train   saved  {len(y_train):,} labels")
    print(f"  test_ids  saved  {len(test_txn_ids):,} IDs")
    print(f"\n  All future models (XGBoost, TFT, GAT, TFT-GAT)")
    print(f"  will load from processed_data/ and skip Steps 1-4.")


def train_lightgbm(X_train, y_train):
    print("\n" + "="*60)
    print("  STEP 5 — MODEL TRAINING (LightGBM 5-Fold CV)")
    print("="*60)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw   = n_neg / n_pos
    print(f"\n  Legitimate: {n_neg:>7,}  |  Fraud: {n_pos:>7,}  |  SPW: {spw:.2f}")

    lgb_params = dict(
        objective         = "binary",
        metric            = ["average_precision", "auc"],
        boosting_type     = "gbdt",
        learning_rate     = 0.05,
        num_leaves        = 256,
        max_depth         = -1,
        min_child_samples = 80,
        feature_fraction  = 0.70,
        bagging_fraction  = 0.70,
        bagging_freq      = 5,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = spw,
        n_estimators      = 2000,
        random_state      = SEED,
        n_jobs            = -1,
        verbose           = -1,
    )

    skf          = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_preds    = np.zeros(len(y_train))
    feat_imps    = []
    fold_models  = []
    feature_cols = X_train.columns.tolist()

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        print(f"\n  -- Fold {fold}/{N_FOLDS} " + "-"*40)
        X_tr = X_train.iloc[trn_idx]; y_tr = y_train.iloc[trn_idx]
        X_vl = X_train.iloc[val_idx]; y_vl = y_train.iloc[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols)
        dval   = lgb.Dataset(X_vl, label=y_vl, reference=dtrain, feature_name=feature_cols)

        model = lgb.train(
            lgb_params, dtrain,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=250),
            ],
        )

        oof_preds[val_idx] = model.predict(X_vl)
        f_aucpr  = average_precision_score(y_vl, oof_preds[val_idx])
        f_aucroc = roc_auc_score(y_vl, oof_preds[val_idx])
        print(f"  Fold {fold} | AUC-PR={f_aucpr:.4f} | AUC-ROC={f_aucroc:.4f} | best_iter={model.best_iteration}")

        feat_imps.append(pd.Series(
            model.feature_importance(importance_type="gain"),
            index=feature_cols, name=f"fold_{fold}",
        ))
        fold_models.append(model)
        with open(os.path.join(OUTPUT_DIR, f"lgbm_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model, f)

    oof_aucpr  = average_precision_score(y_train, oof_preds)
    oof_aucroc = roc_auc_score(y_train, oof_preds)
    print("\n" + "="*60)
    print(f"  LightGBM Baseline AUC-PR  (OOF) : {oof_aucpr:.4f}")
    print(f"  LightGBM Baseline AUC-ROC (OOF) : {oof_aucroc:.4f}")
    print("="*60)

    feat_imp_df = (pd.concat(feat_imps, axis=1).mean(axis=1)
                   .sort_values(ascending=False).reset_index())
    feat_imp_df.columns = ["feature", "importance"]
    return fold_models, oof_preds, feat_imp_df


def make_submission(fold_models, X_test, test_txn_ids):
    print("\n" + "="*60)
    print("  STEP 7 — GENERATING SUBMISSION")
    print("="*60)
    test_preds = np.zeros(len(X_test))
    for i, model in enumerate(fold_models, 1):
        test_preds += model.predict(X_test) / len(fold_models)
        print(f"  Fold {i} predictions added")
    submission = pd.DataFrame({"TransactionID": test_txn_ids, "isFraud": test_preds})
    submission.to_csv(os.path.join(OUTPUT_DIR, "submission.csv"), index=False)
    print(f"\n  submission.csv saved ({len(submission):,} rows)")
    print(f"  Fraud prob — mean: {test_preds.mean():.4f}  min: {test_preds.min():.4f}  max: {test_preds.max():.4f}")


if __name__ == "__main__":
    total_start = time.time()
    print("\n" + "#"*60)
    print("  WEEK 1 — LIGHTGBM BASELINE")
    print("  LightGBM + 5-Fold Stratified Cross-Validation")
    print("#"*60)

    train_txn, train_id, test_txn, test_id = load_data()
    test_txn_ids = test_txn["TransactionID"].copy()

    run_eda(train_txn.copy(), train_id.copy(), OUTPUT_DIR)

    X_train, y_train, X_test = preprocess(train_txn, train_id, test_txn, test_id)
    X_train, X_test = feature_engineering(X_train, X_test)

    save_processed_data(X_train, y_train, X_test, test_txn_ids)

    fold_models, oof_preds, feat_imp_df = train_lightgbm(X_train, y_train)

    print("\n" + "="*60)
    print("  STEP 6 — EVALUATION")
    print("="*60)
    aucpr, aucroc = plot_evaluation(y_train, oof_preds, feat_imp_df,
                                    OUTPUT_DIR, "LightGBM", "#4C72B0")

    make_submission(fold_models, X_test, test_txn_ids)

    pd.DataFrame([{"aucpr": aucpr, "aucroc": aucroc}]).to_csv(
        os.path.join(OUTPUT_DIR, "lgbm_results.csv"), index=False)
    print(f"\n  Results saved to lgbm_results.csv")

    elapsed = (time.time() - total_start) / 60
    print(f"\n  Total runtime : {elapsed:.1f} minutes")
    print(f"  All outputs   : {os.path.abspath(OUTPUT_DIR)}/")
    print(f"  Processed data: {os.path.abspath(PROCESSED_DIR)}/")
    print("\n  WEEK 1 LIGHTGBM COMPLETE")