import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

from utils import plot_evaluation, SEED, N_FOLDS

warnings.filterwarnings("ignore")

OUTPUT_DIR    = "xgboost_outputs"
PROCESSED_DIR = "processed_data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_processed_data():
    print("\n" + "="*60)
    print("  STEP 1 — LOADING PRE-PROCESSED DATA")
    print("="*60)

    missing = []
    for f in ["X_train.parquet", "X_test.parquet", "y_train.parquet", "test_ids.parquet"]:
        if not os.path.exists(os.path.join(PROCESSED_DIR, f)):
            missing.append(f)

    if missing:
        print(f"\n  ERROR: These files not found in processed_data/:")
        for f in missing:
            print(f"    - {f}")
        print("\n  Fix: Run week1_lightgbm.py first to generate processed data.")
        exit()

    t0 = time.time()
    X_train      = pd.read_parquet(os.path.join(PROCESSED_DIR, "X_train.parquet"))
    X_test       = pd.read_parquet(os.path.join(PROCESSED_DIR, "X_test.parquet"))
    y_train      = pd.read_parquet(os.path.join(PROCESSED_DIR, "y_train.parquet")).squeeze()
    test_txn_ids = pd.read_parquet(os.path.join(PROCESSED_DIR, "test_ids.parquet")).squeeze()

    print(f"  X_train      : {X_train.shape[0]:>7,} rows x {X_train.shape[1]} cols")
    print(f"  X_test       : {X_test.shape[0]:>7,} rows x {X_test.shape[1]} cols")
    print(f"  y_train      : {len(y_train):>7,} labels")
    print(f"  test_ids     : {len(test_txn_ids):>7,} IDs")
    print(f"\n  Loaded in {time.time() - t0:.1f}s")
    print(f"  Skipped: EDA + preprocessing + feature engineering")
    print(f"  Reason : already done by week1_lightgbm.py")

    return X_train, y_train, X_test, test_txn_ids


def train_xgboost(X_train, y_train):
    print("\n" + "="*60)
    print("  STEP 2 — MODEL TRAINING (XGBoost 5-Fold CV)")
    print("="*60)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw   = n_neg / n_pos
    print(f"\n  Legitimate: {n_neg:>7,}  |  Fraud: {n_pos:>7,}  |  SPW: {spw:.2f}")

    xgb_params = {
        "objective"        : "binary:logistic",
        "eval_metric"      : ["aucpr", "auc"],
        "booster"          : "gbtree",
        "learning_rate"    : 0.05,
        "max_depth"        : 6,
        "min_child_weight" : 5,
        "subsample"        : 0.70,
        "colsample_bytree" : 0.70,
        "reg_alpha"        : 0.1,
        "reg_lambda"       : 1.0,
        "scale_pos_weight" : spw,
        "tree_method"      : "hist",
        "seed"             : SEED,
        "nthread"          : -1,
        "verbosity"        : 0,
    }

    skf          = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_preds    = np.zeros(len(y_train))
    feat_imps    = []
    fold_models  = []
    feature_cols = X_train.columns.tolist()

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        print(f"\n  -- Fold {fold}/{N_FOLDS} " + "-"*40)
        X_tr = X_train.iloc[trn_idx]; y_tr = y_train.iloc[trn_idx]
        X_vl = X_train.iloc[val_idx]; y_vl = y_train.iloc[val_idx]

        dtrain = xgb.DMatrix(X_tr, label=y_tr, feature_names=feature_cols)
        dval   = xgb.DMatrix(X_vl, label=y_vl, feature_names=feature_cols)

        model = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round = 2000,
            evals           = [(dval, "val")],
            callbacks       = [
                xgb.callback.EarlyStopping(rounds=100, metric_name="aucpr",
                                           data_name="val", maximize=True,
                                           save_best=True),
            ],
            verbose_eval    = 250,
        )

        dval_matrix        = xgb.DMatrix(X_vl, feature_names=feature_cols)
        oof_preds[val_idx] = model.predict(dval_matrix)
        f_aucpr  = average_precision_score(y_vl, oof_preds[val_idx])
        f_aucroc = roc_auc_score(y_vl, oof_preds[val_idx])
        print(f"  Fold {fold} | AUC-PR={f_aucpr:.4f} | AUC-ROC={f_aucroc:.4f} | best_iter={model.best_iteration}")

        scores = model.get_score(importance_type="gain")
        feat_imps.append(pd.Series(scores, name=f"fold_{fold}"))
        fold_models.append(model)
        with open(os.path.join(OUTPUT_DIR, f"xgb_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model, f)

    oof_aucpr  = average_precision_score(y_train, oof_preds)
    oof_aucroc = roc_auc_score(y_train, oof_preds)
    print("\n" + "="*60)
    print(f"  XGBoost Baseline AUC-PR  (OOF) : {oof_aucpr:.4f}")
    print(f"  XGBoost Baseline AUC-ROC (OOF) : {oof_aucroc:.4f}")
    print("="*60)

    feat_imp_df = (pd.concat(feat_imps, axis=1)
                   .fillna(0).mean(axis=1)
                   .sort_values(ascending=False).reset_index())
    feat_imp_df.columns = ["feature", "importance"]
    return fold_models, oof_preds, feat_imp_df


def make_submission(fold_models, X_test, test_txn_ids, feature_cols):
    print("\n" + "="*60)
    print("  STEP 4 — GENERATING SUBMISSION")
    print("="*60)
    dtest      = xgb.DMatrix(X_test, feature_names=feature_cols)
    test_preds = np.zeros(len(X_test))
    for i, model in enumerate(fold_models, 1):
        test_preds += model.predict(dtest) / len(fold_models)
        print(f"  Fold {i} predictions added")
    submission = pd.DataFrame({"TransactionID": test_txn_ids, "isFraud": test_preds})
    submission.to_csv(os.path.join(OUTPUT_DIR, "submission.csv"), index=False)
    print(f"\n  submission.csv saved ({len(submission):,} rows)")
    print(f"  Fraud prob — mean: {test_preds.mean():.4f}  min: {test_preds.min():.4f}  max: {test_preds.max():.4f}")


if __name__ == "__main__":
    total_start = time.time()
    print("\n" + "#"*60)
    print("  WEEK 1b — XGBOOST BASELINE")
    print("  XGBoost + 5-Fold Stratified Cross-Validation")
    print("#"*60)

    X_train, y_train, X_test, test_txn_ids = load_processed_data()

    feature_cols = X_train.columns.tolist()
    fold_models, oof_preds, feat_imp_df = train_xgboost(X_train, y_train)

    print("\n" + "="*60)
    print("  STEP 3 — EVALUATION")
    print("="*60)
    aucpr, aucroc = plot_evaluation(y_train, oof_preds, feat_imp_df,
                                    OUTPUT_DIR, "XGBoost", "#FF8C00")

    make_submission(fold_models, X_test, test_txn_ids, feature_cols)

    pd.DataFrame([{"aucpr": aucpr, "aucroc": aucroc}]).to_csv(
        os.path.join(OUTPUT_DIR, "xgb_results.csv"), index=False)
    print(f"\n  Results saved to xgb_results.csv")

    elapsed = (time.time() - total_start) / 60
    print(f"\n  Total runtime : {elapsed:.1f} minutes")
    print(f"  All outputs   : {os.path.abspath(OUTPUT_DIR)}/")
    print("\n  WEEK 1b XGBOOST COMPLETE")