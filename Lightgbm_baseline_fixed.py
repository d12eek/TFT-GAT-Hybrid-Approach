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


def temporal_train_test_split(X, y, val_ratio=0.15, test_ratio=0.15):
    """
    Temporal split — preserves time order.
    Returns: X_tr, X_val, X_te, y_tr, y_val, y_te
    """
    n = len(X)
    train_end = int(n * (1 - val_ratio - test_ratio))
    val_end   = int(n * (1 - test_ratio))

    X_tr  = X.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    X_te  = X.iloc[val_end:]

    y_tr  = y.iloc[:train_end]
    y_val = y.iloc[train_end:val_end]
    y_te  = y.iloc[val_end:]

    print(f"  Train : {len(X_tr):>7,} rows  ({len(X_tr)/n*100:.0f}%)")
    print(f"  Val   : {len(X_val):>7,} rows  ({len(X_val)/n*100:.0f}%)")
    print(f"  Test  : {len(X_te):>7,} rows  ({len(X_te)/n*100:.0f}%)")

    return X_tr, X_val, X_te, y_tr, y_val, y_te


def save_processed_data(X_train, y_train, X_val, y_val, X_test_labeled,
                         y_test_labeled, X_kaggle_test, test_txn_ids):
    """
    Saves all splits.
    X_test_labeled / y_test_labeled = held-out 15% WITH labels (for evaluation)
    X_kaggle_test                   = Kaggle competition test (no labels)
    """
    print("\n" + "="*60)
    print("  SAVING PROCESSED DATA FOR ALL FUTURE MODELS")
    print("="*60)

    X_train.to_parquet(os.path.join(PROCESSED_DIR, "X_train.parquet"),       index=False)
    X_val.to_parquet(os.path.join(PROCESSED_DIR, "X_val.parquet"),           index=False)
    X_test_labeled.to_parquet(os.path.join(PROCESSED_DIR, "X_test_labeled.parquet"), index=False)
    X_kaggle_test.to_parquet(os.path.join(PROCESSED_DIR, "X_test.parquet"),  index=False)

    y_train.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "y_train.parquet"),        index=False)
    y_val.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "y_val.parquet"),            index=False)
    y_test_labeled.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "y_test.parquet"),  index=False)

    test_txn_ids.to_frame().to_parquet(os.path.join(PROCESSED_DIR, "test_ids.parquet"),  index=False)

    print(f"  X_train        saved  {X_train.shape[0]:,} rows")
    print(f"  X_val          saved  {X_val.shape[0]:,} rows")
    print(f"  X_test_labeled saved  {X_test_labeled.shape[0]:,} rows  ← used for evaluation")
    print(f"  X_kaggle_test  saved  {X_kaggle_test.shape[0]:,} rows  ← used for submission only")


def train_lightgbm(X_train, y_train, X_val, y_val):
    print("\n" + "="*60)
    print("  STEP 5 — MODEL TRAINING (LightGBM 5-Fold CV on Train Split)")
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
    best_iters   = []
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
        best_iters.append(model.best_iteration)
        with open(os.path.join(OUTPUT_DIR, f"lgbm_fold_{fold}.pkl"), "wb") as f:
            pickle.dump(model, f)

    oof_aucpr  = average_precision_score(y_train, oof_preds)
    oof_aucroc = roc_auc_score(y_train, oof_preds)
    print("\n" + "="*60)
    print(f"  LightGBM OOF AUC-PR  : {oof_aucpr:.4f}  (cross-val on train split only)")
    print(f"  LightGBM OOF AUC-ROC : {oof_aucroc:.4f}  (cross-val on train split only)")
    print("="*60)

    # ------------------------------------------------------------------ #
    #  Retrain on FULL training split and evaluate on held-out test set   #
    # ------------------------------------------------------------------ #
    print("\n  Retraining on full training split for test set evaluation...")
    avg_best_iter = int(np.mean(best_iters))
    lgb_params_final = {**lgb_params, "n_estimators": avg_best_iter}

    final_model = lgb.train(
        lgb_params_final,
        lgb.Dataset(X_train, label=y_train, feature_name=feature_cols),
    )

    with open(os.path.join(OUTPUT_DIR, "lgbm_final_model.pkl"), "wb") as f:
        pickle.dump(final_model, f)

    feat_imp_df = (pd.concat(feat_imps, axis=1).mean(axis=1)
                   .sort_values(ascending=False).reset_index())
    feat_imp_df.columns = ["feature", "importance"]

    return fold_models, final_model, oof_preds, feat_imp_df


def evaluate_on_test_set(final_model, X_test_labeled, y_test_labeled):
    """Evaluate the retrained model on the held-out labeled test set."""
    print("\n" + "="*60)
    print("  HELD-OUT TEST SET EVALUATION")
    print("="*60)

    test_preds = final_model.predict(X_test_labeled)
    test_aucpr  = average_precision_score(y_test_labeled, test_preds)
    test_aucroc = roc_auc_score(y_test_labeled, test_preds)

    print(f"\n  LightGBM Test AUC-PR  : {test_aucpr:.4f}  ← USE THIS IN TABLE I")
    print(f"  LightGBM Test AUC-ROC : {test_aucroc:.4f}  ← USE THIS IN TABLE I")
    print("="*60)

    np.save(os.path.join(OUTPUT_DIR, "test_preds.npy"), test_preds)
    pd.DataFrame([{"test_aucpr": test_aucpr, "test_aucroc": test_aucroc}]).to_csv(
        os.path.join(OUTPUT_DIR, "lgbm_test_results.csv"), index=False
    )
    print(f"\n  Test results saved to lgbm_test_results.csv")
    return test_aucpr, test_aucroc


def make_submission(fold_models, X_kaggle_test, test_txn_ids):
    print("\n" + "="*60)
    print("  STEP 7 — GENERATING KAGGLE SUBMISSION")
    print("="*60)
    test_preds = np.zeros(len(X_kaggle_test))
    for i, model in enumerate(fold_models, 1):
        test_preds += model.predict(X_kaggle_test) / len(fold_models)
        print(f"  Fold {i} predictions added")
    submission = pd.DataFrame({"TransactionID": test_txn_ids, "isFraud": test_preds})
    submission.to_csv(os.path.join(OUTPUT_DIR, "submission.csv"), index=False)
    print(f"\n  submission.csv saved ({len(submission):,} rows)")


if __name__ == "__main__":
    total_start = time.time()
    print("\n" + "#"*60)
    print("  WEEK 1 — LIGHTGBM BASELINE")
    print("  LightGBM + 5-Fold CV + Held-Out Test Evaluation")
    print("#"*60)

    train_txn, train_id, test_txn, test_id = load_data()
    test_txn_ids = test_txn["TransactionID"].copy()

    run_eda(train_txn.copy(), train_id.copy(), OUTPUT_DIR)

    X_all, y_all, X_kaggle_test = preprocess(train_txn, train_id, test_txn, test_id)
    X_all, X_kaggle_test = feature_engineering(X_all, X_kaggle_test)

    # Temporal 70/15/15 split — preserves time order
    print("\n" + "="*60)
    print("  TEMPORAL TRAIN / VAL / TEST SPLIT  (70 / 15 / 15)")
    print("="*60)
    X_train, X_val, X_test_labeled, y_train, y_val, y_test_labeled = \
        temporal_train_test_split(X_all, y_all)

    save_processed_data(X_train, y_train, X_val, y_val,
                        X_test_labeled, y_test_labeled,
                        X_kaggle_test, test_txn_ids)

    fold_models, final_model, oof_preds, feat_imp_df = \
        train_lightgbm(X_train, y_train, X_val, y_val)

    print("\n" + "="*60)
    print("  STEP 6 — OOF EVALUATION (for reference only)")
    print("="*60)
    aucpr, aucroc = plot_evaluation(y_train, oof_preds, feat_imp_df,
                                    OUTPUT_DIR, "LightGBM", "#4C72B0")

    # This is what goes in Table I
    test_aucpr, test_aucroc = evaluate_on_test_set(
        final_model, X_test_labeled, y_test_labeled
    )

    make_submission(fold_models, X_kaggle_test, test_txn_ids)

    pd.DataFrame([{
        "oof_aucpr"  : aucpr,
        "oof_aucroc" : aucroc,
        "test_aucpr" : test_aucpr,
        "test_aucroc": test_aucroc,
    }]).to_csv(os.path.join(OUTPUT_DIR, "lgbm_results.csv"), index=False)

    elapsed = (time.time() - total_start) / 60
    print(f"\n  Total runtime : {elapsed:.1f} minutes")
    print(f"  All outputs   : {os.path.abspath(OUTPUT_DIR)}/")
    print("\n  WEEK 1 LIGHTGBM COMPLETE")