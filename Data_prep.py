import os
import json
import time
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED_DIR = "processed_data"
SUBSET_SIZE   = 30_000
SEQ_LENGTH    = 10
SEED          = 42


def load_processed_data():
    print("\n" + "="*60)
    print("  STEP 1 — LOADING PROCESSED DATA FROM WEEK 1")
    print("="*60)

    missing = []
    for f in ["X_train.parquet", "y_train.parquet"]:
        if not os.path.exists(os.path.join(PROCESSED_DIR, f)):
            missing.append(f)

    if missing:
        print("\n  ERROR: These files not found in processed_data/:")
        for f in missing:
            print(f"    - {f}")
        print("\n  Fix: Run week1_lightgbm.py first.")
        exit()

    t0      = time.time()
    X_train = pd.read_parquet(os.path.join(PROCESSED_DIR, "X_train.parquet"))
    y_train = pd.read_parquet(os.path.join(PROCESSED_DIR, "y_train.parquet")).squeeze()

    print(f"  X_train loaded : {X_train.shape[0]:>7,} rows x {X_train.shape[1]} cols")
    print(f"  y_train loaded : {len(y_train):>7,} labels")
    print(f"  Fraud rate     : {y_train.mean()*100:.2f}%")
    print(f"  Loaded in {time.time()-t0:.1f}s")

    return X_train, y_train


def take_subset(X_train, y_train):
    print("\n" + "="*60)
    print("  STEP 2 — TAKING SUBSET FOR LOCAL DEVELOPMENT")
    print("="*60)

    if "TransactionDT" not in X_train.columns:
        print("  ERROR: TransactionDT column not found.")
        exit()

    sorted_idx = X_train.sort_values("TransactionDT").index
    X_sorted   = X_train.loc[sorted_idx].reset_index(drop=True)
    y_sorted   = y_train.loc[sorted_idx].reset_index(drop=True)

    X_sub = X_sorted.head(SUBSET_SIZE).reset_index(drop=True)
    y_sub = y_sorted.head(SUBSET_SIZE).reset_index(drop=True)

    fraud_count = int(y_sub.sum())
    print(f"\n  Subset size    : {len(X_sub):>7,} rows")
    print(f"  Fraud cases    : {fraud_count:>7,} ({fraud_count/len(y_sub)*100:.2f}%)")
    print(f"  Legit cases    : {len(y_sub)-fraud_count:>7,}")
    print(f"  Time range     : {X_sub['TransactionDT'].min():,} -> {X_sub['TransactionDT'].max():,}")

    return X_sub, y_sub


def normalize_features(X_sub):
    print("\n" + "="*60)
    print("  STEP 3 — NORMALIZING FEATURES FOR NEURAL NETWORKS")
    print("="*60)

    X_scaled = X_sub.copy()
    num_cols = X_scaled.select_dtypes(include=np.number).columns.tolist()

    print(f"\n  Numeric columns to normalize : {len(num_cols)}")
    print(f"  Before normalization:")
    print(f"    TransactionAmt  mean={X_scaled['TransactionAmt'].mean():.2f}  "
          f"std={X_scaled['TransactionAmt'].std():.2f}")
    print(f"    TransactionDT   mean={X_scaled['TransactionDT'].mean():.0f}  "
          f"std={X_scaled['TransactionDT'].std():.0f}")

    scaler = StandardScaler()
    X_scaled[num_cols] = scaler.fit_transform(X_scaled[num_cols])
    X_scaled[num_cols] = X_scaled[num_cols].clip(-5, 5)

    print(f"\n  After normalization:")
    print(f"    Mean across all numeric cols : {X_scaled[num_cols].mean().mean():.4f}  (target ~0.0)")
    print(f"    Std  across all numeric cols : {X_scaled[num_cols].std().mean():.4f}   (target ~1.0)")
    print(f"    Values clipped to [-5, 5]")

    scaler_path = os.path.join(PROCESSED_DIR, "feature_scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\n  Scaler saved : feature_scaler.pkl")
    print(f"  (Used by TFT and GAT at inference time)")

    return X_scaled


def build_sequences(X_sub, y_sub):
    print("\n" + "="*60)
    print("  STEP 4 — BUILDING SEQUENCES FOR TFT")
    print("="*60)
    print(f"\n  Sequence length : {SEQ_LENGTH} transactions")
    print(f"  Total rows      : {len(X_sub):,}")

    t0           = time.time()
    feature_cols = X_sub.columns.tolist()
    n_features   = len(feature_cols)

    X_sub = X_sub.sort_values("TransactionDT").reset_index(drop=True)
    y_sub = y_sub.reset_index(drop=True)

    print(f"\n  Grouping by card1 ...")
    groups  = X_sub.groupby("card1")
    n_cards = len(groups)
    print(f"  Unique cards : {n_cards:,}")

    sequences  = []
    labels     = []
    sample_idx = []

    for card_id, group in groups:
        group   = group.sort_values("TransactionDT")
        indices = group.index.tolist()

        if len(indices) < 2:
            continue

        card_features = X_sub.loc[indices, feature_cols].values.astype(np.float32)
        card_labels   = y_sub.loc[indices].values.astype(np.int8)

        for i in range(1, len(indices)):
            end_idx   = i + 1
            start_idx = max(0, end_idx - SEQ_LENGTH)
            seq       = card_features[start_idx:end_idx]

            if len(seq) < SEQ_LENGTH:
                pad_len = SEQ_LENGTH - len(seq)
                padding = np.zeros((pad_len, n_features), dtype=np.float32)
                seq     = np.vstack([padding, seq])

            sequences.append(seq)
            labels.append(card_labels[i])
            sample_idx.append(indices[i])

    sequences  = np.array(sequences,  dtype=np.float32)
    labels     = np.array(labels,     dtype=np.int8)
    sample_idx = np.array(sample_idx, dtype=np.int64)

    seq_tensor   = torch.tensor(sequences,  dtype=torch.float32)
    label_tensor = torch.tensor(labels,     dtype=torch.long)
    idx_tensor   = torch.tensor(sample_idx, dtype=torch.long)

    save_path = os.path.join(PROCESSED_DIR, "train_sequences.pt")
    torch.save({
        "sequences"   : seq_tensor,
        "labels"      : label_tensor,
        "sample_idx"  : idx_tensor,
        "feature_cols": feature_cols,
        "seq_length"  : SEQ_LENGTH,
        "n_features"  : n_features,
        "subset_size" : SUBSET_SIZE,
        "normalized"  : True,
    }, save_path)

    fraud_in_seq = int(label_tensor.sum().item())
    size_mb      = seq_tensor.element_size() * seq_tensor.nelement() / 1024**2

    print(f"\n  Sequences built   : {len(sequences):,}")
    print(f"  Fraud sequences   : {fraud_in_seq:,} ({fraud_in_seq/len(sequences)*100:.2f}%)")
    print(f"  Tensor shape      : {tuple(seq_tensor.shape)}")
    print(f"  Tensor size       : {size_mb:.1f} MB")
    print(f"  Normalized        : True")
    print(f"  Saved             : train_sequences.pt")
    print(f"  Built in {time.time()-t0:.1f}s")

    return seq_tensor, label_tensor, sample_idx


def build_graph(X_sub, y_sub):
    print("\n" + "="*60)
    print("  STEP 5 — BUILDING GRAPH EDGES FOR GAT")
    print("="*60)

    t0 = time.time()

    edge_attrs = {
        "card1"        : 1,
        "card2"        : 2,
        "P_emaildomain": 3,
        "R_emaildomain": 4,
        "addr1"        : 5,
    }

    available_attrs = {k: v for k, v in edge_attrs.items() if k in X_sub.columns}
    print(f"\n  Edge attributes used : {list(available_attrs.keys())}")

    edge_src    = []
    edge_dst    = []
    edge_type   = []
    edge_weight = []

    for col, etype in available_attrs.items():
        print(f"  Building edges for : {col} ...")

        col_data = X_sub[col].copy()
        if col_data.dtype == object:
            col_data = col_data.fillna("MISSING")
        else:
            col_data = col_data.fillna(-999)

        groups = X_sub.groupby(col_data).groups

        for val, indices in groups.items():
            if val in ["MISSING", -999, "Unknown"]:
                continue
            idx_list = indices.tolist()
            if len(idx_list) < 2 or len(idx_list) > 500:
                continue

            for i in range(len(idx_list)):
                for j in range(i + 1, min(i + 11, len(idx_list))):
                    src = idx_list[i]
                    dst = idx_list[j]

                    time_diff = abs(
                        float(X_sub.loc[src, "TransactionDT"]) -
                        float(X_sub.loc[dst, "TransactionDT"])
                    )
                    weight = 1.0 / (1.0 + time_diff / 86400)

                    edge_src.append(src);     edge_dst.append(dst)
                    edge_src.append(dst);     edge_dst.append(src)
                    edge_type.append(etype);  edge_type.append(etype)
                    edge_weight.append(weight); edge_weight.append(weight)

    edge_index    = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_type_t   = torch.tensor(edge_type,            dtype=torch.long)
    edge_weight_t = torch.tensor(edge_weight,          dtype=torch.float32)
    node_labels   = torch.tensor(y_sub.values,         dtype=torch.long)

    save_path = os.path.join(PROCESSED_DIR, "graph_edges.pt")
    torch.save({
        "edge_index"   : edge_index,
        "edge_type"    : edge_type_t,
        "edge_weight"  : edge_weight_t,
        "node_labels"  : node_labels,
        "n_nodes"      : len(X_sub),
        "n_edge_types" : len(available_attrs),
        "edge_attr_map": available_attrs,
        "normalized"   : True,
    }, save_path)

    n_edges    = edge_index.shape[1]
    n_nodes    = len(X_sub)
    avg_degree = n_edges / n_nodes

    print(f"\n  Nodes (transactions) : {n_nodes:,}")
    print(f"  Edges (connections)  : {n_edges:,}")
    print(f"  Avg degree           : {avg_degree:.1f} connections per node")
    print(f"  Edge types           : {len(available_attrs)}")
    print(f"  Tensor size          : {edge_index.element_size() * edge_index.nelement() / 1024**2:.1f} MB")
    print(f"  Saved                : graph_edges.pt")
    print(f"  Built in {time.time()-t0:.1f}s")

    return edge_index, edge_type_t, edge_weight_t


def build_splits(X_sub, y_sub):
    print("\n" + "="*60)
    print("  STEP 6 — BUILDING TEMPORAL SPLITS")
    print("="*60)

    X_sorted = X_sub.sort_values("TransactionDT").reset_index(drop=True)

    n_total = len(X_sorted)
    n_train = int(n_total * 0.70)
    n_val   = int(n_total * 0.15)
    n_test  = n_total - n_train - n_val

    train_idx = list(range(0,               n_train))
    val_idx   = list(range(n_train,         n_train + n_val))
    test_idx  = list(range(n_train + n_val, n_total))

    train_dt_min = int(X_sorted.iloc[train_idx[0]]["TransactionDT"])
    train_dt_max = int(X_sorted.iloc[train_idx[-1]]["TransactionDT"])
    val_dt_min   = int(X_sorted.iloc[val_idx[0]]["TransactionDT"])
    val_dt_max   = int(X_sorted.iloc[val_idx[-1]]["TransactionDT"])
    test_dt_min  = int(X_sorted.iloc[test_idx[0]]["TransactionDT"])
    test_dt_max  = int(X_sorted.iloc[test_idx[-1]]["TransactionDT"])

    train_fraud = int(y_sub.iloc[train_idx].sum())
    val_fraud   = int(y_sub.iloc[val_idx].sum())
    test_fraud  = int(y_sub.iloc[test_idx].sum())

    splits = {
        "train_idx"      : train_idx,
        "val_idx"        : val_idx,
        "test_idx"       : test_idx,
        "train_size"     : n_train,
        "val_size"       : n_val,
        "test_size"      : n_test,
        "train_dt_range" : [train_dt_min, train_dt_max],
        "val_dt_range"   : [val_dt_min,   val_dt_max],
        "test_dt_range"  : [test_dt_min,  test_dt_max],
        "subset_size"    : SUBSET_SIZE,
        "seq_length"     : SEQ_LENGTH,
        "seed"           : SEED,
    }

    save_path = os.path.join(PROCESSED_DIR, "splits.json")
    with open(save_path, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"\n  Split strategy : temporal (70 / 15 / 15)")
    print(f"\n  Train : {n_train:>6,} rows  fraud={train_fraud:,}  "
          f"DT=[{train_dt_min:,} -> {train_dt_max:,}]")
    print(f"  Val   : {n_val:>6,} rows  fraud={val_fraud:,}  "
          f"DT=[{val_dt_min:,} -> {val_dt_max:,}]")
    print(f"  Test  : {n_test:>6,} rows  fraud={test_fraud:,}  "
          f"DT=[{test_dt_min:,} -> {test_dt_max:,}]")
    print(f"\n  Saved : splits.json")

    return splits


def verify_outputs():
    print("\n" + "="*60)
    print("  STEP 7 — VERIFYING ALL OUTPUT FILES")
    print("="*60)

    required_files = {
        "X_train.parquet"    : "Week 1 — flat features",
        "X_test.parquet"     : "Week 1 — test features",
        "y_train.parquet"    : "Week 1 — labels",
        "test_ids.parquet"   : "Week 1 — test IDs",
        "feature_scaler.pkl" : "Week 2 — normalization scaler",
        "train_sequences.pt" : "Week 2 — TFT sequences (normalized)",
        "graph_edges.pt"     : "Week 2 — GAT graph (normalized)",
        "splits.json"        : "Week 2 — train/val/test splits",
    }

    all_ok = True
    print(f"\n  {'File':<25} {'Size':>10}  Status")
    print(f"  {'-'*55}")

    for fname, desc in required_files.items():
        fpath = os.path.join(PROCESSED_DIR, fname)
        if os.path.exists(fpath):
            size_mb = os.path.getsize(fpath) / 1024**2
            print(f"  {fname:<25} {size_mb:>8.1f} MB  OK — {desc}")
        else:
            print(f"  {fname:<25} {'MISSING':>10}  ERROR — {desc}")
            all_ok = False

    print(f"  {'-'*55}")

    if all_ok:
        print(f"\n  All 8 files verified.")
        print(f"\n  Week 2 complete. Ready for:")
        print(f"    Week 3 — TFT reads train_sequences.pt (normalized)")
        print(f"    Week 4 — GAT reads graph_edges.pt     (normalized)")
        print(f"    Week 3-5 — All models use splits.json")
    else:
        print(f"\n  Some files missing. Check errors above.")


if __name__ == "__main__":
    total_start = time.time()
    print("\n" + "#"*60)
    print("  WEEK 2 — DATA PREPARATION")
    print(f"  Subset size : {SUBSET_SIZE:,} rows")
    print(f"  Seq length  : {SEQ_LENGTH} transactions")
    print("#"*60)

    X_train, y_train = load_processed_data()

    X_sub, y_sub = take_subset(X_train, y_train)

    del X_train, y_train
    import gc; gc.collect()
    print("\n  Full data freed from memory.")

    X_sub = normalize_features(X_sub)

    seq_tensor, label_tensor, sample_idx = build_sequences(X_sub, y_sub)

    edge_index, edge_type, edge_weight = build_graph(X_sub, y_sub)

    splits = build_splits(X_sub, y_sub)

    verify_outputs()

    elapsed = (time.time() - total_start) / 60
    print(f"\n  Total runtime : {elapsed:.1f} minutes")
    print(f"  Outputs saved : {os.path.abspath(PROCESSED_DIR)}/")
    print("\n  WEEK 2 COMPLETE")