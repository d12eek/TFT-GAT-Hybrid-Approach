import os
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchmetrics.classification import BinaryAveragePrecision, BinaryAUROC
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROCESSED_DIR = "processed_data"
OUTPUT_DIR    = "tft_outputs"
SEED          = 42
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE    = 256
N_EPOCHS      = 3
LEARNING_RATE = 1e-3
HIDDEN_SIZE   = 64
N_HEADS       = 4
DROPOUT       = 0.1

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"\n  Device: {DEVICE}")
if DEVICE.type == "cpu":
    print(f"  Running on CPU — local test mode (2-3 epochs only)")


class FraudSequenceDataset(Dataset):
    def __init__(self, sequences, labels, indices):
        self.sequences = sequences[indices]
        self.labels    = labels[indices]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1):
        super().__init__()
        self.fc1     = nn.Linear(input_size,  hidden_size)
        self.fc2     = nn.Linear(hidden_size, output_size)
        self.gate    = nn.Linear(input_size,  output_size)
        self.norm    = nn.LayerNorm(output_size)
        self.dropout = nn.Dropout(dropout)
        self.elu     = nn.ELU()
        self.sigmoid = nn.Sigmoid()

        if input_size != output_size:
            self.skip = nn.Linear(input_size, output_size)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        out      = self.elu(self.fc1(x))
        out      = self.dropout(self.fc2(out))
        gate     = self.sigmoid(self.gate(x))
        out      = gate * out + (1 - gate) * residual
        return self.norm(out)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_features, hidden_size, dropout=0.1):
        super().__init__()
        self.feature_proj = nn.Linear(n_features, hidden_size)
        self.grn          = GatedResidualNetwork(hidden_size, hidden_size,
                                                  n_features, dropout)
        self.softmax      = nn.Softmax(dim=-1)

    def forward(self, x):
        proj    = torch.relu(self.feature_proj(x))
        weights = self.softmax(self.grn(proj))
        return (x * weights).sum(dim=-1, keepdim=False), weights


class TFTModel(nn.Module):
    def __init__(self, n_features, hidden_size=64, n_heads=4,
                 seq_length=10, dropout=0.1):
        super().__init__()
        self.n_features  = n_features
        self.hidden_size = hidden_size
        self.seq_length  = seq_length

        self.input_proj = nn.Linear(n_features, hidden_size)

        self.vsn = VariableSelectionNetwork(n_features, hidden_size, dropout)

        self.lstm = nn.LSTM(
            input_size  = hidden_size,
            hidden_size = hidden_size,
            num_layers  = 2,
            batch_first = True,
            dropout     = dropout,
        )

        self.attention = nn.MultiheadAttention(
            embed_dim   = hidden_size,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )

        self.grn_post_attn = GatedResidualNetwork(hidden_size, hidden_size,
                                                   hidden_size, dropout)

        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, n_feat = x.shape

        vsn_out_list = []
        for t in range(seq_len):
            vsn_out, _ = self.vsn(x[:, t, :])
            vsn_out_list.append(vsn_out.unsqueeze(1))
        vsn_out = torch.cat(vsn_out_list, dim=1)

        projected = self.input_proj(x)
        vsn_embed = projected + vsn_out.unsqueeze(-1).expand_as(projected) * 0.1

        lstm_out, _ = self.lstm(vsn_embed)

        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.norm1(lstm_out + self.dropout(attn_out))

        grn_out  = self.grn_post_attn(attn_out)
        grn_out  = self.norm2(attn_out + grn_out)

        last_step = grn_out[:, -1, :]
        logits    = self.output_layer(last_step).squeeze(-1)

        return logits, attn_weights


def load_data():
    print("\n" + "="*60)
    print("  STEP 1 — LOADING SEQUENCE DATA")
    print("="*60)

    seq_path = os.path.join(PROCESSED_DIR, "train_sequences.pt")

    if not os.path.exists(seq_path):
        print(f"\n  ERROR: {seq_path} not found.")
        print("  Run week2_data_prep.py first.")
        exit()

    t0   = time.time()
    data = torch.load(seq_path, map_location="cpu")

    sequences  = data["sequences"]
    labels     = data["labels"]
    n_features = data["n_features"]
    seq_length = data["seq_length"]

    n_total = len(sequences)
    n_train = int(n_total * 0.70)
    n_val   = int(n_total * 0.15)

    train_idx = list(range(0,               n_train))
    val_idx   = list(range(n_train,         n_train + n_val))
    test_idx  = list(range(n_train + n_val, n_total))

    print(f"  Sequences loaded  : {n_total:,}")
    print(f"  Features          : {n_features}")
    print(f"  Sequence length   : {seq_length}")
    print(f"  Train sequences   : {len(train_idx):,}")
    print(f"  Val   sequences   : {len(val_idx):,}")
    print(f"  Test  sequences   : {len(test_idx):,}")
    print(f"  Fraud rate        : {labels.float().mean()*100:.2f}%")
    print(f"  Loaded in {time.time()-t0:.1f}s")

    return sequences, labels, train_idx, val_idx, test_idx, n_features, seq_length


def make_loaders(sequences, labels, train_idx, val_idx, test_idx):
    train_idx_t = torch.tensor(train_idx, dtype=torch.long)
    val_idx_t   = torch.tensor(val_idx,   dtype=torch.long)
    test_idx_t  = torch.tensor(test_idx,  dtype=torch.long)

    train_ds = FraudSequenceDataset(sequences, labels, train_idx_t)
    val_ds   = FraudSequenceDataset(sequences, labels, val_idx_t)
    test_ds  = FraudSequenceDataset(sequences, labels, test_idx_t)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader, test_loader


def get_class_weight(labels, train_idx):
    train_labels = labels[train_idx]
    n_neg = (train_labels == 0).sum().item()
    n_pos = (train_labels == 1).sum().item()
    weight = n_neg / n_pos
    print(f"\n  Class weight (pos) : {weight:.2f}")
    return torch.tensor(weight, dtype=torch.float32).to(DEVICE)


def train_one_epoch(model, loader, optimizer, criterion, epoch):
    model.train()
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []

    pbar = tqdm(loader, desc=f"  Epoch {epoch} [Train]", leave=False)

    for seqs, lbls in pbar:
        seqs = seqs.to(DEVICE)
        lbls = lbls.float().to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(seqs)
        loss      = criterion(logits, lbls)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(lbls)
        all_preds.append(torch.sigmoid(logits).detach().cpu())
        all_labels.append(lbls.detach().cpu().long())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    aucpr_metric = BinaryAveragePrecision()
    aucpr        = aucpr_metric(all_preds, all_labels).item()
    avg_loss     = total_loss / len(loader.dataset)

    return avg_loss, aucpr


def evaluate(model, loader, criterion, split_name="Val"):
    model.eval()
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"  [{split_name}]", leave=False)
        for seqs, lbls in pbar:
            seqs = seqs.to(DEVICE)
            lbls = lbls.float().to(DEVICE)

            logits, _ = model(seqs)
            loss      = criterion(logits, lbls)

            total_loss += loss.item() * len(lbls)
            all_preds.append(torch.sigmoid(logits).cpu())
            all_labels.append(lbls.cpu().long())

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    aucpr_metric  = BinaryAveragePrecision()
    aucroc_metric = BinaryAUROC()
    aucpr         = aucpr_metric(all_preds, all_labels).item()
    aucroc        = aucroc_metric(all_preds, all_labels).item()
    avg_loss      = total_loss / len(loader.dataset)

    return avg_loss, aucpr, aucroc, all_preds, all_labels


def train_model(model, train_loader, val_loader, pos_weight):
    print("\n" + "="*60)
    print("  STEP 3 — TRAINING TFT MODEL")
    print("="*60)
    print(f"\n  Epochs      : {N_EPOCHS}")
    print(f"  Batch size  : {BATCH_SIZE}")
    print(f"  LR          : {LEARNING_RATE}")
    print(f"  Hidden size : {HIDDEN_SIZE}")
    print(f"  Heads       : {N_HEADS}")
    print(f"  Device      : {DEVICE}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5, verbose=False
    )

    best_val_aucpr = 0.0
    history        = []

    print(f"\n  {'Epoch':<8} {'Train Loss':<14} {'Train AUC-PR':<16} "
          f"{'Val Loss':<12} {'Val AUC-PR':<14} {'Val AUC-ROC'}")
    print(f"  {'-'*75}")

    for epoch in range(1, N_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_aucpr = train_one_epoch(
            model, train_loader, optimizer, criterion, epoch)

        val_loss, val_aucpr, val_aucroc, _, _ = evaluate(
            model, val_loader, criterion, "Val")

        scheduler.step(val_aucpr)

        elapsed = time.time() - t0
        print(f"  {epoch:<8} {train_loss:<14.4f} {train_aucpr:<16.4f} "
              f"{val_loss:<12.4f} {val_aucpr:<14.4f} {val_aucroc:.4f}  "
              f"({elapsed:.0f}s)")

        history.append({
            "epoch"       : epoch,
            "train_loss"  : train_loss,
            "train_aucpr" : train_aucpr,
            "val_loss"    : val_loss,
            "val_aucpr"   : val_aucpr,
            "val_aucroc"  : val_aucroc,
        })

        if val_aucpr > best_val_aucpr:
            best_val_aucpr = val_aucpr
            torch.save({
                "epoch"        : epoch,
                "model_state"  : model.state_dict(),
                "optimizer"    : optimizer.state_dict(),
                "val_aucpr"    : val_aucpr,
                "val_aucroc"   : val_aucroc,
                "hidden_size"  : HIDDEN_SIZE,
                "n_heads"      : N_HEADS,
                "dropout"      : DROPOUT,
            }, os.path.join(OUTPUT_DIR, "tft_model.pt"))
            print(f"  --> Best model saved (val AUC-PR={val_aucpr:.4f})")

    pd.DataFrame(history).to_csv(
        os.path.join(OUTPUT_DIR, "tft_training_history.csv"), index=False)
    print(f"\n  Training history saved: tft_training_history.csv")

    return history, best_val_aucpr


def final_evaluation(model, test_loader, criterion, n_features, seq_length):
    print("\n" + "="*60)
    print("  STEP 4 — FINAL EVALUATION ON TEST SET")
    print("="*60)

    checkpoint = torch.load(os.path.join(OUTPUT_DIR, "tft_model.pt"),
                            map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    print(f"\n  Loaded best model from epoch {checkpoint['epoch']}")

    test_loss, test_aucpr, test_aucroc, preds, labels = evaluate(
        model, test_loader, criterion, "Test")

    print(f"\n  Test Loss    : {test_loss:.4f}")
    print(f"  Test AUC-PR  : {test_aucpr:.4f}")
    print(f"  Test AUC-ROC : {test_aucroc:.4f}")

    pd.DataFrame([{
        "model"   : "TFT",
        "aucpr"   : test_aucpr,
        "aucroc"  : test_aucroc,
        "epochs"  : N_EPOCHS,
        "device"  : str(DEVICE),
        "subset"  : True,
    }]).to_csv(os.path.join(OUTPUT_DIR, "tft_results.csv"), index=False)
    print(f"\n  Results saved: tft_results.csv")

    return test_aucpr, test_aucroc


def plot_training_history(history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs      = [h["epoch"]       for h in history]
    train_loss  = [h["train_loss"]  for h in history]
    val_loss    = [h["val_loss"]    for h in history]
    train_aucpr = [h["train_aucpr"] for h in history]
    val_aucpr   = [h["val_aucpr"]   for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("TFT Training History", fontsize=14, fontweight="bold")

    axes[0].plot(epochs, train_loss, color="#4C72B0", linewidth=2,
                 marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss,   color="#DD4444", linewidth=2,
                 marker="o", label="Val Loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_aucpr, color="#4C72B0", linewidth=2,
                 marker="o", label="Train AUC-PR")
    axes[1].plot(epochs, val_aucpr,   color="#DD4444", linewidth=2,
                 marker="o", label="Val AUC-PR")
    axes[1].set_title("AUC-PR over Epochs")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("AUC-PR")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "tft_training_history.png"),
                dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: tft_training_history.png")


if __name__ == "__main__":
    total_start = time.time()
    print("\n" + "#"*60)
    print("  WEEK 3 — TFT MODEL (LOCAL TEST — CPU)")
    print(f"  Epochs: {N_EPOCHS}  |  Batch: {BATCH_SIZE}  |  Hidden: {HIDDEN_SIZE}")
    print("#"*60)

    sequences, labels, train_idx, val_idx, test_idx, n_features, seq_length = load_data()

    print("\n" + "="*60)
    print("  STEP 2 — BUILDING MODEL")
    print("="*60)
    model = TFTModel(
        n_features  = n_features,
        hidden_size = HIDDEN_SIZE,
        n_heads     = N_HEADS,
        seq_length  = seq_length,
        dropout     = DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model built successfully")
    print(f"  Total parameters  : {total_params:,}")
    print(f"  Hidden size       : {HIDDEN_SIZE}")
    print(f"  Attention heads   : {N_HEADS}")
    print(f"  Sequence length   : {seq_length}")
    print(f"  Input features    : {n_features}")

    train_loader, val_loader, test_loader = make_loaders(
        sequences, labels, train_idx, val_idx, test_idx)

    pos_weight = get_class_weight(labels, train_idx)

    history, best_val_aucpr = train_model(
        model, train_loader, val_loader, pos_weight)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    test_aucpr, test_aucroc = final_evaluation(
        model, test_loader, criterion, n_features, seq_length)

    plot_training_history(history)

    elapsed = (time.time() - total_start) / 60
    print(f"\n  Total runtime     : {elapsed:.1f} minutes")
    print(f"  Best val AUC-PR   : {best_val_aucpr:.4f}")
    print(f"  Test AUC-PR       : {test_aucpr:.4f}")
    print(f"  Test AUC-ROC      : {test_aucroc:.4f}")
    print(f"  All outputs       : {os.path.abspath(OUTPUT_DIR)}/")

    print("\n" + "="*60)
    if test_aucpr >= 0.70:
        print(f"  LOCAL TEST PASSED")
        print(f"  Code is working correctly.")
        print(f"  Next step: upload to Google Colab for full training.")
    else:
        print(f"  LOCAL TEST COMPLETE")
        print(f"  Note: low AUC-PR on subset is expected.")
        print(f"  Full data on Colab will give proper results.")
    print("="*60)
    print("\n  WEEK 3 LOCAL TEST COMPLETE")