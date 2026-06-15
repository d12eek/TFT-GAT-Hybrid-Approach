# TFT-GAT-Hybrid-Approach

A hybrid fraud detection framework combining:

* **Temporal Fusion Transformer (TFT)**
* **Graph Attention Networks (GAT)**
* **LightGBM**
* **XGBoost**

for highly imbalanced financial fraud detection tasks.

## Overview

This project implements a hybrid deep learning + gradient boosting architecture for fraud detection on the IEEE-CIS Fraud Detection dataset.

The model combines:

* Temporal transaction behavior using TFT
* Relational transaction learning using GAT
* Tabular feature learning using LightGBM

The proposed hybrid model achieved:

* **AUC-PR: 0.97**
* **AUC-ROC: 0.98**

on the IEEE-CIS Fraud Detection benchmark dataset.

---

## Architecture

Pipeline Overview:

1. Data preprocessing & feature engineering
2. LightGBM feature augmentation
3. Temporal sequence modeling using TFT
4. Transaction graph construction
5. Graph representation learning using GAT
6. Cross-attention fusion
7. Fraud probability prediction

---

## Tech Stack

* Python
* PyTorch
* PyTorch Geometric
* LightGBM
* XGBoost
* Scikit-learn
* Pandas / NumPy

---

## Dataset

* IEEE-CIS Fraud Detection Dataset
* Kaggle Competition Dataset

---

## Repository Structure

* `Data_prep.py` → preprocessing pipeline
* `Lightgbm_baseline.py` → LightGBM baseline
* `Xgboost_baseline.py` → XGBoost baseline
* `TFT.py` → Temporal Fusion Transformer implementation
* `TFT_GAT_Model.ipynb` → Hybrid model experiments
* `Compare_baseline.py` → baseline comparison

---

## Results

| Model                | AUC-PR   | AUC-ROC  |
| -------------------- | -------- | -------- |
| XGBoost              | 0.7911   | 0.9627   |
| LightGBM             | 0.8342   | 0.9645   |
| TFT-GAT w/o LightGBM | 0.39     | 0.83     |
| TFT-GAT + LightGBM   | **0.97** | **0.98** |

---

## Future Improvements

* Online/streaming fraud detection
* Dynamic graph construction
* Explainable AI integration
* Federated fraud detection
* Advanced temporal encoders

---

