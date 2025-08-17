# Fraud-AutoEncoder — MANIFEST

## Overview
I implemented a fraud detection pipeline using **PyOD AutoEncoder** on the Kaggle Credit Card Fraud dataset.
I trained the AutoEncoder **only on normal transactions** and evaluated on a held-out test set.
This file lists the structure, how to run, dependencies, and my experiment results.

## Project Structure
Fraud-AutoEncoder/
├─ data/
│  ├─ creditcard.csv            # Kaggle dataset (copied locally)
│  ├─ X_train.npy X_test.npy    # preprocessed features (saved by 02 script)
│  ├─ y_train.npy y_test.npy    # labels (saved by 02 script)
├─ src/
│  ├─ 01_load_data.py           # loads CSV, prints shape/columns/missing/class balance
│  ├─ 02_prepare_data.py        # split (stratified), scale, save .npy arrays
│  ├─ 03_train_autoencoder.py   # train PyOD AutoEncoder, evaluate, save preds/scores
│  └─ 04_evaluate_visualize.py  # save confusion matrix, ROC, PR, score histogram
├─ artifacts/
│  ├─ classification_report.txt
│  ├─ confusion_matrix.png
│  ├─ roc_curve.png
│  ├─ pr_curve.png
│  └─ score_hist.png
├─ MANIFEST.md                  # this file
└─ (optional) requirements.txt  # environment lock file

## How to Run (repro steps)
From the project root:
1) `python src/01_load_data.py`
2) `python src/02_prepare_data.py`
3) `python src/03_train_autoencoder.py`
4) `python src/04_evaluate_visualize.py`

## Environment
Python 3.12.x (virtualenv)
Key packages: pyod==2.0.5, scikit-learn==1.7.1, pandas==2.3.1, numpy==2.2.6,
matplotlib==3.10.5, imbalanced-learn==0.14.0, tensorflow-cpu==2.20.0,
torch==2.8.0+cpu, tqdm==4.67.1

## Dataset
Kaggle “Fraud Detection” — saved as `data/creditcard.csv`. Columns: `Time`, `V1..V28`,
`Amount`, `Class` (0=normal, 1=fraud). Highly imbalanced.

## Modeling Notes
I trained on **only normal** transactions to learn “normal” patterns. I set
`contamination` to the overall fraud rate so PyOD calibrates the threshold.
I report thresholded metrics (confusion matrix, precision/recall/F1) and ranking metrics
(ROC-AUC, PR-AUC) using anomaly scores.

## Results (my run)
Confusion Matrix `[TN FP; FN TP]`:
[[56754   110],
 [   18    80]]

Classification Report (class 1 is fraud): precision≈0.42, recall≈0.82, f1≈0.56  
Curve Metrics: ROC-AUC≈0.955, PR-AUC≈0.597

## Artifacts
- `artifacts/confusion_matrix.png` — visual TN/FP/FN/TP counts
- `artifacts/roc_curve.png` — ROC with AUC
- `artifacts/pr_curve.png` — Precision–Recall with AP
- `artifacts/score_hist.png` — anomaly score separation
- `artifacts/classification_report.txt` — full precision/recall/F1 text
