# src/03_train_autoencoder.py
from pathlib import Path
import numpy as np
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score

# --- Load preprocessed arrays ---
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
X_train = np.load(DATA_DIR / "X_train.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

# --- Train only on NORMAL transactions (unsupervised setting) ---
X_train_norm = X_train[y_train == 0]

# Use the overall fraud rate to calibrate the outlier threshold
contamination = float((y_train.sum() + y_test.sum()) / (len(y_train) + len(y_test)))
print(f"Training normals shape: {X_train_norm.shape}, contamination≈{contamination:.6f}")

# --- Build & fit the AutoEncoder ---
ae = AutoEncoder(contamination=contamination)  # keep it simple with defaults
ae.fit(X_train_norm)

# --- Score & predict on the test set ---
scores_test = ae.decision_function(X_test)  # higher = more anomalous
y_pred_test = ae.predict(X_test)            # 0 = normal, 1 = outlier

# --- Metrics ---
print("\n=== Evaluation on TEST set ===")
print("Confusion matrix [TN FP; FN TP]:")
print(confusion_matrix(y_test, y_pred_test))

print("\nClassification report:")
print(classification_report(y_test, y_pred_test, digits=4))

roc = roc_auc_score(y_test, scores_test)
ap = average_precision_score(y_test, scores_test)
print(f"ROC-AUC (scores): {roc:.4f}")
print(f"PR-AUC (Average Precision): {ap:.4f}")

# --- Save outputs for later steps ---
np.save(DATA_DIR / "y_pred_test.npy", y_pred_test)
np.save(DATA_DIR / "scores_test.npy", scores_test)
print("\nSaved: data/y_pred_test.npy, data/scores_test.npy")
