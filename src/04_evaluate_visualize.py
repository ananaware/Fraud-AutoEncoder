# src/04_evaluate_visualize.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(exist_ok=True)

# Load arrays produced earlier
y_test = np.load(DATA_DIR / "y_test.npy")
y_pred = np.load(DATA_DIR / "y_pred_test.npy")
scores = np.load(DATA_DIR / "scores_test.npy")

# 1) Confusion matrix + text report
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix [TN FP; FN TP]:")
print(cm)
print("\nClassification report:")
report = classification_report(y_test, y_pred, digits=4)
print(report)

# Save text report too
(ART_DIR / "classification_report.txt").write_text(report)

fig = plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion matrix [TN FP; FN TP]")
plt.colorbar()
ticks = np.arange(2)
plt.xticks(ticks, ["Pred 0", "Pred 1"])
plt.yticks(ticks, ["True 0", "True 1"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
fig.savefig(ART_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

# 2) ROC curve
fpr, tpr, _ = roc_curve(y_test, scores)
roc_auc = auc(fpr, tpr)
fig = plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curve")
plt.legend(loc="lower right")
plt.tight_layout()
fig.savefig(ART_DIR / "roc_curve.png", dpi=150)
plt.close(fig)

# 3) Precision–Recall curve
prec, rec, _ = precision_recall_curve(y_test, scores)
ap = average_precision_score(y_test, scores)
fig = plt.figure()
plt.plot(rec, prec, label=f"AP = {ap:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall curve")
plt.legend(loc="lower left")
plt.tight_layout()
fig.savefig(ART_DIR / "pr_curve.png", dpi=150)
plt.close(fig)

# 4) Score distribution
fig = plt.figure()
plt.hist(scores[y_test == 0], bins=50, alpha=0.7, label="Normal")
plt.hist(scores[y_test == 1], bins=50, alpha=0.7, label="Fraud")
plt.title("Anomaly score distribution (higher = more anomalous)")
plt.xlabel("Score")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
fig.savefig(ART_DIR / "score_hist.png", dpi=150)
plt.close(fig)

print("\nSaved figures to:", ART_DIR)
