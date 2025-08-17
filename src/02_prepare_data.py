# src/02_prepare_data.py
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# 1) Load
DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
print(f"Loading: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)

# 2) Features/labels
X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

# 3) Train/test split (stratified to keep the rare frauds in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4) Scale features (fit on TRAIN only to avoid leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5) Report
print("\n=== Shapes ===")
print("X_train:", X_train_scaled.shape, "X_test:", X_test_scaled.shape)

print("\n=== Class counts ===")
print("Train - nonfraud:", int((y_train == 0).sum()), "fraud:", int((y_train == 1).sum()))
print("Test  - nonfraud:", int((y_test == 0).sum()), "fraud:", int((y_test == 1).sum()))

# 6) Save arrays for the next step
outdir = Path(__file__).resolve().parents[1] / "data"
np.save(outdir / "X_train.npy", X_train_scaled)
np.save(outdir / "X_test.npy", X_test_scaled)
np.save(outdir / "y_train.npy", y_train.to_numpy())
np.save(outdir / "y_test.npy", y_test.to_numpy())
print("\nSaved: data/X_train.npy, X_test.npy, y_train.npy, y_test.npy")
