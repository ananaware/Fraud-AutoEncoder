# src/01_load_data.py
from pathlib import Path
import pandas as pd

# Build an absolute path to data/creditcard.csv no matter where we run from
DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"

print(f"Loading: {DATA_FILE}")
df = pd.read_csv(DATA_FILE)

print("\n=== Basic shape ===")
print(df.shape)  # (rows, cols)

print("\n=== Columns ===")
print(list(df.columns))

print("\n=== Missing values (total) ===")
print(int(df.isna().sum().sum()))

# The classic credit card dataset uses 'Class' as the label: 0 = normal, 1 = fraud
label_col = "Class"
if label_col in df.columns:
    print("\n=== Class balance ===")
    print(df[label_col].value_counts(dropna=False))
else:
    print("\n[!] Couldn't find 'Class' column — we'll inspect columns and adjust later.")
