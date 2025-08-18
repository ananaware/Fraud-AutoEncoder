Fraud Detection with PyOD AutoEncoder — Report  

 

IDE: PyCharm 
 Repo: https://github.com/ananaware/Fraud-AutoEncoder 

 

The goal is to train an AutoEncoder (a kind of neural network) using PyOD to learn what “normal” transactions look like and then flag anomalies by looking at reconstruction error (how badly the model fails to recreate an input). Higher error ⇒ more suspicious. I will use an anonymized credit-card transactions dataset from Kaggle. 

First, I opened Windows Command Prompt and checked what I already had by running the version commands. I saw that python --version showed 3.8.10, the py launcher reported 3.13.5, and pip --version pointed to the 3.8 install. That told me I had two Python versions on my machine and pip was tied to the older one. I also confirmed that pip existed for 3.13 with py -3.13 -m pip --version, so I knew the newer toolchain was available if I needed it. Next, I created a brand-new PyCharm project and let PyCharm make a virtual environment (venv) for me so everything would stay isolated. I opened the PyCharm Terminal and checked that the venv was active; the prompt showed the venv name and pip was clearly coming from the project folder, which meant I was installing in the right place. 

Then came the important compatibility decision. Although PyOD itself can install under newer Python, its AutoEncoder relies on deep-learning backends, and on Windows TensorFlow support is smooth on Python 3.12 but usually bumpy on 3.13. To avoid headaches later, I switched the project interpreter to Python 3.12.7 right inside PyCharm. When PyCharm complained that a .venv already existed, I simply created a new one called. venv312. After applying the change and reopening the Terminal, python --version showed 3.12.7 and pip --version pointed into .venv312, so the project was now on the supported stack. 

With the interpreter settled, I upgraded the packaging tools (pip, setuptools, wheel) and installed the core libraries I’d need: pyod, scikit-learn, pandas, numpy, matplotlib, and imbalanced-learn. Those all installed cleanly. I then installed TensorFlow (pip install tensorflow; I also grabbed the CPU-only wheel, which is fine for this assignment), and the install completed successfully. The long “oneDNN custom operations are on” messages I saw afterward were just informational logs from TensorFlow, not errors. 

When I did my first quick import test to make sure PyOD’s AutoEncoder was usable, Python complained that torch wasn’t found. That made sense because the current PyOD AutoEncoder implementation uses PyTorch under the hood. I fixed that by installing the official CPU wheels for Windows: pip install --upgrade "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu. After that, I tried the import again and hit one more missing piece—tqdm, which PyOD’s deep-learning base uses for progress bars—so I installed it with pip install tqdm. 

Finally, I reran the import test: I imported torch, numpy, pandas, sklearn, pyod, and tensorflow, and from pyod.models.auto_encoder I imported AutoEncoder. This time it printed a neat “OK” line with versions: torch 2.8.0+cpu, numpy 2.2.6, pandas 2.3.1, scikit-learn 1.7.1, pyod 2.0.5, and tensorflow 2.20.0. That confirmed my environment was fully set up and ready to train the AutoEncoder on the dataset. 

That’s everything I did in Step 1, end to end: I checked my starting point, created a clean PyCharm venv, switched to Python 3.12 for TensorFlow compatibility, installed the core data/ML stack, added TensorFlow, added PyTorch and tqdm for PyOD’s AutoEncoder, and validated the whole thing with a real import test. This is what my page looks like:  

 

Inside PyCharm, I created two folders at the project root: data/ (for raw files like CSVs) and src/ (for my Python code). I did this from the Project panel (right-click → New → Directory). The point was to keep data separate from code so paths are simple and my project stays tidy. If I wanted to, I could’ve done it in the Terminal with mkdir data and mkdir src, but I used the UI. 

I signed into Kaggle, opened the “Fraud Detection” dataset by whenamancodes, and clicked Download dataset as zip. Windows saved it in Downloads\archive. Inside that folder I saw a file with the Excel icon—this was actually creditcard.csv (Windows shows CSVs with the Excel icon). I copied it into my project’s data/ folder. To be sure it landed in the right place, I used the PyCharm Terminal and ran: dir data. It listed creditcard.csv with a size (~150 MB), so I knew the file path was correct. No issues here, but if the file name had been different, I would have adjusted my code accordingly. 

I created src/01_load_data.py and loaded the CSV using an absolute path built with Path(__file__).resolve().parents[1] / "data" / "creditcard.csv". I used an absolute path on purpose so the script works no matter where I run it from. I printed the shape, the columns, total missing values, and the class balance. Running: python src/01_load_data.py and it gave me: 

Shape (284807, 31) → 284,807 rows, 31 columns. 

Columns included Time, V1…V28, Amount, and Class (the label). 

0 missing values overall → clean dataset. 

Class counts: 284,315 normal (0) and 492 fraud (1) → extremely imbalanced. 
 This told me the file was read correctly and the target column was present, which is exactly what I needed before modeling. 

This is the code I used :  
src/01_load_data.py 

from pathlib import Path import pandas as pd 

Build an absolute path to data/creditcard.csv no matter where we run from 

DATA_FILE = Path(file).resolve().parents[1] / "data" / "creditcard.csv" 

print(f"Loading: {DATA_FILE}") df = pd.read_csv(DATA_FILE) 

print("\n=== Basic shape ===") print(df.shape) # (rows, cols) 

print("\n=== Columns ===") print(list(df.columns)) 

print("\n=== Missing values (total) ===") print(int(df.isna().sum().sum())) 

# The classic credit card dataset uses 'Class' as the label: 0 = normal, 1 = fraud 

label_col = "Class" if label_col in df.columns: print("\n=== Class balance ===") print(df[label_col].value_counts(dropna=False)) else: print("\n[!] Couldn't find 'Class' column — we'll inspect columns and adjust later.") 

Next, I wrote src/02_prepare_data.py to do proper preprocessing: 

Dropped Class into y and kept the rest as X. 

Did a stratified train/test split (80/20) so the rare frauds appear in both sets. 

Fit a StandardScaler on train only (to avoid data leakage) and transformed train and test. 

Saved the arrays to .npy files so later scripts can load them instantly. 

I ran: python src/02_prepare_data.py and saw: 

Shapes: X_train (227845, 30) and X_test (56962, 30) — makes sense (80/20 of 284,807 and 30 features because Class is excluded). 

Class counts: Train 227,451 normal / 394 fraud; Test 56,864 normal / 98 fraud — stratification worked. 

It saved X_train.npy, X_test.npy, y_train.npy, y_test.npy into data/. 

This is the code I used : 
src/02_prepare_data.py 

from pathlib import Path import pandas as pd from sklearn.model_selection import train_test_split from sklearn.preprocessing import StandardScaler import numpy as np 

# Load 

DATA_FILE = Path(file).resolve().parents[1] / "data" / "creditcard.csv" print(f"Loading: {DATA_FILE}") df = pd.read_csv(DATA_FILE) 

# Features/labels 

X = df.drop(columns=["Class"]) y = df["Class"].astype(int) 

# Train/test split (stratified to keep the rare frauds in both sets) 

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.20, random_state=42, stratify=y ) 

# Scale features (fit on TRAIN only to avoid leakage) 

scaler = StandardScaler() X_train_scaled = scaler.fit_transform(X_train) X_test_scaled = scaler.transform(X_test) 

# Report 

print("\n=== Shapes ===") print("X_train:", X_train_scaled.shape, "X_test:", X_test_scaled.shape) 

print("\n=== Class counts ===") print("Train - nonfraud:", int((y_train == 0).sum()), "fraud:", int((y_train == 1).sum())) print("Test - nonfraud:", int((y_test == 0).sum()), "fraud:", int((y_test == 1).sum())) 

# Save arrays for the next step 

outdir = Path(file).resolve().parents[1] / "data" np.save(outdir / "X_train.npy", X_train_scaled) np.save(outdir / "X_test.npy", X_test_scaled) np.save(outdir / "y_train.npy", y_train.to_numpy()) np.save(outdir / "y_test.npy", y_test.to_numpy()) print("\nSaved: data/X_train.npy, X_test.npy, y_train.npy, y_test.npy") 

Troubleshooting I kept in mind: 

I verified the active environment (.venv312) is shown at the bottom-right of PyCharm so imports and scripts run against the correct Python (3.12). 

I used an absolute path for the CSV to avoid the common “file not found” problem when the working directory changes. 

I double-checked the CSV name with dir data before coding, so I wouldn’t typo the filename. 

I organized the project, pulled in the dataset, confirmed its structure, and produced clean, scaled train/test arrays ready for modeling. 

 

 

 

 

 

 

I wrote src/03_train_autoencoder.py to load the NumPy arrays I saved earlier (X_train.npy, X_test.npy, y_train.npy, y_test.npy). I trained only on normal transactions (label 0) because an AutoEncoder learns the “normal shape” of data and flags things it can’t reconstruct well. I also computed contamination (approximate fraud rate) from the labels to calibrate the default decision threshold. 

from pathlib import Path 
import numpy as np 
from pyod.models.auto_encoder import AutoEncoder 
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score 
 
DATA_DIR = Path(__file__).resolve().parents[1] / "data" 
X_train = np.load(DATA_DIR / "X_train.npy") 
X_test  = np.load(DATA_DIR / "X_test.npy") 
y_train = np.load(DATA_DIR / "y_train.npy") 
y_test  = np.load(DATA_DIR / "y_test.npy") 
 
X_train_norm = X_train[y_train == 0]  # train on normals only 
 
contamination = float((y_train.sum() + y_test.sum()) / (len(y_train) + len(y_test))) 
print(f"Training normals shape: {X_train_norm.shape}, contamination≈{contamination:.6f}") 
 

When I ran it, I saw: 

Training normals shape: (227451, 30), contamination≈0.001727 
That means ~0.17% of all transactions are fraud, which matches the well-known imbalance in this dataset. 

 
At first I tried older args like hidden_neurons= and epochs=, but my PyOD 2.x raised errors (“unexpected keyword argument”). So I simplified and relied on defaults, passing only contamination, which PyOD uses to set the outlier threshold. 

# Build the model with defaults (compatible with my PyOD version) 
ae = AutoEncoder(contamination=contamination) 
 
 I fit the AutoEncoder only on normal transactions so it learns “normal.” The purple tqdm bar showed 10 training steps (internal default). 

ae.fit(X_train_norm) The Command I ran (from project root): 

python src/03_train_autoencoder.py 
I saw: 

Training: 100%|██████████| 10/10 [05:07<00:00, 30.79s/it] 

That just means training completed. 
 I produced anomaly scores (continuous) and binary predictions (0=normal, 1=fraud). Scores are used for AUC metrics; predictions are used for confusion matrix and the classification report. 

scores_test = ae.decision_function(X_test)  # higher ⇒ more anomalous 
y_pred_test = ae.predict(X_test)            # 0/1 labels 
 

 

 
 I printed the confusion matrix, a classification report, and curve metrics (ROC-AUC and PR-AUC). Then I saved predictions and scores for plotting in the next step. 

print("\n=== Evaluation on TEST set ===") 
print("Confusion matrix [TN FP; FN TP]:") 
print(confusion_matrix(y_test, y_pred_test)) 
 
print("\nClassification report:") 
print(classification_report(y_test, y_pred_test, digits=4)) 
 
roc = roc_auc_score(y_test, scores_test) 
ap  = average_precision_score(y_test, scores_test) 
print(f"ROC-AUC (scores): {roc:.4f}") 
print(f"PR-AUC (Average Precision): {ap:.4f}") 
 
np.save(DATA_DIR / "y_pred_test.npy", y_pred_test) 
np.save(DATA_DIR / "scores_test.npy", scores_test) 
print("\nSaved: data/y_pred_test.npy, data/scores_test.npy") 
 

What I got and what it means: 

Confusion matrix [TN FP; FN TP]: 
[[56754   110] 
 [   18    80]] 

TN 56,754: correct normals 

FP 110: normal flagged as fraud (false alarms) 

FN 18: fraud missed 

TP 80: fraud caught 

precision  recall  f1 for class 1 (fraud) ≈ 0.4211 / 0.8163 / 0.5556 
accuracy ≈ 0.9978, ROC-AUC ≈ 0.9554, PR-AUC ≈ 0.5974 

Recall ~0.82 means I caught ~82% of frauds (good for loss prevention). 

Precision ~0.42 means some alerts are false positives (common trade-off in fraud). 

ROC-AUC ~0.96 is strong (good ranking ability overall). 

PR-AUC ~0.60 is informative for rare positives (fraud) and shows the model is useful in the imbalanced setting. 

 
 I created src/04_evaluate_visualize.py. It loads y_test, y_pred_test.npy, and scores_test.npy, prints the confusion matrix and classification report, saves the report to artifacts/classification_report.txt, and generates four plots into an artifacts/ folder: 

confusion_matrix.png 

roc_curve.png (plus AUC in the legend) 

pr_curve.png (plus Average Precision in the legend) 

score_hist.png (histograms of anomaly scores for normal vs fraud) 

# Paths 
ROOT = Path(__file__).resolve().parents[1] 
DATA_DIR = ROOT / "data" 
ART_DIR  = ROOT / "artifacts" 
ART_DIR.mkdir(exist_ok=True) 
 
# Load arrays 
y_test = np.load(DATA_DIR / "y_test.npy") 
y_pred = np.load(DATA_DIR / "y_pred_test.npy") 
scores = np.load(DATA_DIR / "scores_test.npy") 
 
# Print & save text report 
cm = confusion_matrix(y_test, y_pred) 
print("Confusion matrix [TN FP; FN TP]:") 
print(cm) 
from sklearn.metrics import classification_report, roc_curve, auc, precision_recall_curve, average_precision_score 
report = classification_report(y_test, y_pred, digits=4) 
print("\nClassification report:") 
print(report) 
(ART_DIR / "classification_report.txt").write_text(report) 
 
# Save figures (confusion matrix, ROC, PR, histogram) ... 
# (full plotting code draws each figure and saves to ART_DIR/*.png) 

The Command I ran: 

python src/04_evaluate_visualize.py 
It printed the same matrix/report (good consistency) and: 

Saved figures to: C:\Users\anush\PycharmProjects\Fraud-AutoEncoder\artifacts 
 
 I listed the folder to confirm the PNGs, and the text report were written: 

dir artifacts and I saw: 

classification_report.txt 
confusion_matrix.png 
roc_curve.png 
pr_curve.png 
score_hist.png 

This tells me I now have clean, ready-to-paste artifacts for my Word document and for my GitHub repo. When PyOD’s AutoEncoder rejected old constructor args like hidden_neurons and epochs, I simplified to defaults (AutoEncoder(contamination=...)). That matched my installed PyOD 2.x API and fixed the errors. Any TensorFlow oneDNN messages I saw were info only, not errors. Training on normals only and using contamination to set the threshold is standard for unsupervised fraud detection with AutoEncoders. 

 

 

 

 

 

 

 

 

Artifacts listing: I ran dir artifacts in my PyCharm Terminal to confirm all experiment outputs were generated. This folder contains the text metrics (classification_report.txt) and the four figures I’ll include in my report: confusion_matrix.png, roc_curve.png, pr_curve.png, and score_hist.png. The matching timestamps show they were all produced by the same evaluation run. 

The classification report (precision, recall, F1, support) for both classes. 
 What it shows: 

For class 1 (fraud), I care most about recall (how many frauds I caught) and precision (how many alerts were actually fraud). 

In my run, recall is high (around 0.82), so I’m catching most frauds; precision is lower (around 0.42), which means some false alarms—this trade-off is normal in fraud detection. 

This report gives a clear, per-class view of performance, not just overall accuracy. 

 

screenshot_confusion.png 

The confusion matrix image shows (TN, FP; FN, TP): 

TN = normal correctly labeled normal 

FP = normal flagged as fraud (false alarm) 

FN = fraud missed 

TP = fraud correctly caught 

I can see the real counts. In my run, FN is small and TP is solid, which matches the high recall. FP is low relative to total normals, which is good for customer experience. 

 

The ROC curve (TPR vs. FPR) with AUC shown, shows: how well the model ranks frauds above normals across all possible thresholds. It matters as my ROC-AUC is about 0.96, which means the model separates frauds from normals very well in a ranking sense. 

 

 

Precision–Recall curve with Average Precision (AP) it shows the balance between precision and recall as I move the threshold. It matters for imbalanced data like fraud, PR is more informative than ROC. My AP is about 0.60, which is strong for this dataset and confirms the model is useful even when frauds are rare. 

 

Anomaly score histogram for normal vs. Fraud and it shows: fraud scores are generally higher than normal scores (shift to the right), this visual proves the AutoEncoder learned “normal” patterns and assigns larger anomaly scores to unusual (fraud) transactions. It also helps me choose a threshold. 

 

After this, I created a simple project guide called MANIFEST.md in the root of my PyCharm project. I did this so anyone opening the repo can quickly understand what the project is, where the code lives, how to run it, and where the outputs are saved. In the file, I wrote a short overview of the goal (training a PyOD AutoEncoder on the Kaggle credit-card dataset), showed the folder layout (data/, src/, artifacts/), and listed the exact commands to run each script. I saved it as a Markdown file so it’s easy to read on GitHub. This is what I wrote: 

Fraud-AutoEncoder — MANIFEST 

#Overview 

I implemented a fraud detection pipeline using PyOD AutoEncoder on the Kaggle Credit Card Fraud dataset. I trained the AutoEncoder only on normal transactions and evaluated on a held-out test set. This file lists the structure, how to run, dependencies, and my experiment results. 

#Project Structure 

Fraud-AutoEncoder/ ├─ data/ │ ├─ creditcard.csv # Kaggle dataset (copied locally) │ ├─ X_train.npy X_test.npy # preprocessed features (saved by 02 script) │ ├─ y_train.npy y_test.npy # labels (saved by 02 script) ├─ src/ │ ├─ 01_load_data.py # loads CSV, prints shape/columns/missing/class balance │ ├─ 02_prepare_data.py # split (stratified), scale, save .npy arrays │ ├─ 03_train_autoencoder.py # train PyOD AutoEncoder, evaluate, save preds/scores │ └─ 04_evaluate_visualize.py # save confusion matrix, ROC, PR, score histogram ├─ artifacts/ │ ├─ classification_report.txt │ ├─ confusion_matrix.png │ ├─ roc_curve.png │ ├─ pr_curve.png │ └─ score_hist.png ├─ MANIFEST.md # this file └─ (optional) requirements.txt # environment lock file 

#How to Run (repro steps) 

From the project root: 

python src/01_load_data.py 

python src/02_prepare_data.py 

python src/03_train_autoencoder.py 

python src/04_evaluate_visualize.py 

#Environment 

Python 3.12.x (virtualenv) Key packages: pyod==2.0.5, scikit-learn==1.7.1, pandas==2.3.1, numpy==2.2.6, matplotlib==3.10.5, imbalanced-learn==0.14.0, tensorflow-cpu==2.20.0, torch==2.8.0+cpu, tqdm==4.67.1 

#Dataset 

Kaggle “Fraud Detection” — saved as data/creditcard.csv. Columns: Time, V1..V28, Amount, Class (0=normal, 1=fraud). Highly imbalanced. 

#Modeling Notes 

I trained on only normal transactions to learn “normal” patterns. I set contamination to the overall fraud rate so PyOD calibrates the threshold. I report thresholded metrics (confusion matrix, precision/recall/F1) and ranking metrics (ROC-AUC, PR-AUC) using anomaly scores. 

#Results (my run) 

Confusion Matrix [TN FP; FN TP]: [[56754 110], [ 18 80]] 

Classification Report (class 1 is fraud): precision≈0.42, recall≈0.82, f1≈0.56 

Curve Metrics: ROC-AUC≈0.955, PR-AUC≈0.597 

Artifacts 

artifacts/confusion_matrix.png — visual TN/FP/FN/TP counts 

artifacts/roc_curve.png — ROC with AUC 

artifacts/pr_curve.png — Precision–Recall with AP 

artifacts/score_hist.png — anomaly score separation 

artifacts/classification_report.txt — full precision/recall/F1 text 

After that I captured my Python environment into a requirements.txt file so the project is reproducible. In the PyCharm terminal, at the project root, I ran pip freeze > requirements.txt. That command recorded the precise versions of all the packages I installed in my virtual environment (like pyod, scikit-learn, pandas, numpy, matplotlib, tensorflow-cpu, torch, and tqdm). I confirmed the file existed with dir requirements.txt. This step makes it easy for someone else to set up the same environment with pip install -r requirements.txt. 

I added a .gitignore so I don’t accidentally commit large or local-only files. I created .gitignore in the root and added entries to ignore compiled Python caches (__pycache__/, *.pyc), my virtual environments (.venv/, .venv*/), and local data artifacts like data/creditcard.csv and data/*.npy. I also ignored editor/OS crumbs such as .idea/, .vscode/, and .DS_Store. This keeps the repository clean and focused on code, docs, and results. 

I turned the folder into a Git repository and made my first snapshot. I ran git init to create a repo, then git status to see untracked files. I staged the key items with git add MANIFEST.md requirements.txt .gitignore src artifacts and committed with git commit -m "Initial commit: code, manifest, results". That captured my scripts (src/01_load_data.py, 02_prepare_data.py, 03_train_autoencoder.py, 04_evaluate_visualize.py), the docs, and the figures and metrics under artifacts/.This is what i wrote in .gitignore : 

--- Python / build junk --- 

__Pycache__/ *.pyc *.pyo *.pyd 

--- Virtual environments --- 

.venv/ .venv*/ 

--- Local data (large / licensed) --- 

data/creditcard.csv data/*.npy 

--- OS / editor files --- 

.DS_Store .vscode/ .idea/ 

I standardized the branch name to main so it matches modern defaults and plays nicely with GitHub. In the terminal I ran git branch -M main. I also checked that everything looked right with another quick git status. This step is small, but it avoids confusion later when pushing or creating pull requests. 

 

 I published the repo to GitHub so I could share a link in my deliverables and it’s live at https://github.com/ananaware/Fraud-AutoEncoder. 

CONCLUSION: 

I built a fraud detection pipeline using the PyOD AutoEncoder on the Kaggle credit card transactions dataset. The AutoEncoder learns “normal” behavior from non-fraud transactions and flags anomalies. I trained on normal data only and evaluated on a held-out test set. 

2) Environment & Dependencies 

Python 3.12 (virtualenv) 

Key packages: pyod, scikit-learn, pandas, numpy, matplotlib, tensorflow-cpu, torch, tqdm 

Full list is in requirements.txt (generated via pip freeze > requirements.txt). 

3) Data 

Dataset: Kaggle “Fraud Detection” (credit card transactions). 

Local file: data/creditcard.csv 

Target label: Class (0 = normal, 1 = fraud) 

Highly imbalanced (fraud ≈ 0.17%). 

4) Project Structure 

Fraud-AutoEncoder/ 
  data/                # creditcard.csv + .npy arrays 
  src/ 
    01_load_data.py 
    02_prepare_data.py 
    03_train_autoencoder.py 
    04_evaluate_visualize.py 
  artifacts/ 
    confusion_matrix.png 
    roc_curve.png 
    pr_curve.png 
    score_hist.png 
    classification_report.txt 
  MANIFEST.md 
  requirements.txt 
  .gitignore 
 

5) What I did (step by step) 

Load & inspect (01_load_data.py) 
 I loaded data/creditcard.csv and printed shape, columns, missing values, and class balance. 

Prepare data (02_prepare_data.py) 
 I created a stratified train/test split, scaled features with StandardScaler, and saved numpy arrays: 
 data/X_train.npy, X_test.npy, y_train.npy, y_test.npy. 

Train AutoEncoder (03_train_autoencoder.py) 
 I trained a PyOD AutoEncoder on only normal training rows (y_train==0). I set contamination to the global fraud rate so PyOD calibrates the anomaly threshold automatically. Then I computed anomaly scores and binary predictions on the test set. 

Visualize & save results (04_evaluate_visualize.py) 
 I generated and saved: confusion_matrix.png, roc_curve.png, pr_curve.png, score_hist.png, and a text classification_report.txt. 

6) Commands I ran 

python src/01_load_data.py 
python src/02_prepare_data.py 
python src/03_train_autoencoder.py 
python src/04_evaluate_visualize.py 
 

7) Results (my run) 

Confusion matrix [TN FP; FN TP]: 

[[56754   110] 
 [   18    80]] 
 

Classification report (class 1 = fraud): 

precision ≈ 0.4211 

recall ≈ 0.8163 

f1-score ≈ 0.5556 

accuracy ≈ 0.9978 

Curve metrics: 

ROC-AUC ≈ 0.9554 

PR-AUC (Average Precision) ≈ 0.5974 

Insert screenshots (evidence) 

Below, I added the saved figures from artifacts/: 

Confusion Matrix — insert artifacts/confusion_matrix.png 

ROC Curve — insert artifacts/roc_curve.png 

Precision-Recall Curve — insert artifacts/pr_curve.png 

Anomaly Score Histogram — insert artifacts/score_hist.png 

Terminal metrics — a screenshot of the console showing the confusion matrix and classification report. 

8) Notes 

I set contamination to the dataset’s fraud rate. This lets PyOD pick a threshold consistent with the expected outlier proportion. 

I trained on normal-only data to fit the AutoEncoder to typical behavior and flag deviations. 

I used StandardScaler because neural nets and distance-based models benefit from normalized inputs. 

9) How to run 

Clone: git clone https://github.com/ananaware/Fraud-AutoEncoder.git 

Create & activate a Python 3.12 virtualenv. 

Install deps: pip install -r requirements.txt 

Put creditcard.csv in data/. 

Run the scripts  

 

 

 

 

 

 
