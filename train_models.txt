import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

print("=" * 70)
print("MODEL TRAINING")
print("=" * 70)

# -----------------------------
# Load Feature Selection Output
# -----------------------------

X = np.load("results/X_selected.npy")
y = np.load("results/y.npy")

print("Feature Matrix:", X.shape)
print("Labels:", y.shape)

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# -----------------------------
# Models
# -----------------------------

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    ),

    "SVM": SVC(
        probability=True,
        random_state=42
    )
}

results = []

os.makedirs("results/models", exist_ok=True)

# -----------------------------
# Train
# -----------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, pred)

    precision = precision_score(y_test, pred)

    recall = recall_score(y_test, pred)

    f1 = f1_score(y_test, pred)

    auc = roc_auc_score(y_test, prob)

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        auc
    ])

    joblib.dump(
        model,
        f"results/models/{name}.pkl"
    )

# -----------------------------
# Results
# -----------------------------

results = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC"
    ]
)

print("\n")
print(results)

results.to_csv(
    "results/model_results.csv",
    index=False
)

print("\nSaved model_results.csv")
print("Saved trained models")