import numpy as np
import pandas as pd
import os
import joblib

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

print("="*70)
print("MODEL TRAINING")
print("="*70)

# -------------------------
# Load Data
# -------------------------

X = np.load("results/X_selected.npy")
y = np.load("results/y.npy")

print("Dataset Shape:", X.shape)

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# -------------------------
# Models
# -------------------------

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        eval_metric="logloss"
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    )

}

results = []

os.makedirs("results/models", exist_ok=True)

# -------------------------
# Train Models
# -------------------------

for name, model in models.items():

    print("\nTraining", name)

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, pred)

    precision = precision_score(y_test, pred)

    recall = recall_score(y_test, pred)

    f1 = f1_score(y_test, pred)

    roc = roc_auc_score(y_test, prob)

    results.append([

        name,
        accuracy,
        precision,
        recall,
        f1,
        roc

    ])

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        model,
        f"results/models/{filename}"
    )

    print(name, "Saved")

# -------------------------
# Save Results
# -------------------------

results_df = pd.DataFrame(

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

results_df.to_csv(
    "results/model_results.csv",
    index=False
)

print("\nTraining Complete")

print(results_df)

print("\nSaved:")
print("results/model_results.csv")
print("results/models/")