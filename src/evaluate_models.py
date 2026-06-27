import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    classification_report
)

# -------------------------------------------------------
# Load Data
# -------------------------------------------------------

X = np.load("results/X_selected.npy")
y = np.load("results/y.npy")

results = pd.read_csv("results/model_results.csv")

os.makedirs("results/figures", exist_ok=True)

print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# -------------------------------------------------------
# Cross Validation
# -------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {

    "Random Forest":
        joblib.load("results/models/random_forest.pkl"),

    "XGBoost":
        joblib.load("results/models/xgboost.pkl"),

    "SVM":
        joblib.load("results/models/svm.pkl")

}

cv_scores = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    cv_scores.append([
        name,
        scores.mean(),
        scores.std()
    ])

    print(
        f"{name}: "
        f"{scores.mean():.4f} ± {scores.std():.4f}"
    )

cv_df = pd.DataFrame(
    cv_scores,
    columns=[
        "Model",
        "CV Mean Accuracy",
        "CV Std"
    ]
)

cv_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

print("\nCross Validation Saved")

# -------------------------------------------------------
# Best Model
# -------------------------------------------------------

best_model_name = results.sort_values(
    by="Accuracy",
    ascending=False
).iloc[0]["Model"]

print("\nBest Model:", best_model_name)

filename = best_model_name.lower().replace(" ", "_") + ".pkl"

model = joblib.load(
    f"results/models/{filename}"
)

# -------------------------------------------------------
# Predictions
# -------------------------------------------------------

pred = model.predict(X)

prob = model.predict_proba(X)[:,1]

# -------------------------------------------------------
# Confusion Matrix
# -------------------------------------------------------

disp = ConfusionMatrixDisplay.from_predictions(
    y,
    pred
)

plt.tight_layout()

plt.savefig(
    "results/figures/confusion_matrix.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# ROC Curve
# -------------------------------------------------------

RocCurveDisplay.from_predictions(
    y,
    prob
)

plt.tight_layout()

plt.savefig(
    "results/figures/roc_curve.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# Precision Recall Curve
# -------------------------------------------------------

PrecisionRecallDisplay.from_predictions(
    y,
    prob
)

plt.tight_layout()

plt.savefig(
    "results/figures/pr_curve.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# Classification Report
# -------------------------------------------------------

report = classification_report(
    y,
    pred,
    output_dict=True
)

pd.DataFrame(report).transpose().to_csv(
    "results/classification_report.csv"
)

print("Classification Report Saved")

# -------------------------------------------------------
# Accuracy Comparison
# -------------------------------------------------------

plt.figure(figsize=(8,5))

plt.bar(
    results["Model"],
    results["Accuracy"]
)

plt.ylabel("Accuracy")

plt.title("Model Comparison")

plt.tight_layout()

plt.savefig(
    "results/figures/model_accuracy.png",
    dpi=300
)

plt.close()

print("\nEvaluation Complete!")

print("\nGenerated Files:")

print("results/cross_validation_results.csv")
print("results/classification_report.csv")

print("results/figures/confusion_matrix.png")
print("results/figures/roc_curve.png")
print("results/figures/pr_curve.png")
print("results/figures/model_accuracy.png")