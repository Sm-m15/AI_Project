import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("SHAP EXPLAINABILITY")
print("=" * 70)

# -------------------------------------------------------
# Load Data
# -------------------------------------------------------

X = np.load("results/X_selected.npy")

gene_names = pd.read_csv(
    "results/selected_gene_names.csv"
)["Gene_ID"].tolist()

print("Dataset Shape:", X.shape)

# -------------------------------------------------------
# Load Best Model (XGBoost)
# -------------------------------------------------------

model = joblib.load(
    "results/models/xgboost.pkl"
)

print("Model Loaded Successfully")

# -------------------------------------------------------
# SHAP Explainer
# -------------------------------------------------------

explainer = shap.TreeExplainer(model)

print("Calculating SHAP Values...")

shap_values = explainer.shap_values(X)

os.makedirs("results/figures", exist_ok=True)

# -------------------------------------------------------
# Summary Plot
# -------------------------------------------------------

plt.figure(figsize=(12,8))

shap.summary_plot(
    shap_values,
    X,
    feature_names=gene_names,
    show=False
)

plt.tight_layout()

plt.savefig(
    "results/figures/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# -------------------------------------------------------
# Bar Plot
# -------------------------------------------------------

plt.figure(figsize=(12,8))

shap.summary_plot(
    shap_values,
    X,
    feature_names=gene_names,
    plot_type="bar",
    show=False
)

plt.tight_layout()

plt.savefig(
    "results/figures/shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# -------------------------------------------------------
# Save Mean Absolute SHAP Values
# -------------------------------------------------------

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Gene_ID": gene_names,
    "Mean_SHAP": importance
})

importance_df = importance_df.sort_values(
    by="Mean_SHAP",
    ascending=False
)

importance_df.to_csv(
    "results/shap_feature_importance.csv",
    index=False
)

print("\nTop 10 Important Genes")
print(importance_df.head(10))

print("\nFiles Saved")

print("results/figures/shap_summary.png")
print("results/figures/shap_bar.png")
print("results/shap_feature_importance.csv")