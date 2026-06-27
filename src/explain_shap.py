import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("SHAP EXPLAINABILITY")
print("=" * 70)

# --------------------------
# Load Data
# --------------------------

X = np.load("results/X_selected.npy")

gene_names = pd.read_csv(
    "results/selected_gene_names.csv"
)["Gene_ID"].tolist()

print("Samples :", X.shape[0])
print("Genes   :", X.shape[1])

# --------------------------
# Load Model
# --------------------------

model = joblib.load(
    "results/models/XGBoost.pkl"
)

print("Model Loaded")

# --------------------------
# SHAP
# --------------------------

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X)

os.makedirs(
    "results/figures",
    exist_ok=True
)

# --------------------------
# Summary Plot
# --------------------------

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
    dpi=300
)

plt.close()

# --------------------------
# Bar Plot
# --------------------------

plt.figure(figsize=(10,8))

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
    dpi=300
)

plt.close()

print("\nSHAP completed successfully.")

print("Saved:")
print("results/figures/shap_summary.png")
print("results/figures/shap_bar.png")