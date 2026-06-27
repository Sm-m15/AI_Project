import numpy as np
import joblib
import os

from lime.lime_tabular import LimeTabularExplainer

print("=" * 60)
print("LIME EXPLAINABILITY")
print("=" * 60)

# -----------------------
# Load Data
# -----------------------

X = np.load("results/X_selected.npy")
y = np.load("results/y.npy")

print("Dataset Loaded:", X.shape)

# -----------------------
# Load Best Model
# -----------------------

model = joblib.load("results/models/XGBoost.pkl")

print("Model Loaded")

# -----------------------
# Create Explainer
# -----------------------

explainer = LimeTabularExplainer(
    training_data=X,
    feature_names=[f"Gene_{i}" for i in range(X.shape[1])],
    class_names=["Control", "Patient"],
    mode="classification"
)

# -----------------------
# Explain One Sample
# -----------------------

sample_index = 0

explanation = explainer.explain_instance(
    X[sample_index],
    model.predict_proba,
    num_features=10
)

os.makedirs("results/figures", exist_ok=True)

explanation.save_to_file(
    "results/figures/lime_explanation.html"
)

print("\nLIME explanation saved!")

print("results/figures/lime_explanation.html")