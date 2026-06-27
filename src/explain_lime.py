import os
import joblib
import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer

print("=" * 70)
print("LIME EXPLAINABILITY")
print("=" * 70)

# -------------------------------------------------------
# Load Data
# -------------------------------------------------------

X = np.load("results/X_selected.npy")
y = np.load("results/y.npy")

gene_names = pd.read_csv(
    "results/selected_gene_names.csv"
)["Gene_ID"].tolist()

print("Dataset:", X.shape)

# -------------------------------------------------------
# Load Model
# -------------------------------------------------------

model = joblib.load(
    "results/models/xgboost.pkl"
)

print("Model Loaded")

# -------------------------------------------------------
# LIME Explainer
# -------------------------------------------------------

explainer = LimeTabularExplainer(

    training_data=X,

    feature_names=gene_names,

    class_names=["Control", "Patient"],

    mode="classification",

    discretize_continuous=True

)

os.makedirs("results/figures/lime", exist_ok=True)

# -------------------------------------------------------
# Explain Multiple Patients
# -------------------------------------------------------

sample_indices = [0, 25, 50, 75, 100]

for idx in sample_indices:

    print(f"\nExplaining Sample {idx}")

    explanation = explainer.explain_instance(

        X[idx],

        model.predict_proba,

        num_features=15

    )

    # -------------------------
    # Save HTML
    # -------------------------

    explanation.save_to_file(

        f"results/figures/lime/lime_sample_{idx}.html"

    )

    # -------------------------
    # Save CSV
    # -------------------------

    weights = explanation.as_list()

    df = pd.DataFrame(

        weights,

        columns=[

            "Gene",

            "Weight"

        ]

    )

    df.to_csv(

        f"results/figures/lime/lime_sample_{idx}.csv",

        index=False

    )

print("\nLIME Finished Successfully")

print("\nFiles saved in")

print("results/figures/lime/")