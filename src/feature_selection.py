import pandas as pd
import numpy as np
import os

from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif

print("=" * 70)
print("FEATURE SELECTION")
print("=" * 70)

# ------------------------------------------------
# Load processed dataset
# ------------------------------------------------

df = pd.read_csv("results/processed_dataset.csv")

print("Dataset Shape:", df.shape)

# ------------------------------------------------
# -----------------------------
# SAFE FEATURE NAME HANDLING
# -----------------------------

df = pd.read_csv("results/processed_dataset.csv")

y = df["target"]

# Remove metadata + target
remove_columns = [
    "target",
    "refinebio_accession_code"
]

metadata_cols = [c for c in df.columns if c.startswith("characteristics_")]
remove_columns.extend(metadata_cols)
remove_columns = [c for c in remove_columns if c in df.columns]

X_df = df.drop(columns=remove_columns)
X_df = X_df.select_dtypes(include=np.number)

# IMPORTANT: get feature names directly from processed dataset
feature_names = X_df.columns.to_numpy()

print("Feature matrix shape:", X_df.shape)
print("Feature names count:", len(feature_names))

# Variance filter
variance = VarianceThreshold(threshold=0.01)
X_var = variance.fit_transform(X_df)

feature_names_var = feature_names[variance.get_support()]

print("After variance:", X_var.shape)

# SelectKBest
k = min(500, X_var.shape[1])

selector = SelectKBest(f_classif, k=k)
X_selected = selector.fit_transform(X_var, y)

selected_features = feature_names_var[selector.get_support()]

print("Final shape:", X_selected.shape)
print("Selected genes:", len(selected_features))
# ------------------------------------------------
# Save Outputs
# ------------------------------------------------

os.makedirs("results", exist_ok=True)

# Save selected feature matrix
np.save(
    "results/X_selected.npy",
    X_selected
)

# Save target labels
np.save(
    "results/y.npy",
    y.values
)

# Save selected gene names
pd.DataFrame({
    "Gene_ID": selected_features
}).to_csv(
    "results/selected_gene_names.csv",
    index=False
)

# Save feature scores
scores = selector.scores_[selector.get_support()]

pd.DataFrame({
    "Gene_ID": selected_features,
    "ANOVA_F_Score": scores
}).sort_values(
    by="ANOVA_F_Score",
    ascending=False
).to_csv(
    "results/selected_gene_scores.csv",
    index=False
)

print("\nSaved Successfully!")

print("results/X_selected.npy")
print("results/y.npy")
print("results/selected_gene_names.csv")
print("results/selected_gene_scores.csv")