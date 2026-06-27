import pandas as pd
import numpy as np
import os

print("=" * 70)
print("PREPROCESSING GSE98793 DATASET")
print("=" * 70)

# -----------------------------
# File Paths
# -----------------------------
expression_file = "data/GSE98793/GSE98793.tsv"
metadata_file = "data/GSE98793/metadata_GSE98793.tsv"

# -----------------------------
# Load Data
# -----------------------------
print("\nLoading Gene Expression Data...")
expression = pd.read_csv(expression_file, sep="\t")

print("Loading Metadata...")
metadata = pd.read_csv(metadata_file, sep="\t")

print(f"Expression Shape : {expression.shape}")
print(f"Metadata Shape   : {metadata.shape}")

# -----------------------------
# First column contains Gene IDs
# -----------------------------
gene_column = expression.columns[0]

print("\nGene Column:", gene_column)

# Set Gene column as index
expression = expression.set_index(gene_column)

# -----------------------------
# Transpose
# -----------------------------
print("\nTransposing Expression Matrix...")

expression = expression.transpose()

print("New Shape:", expression.shape)

# Sample IDs become a column
expression.reset_index(inplace=True)
expression.rename(columns={"index": "refinebio_accession_code"}, inplace=True)

print("\nFirst 5 Samples")
print(expression.iloc[:5, :5])

# -----------------------------
# Merge Metadata
# -----------------------------
print("\nMerging Metadata...")

merged = pd.merge(
    metadata,
    expression,
    on="refinebio_accession_code"
)

print("Merged Shape:", merged.shape)

# -----------------------------
# Create Target Label
# -----------------------------
print("\nCreating Target Labels...")

target_column = "characteristics_ch1_subject group"

print("Unique Classes:")
print(merged[target_column].unique())

# Healthy Control = 0
# Everything Else = 1

merged["target"] = merged[target_column].apply(
    lambda x: 0 if "control" in str(x).lower() else 1
)

print("\nTarget Distribution")

print(merged["target"].value_counts())

# -----------------------------
# Missing Values
# -----------------------------
print("\nChecking Missing Values...")

missing = merged.isnull().sum().sum()

print("Missing Values:", missing)

# Fill missing numeric values
merged = merged.fillna(0)

# -----------------------------
# Save Processed Dataset
# -----------------------------
os.makedirs("results", exist_ok=True)

output_file = "results/processed_dataset.csv"

merged.to_csv(output_file, index=False)

print("\nSaved to:")
print(output_file)

print("\nPREPROCESSING COMPLETE!")