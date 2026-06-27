import os
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("SHAP vs LIME COMPARISON")
print("=" * 70)

# ----------------------------------------------------
# Create folders
# ----------------------------------------------------

os.makedirs("results/reports", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# ----------------------------------------------------
# Load SHAP
# ----------------------------------------------------

shap = pd.read_csv(
    "results/shap_feature_importance.csv"
)

shap = shap.head(15)

shap.rename(
    columns={
        "Gene_ID":"Gene",
        "Mean_SHAP":"SHAP Importance"
    },
    inplace=True
)

# ----------------------------------------------------
# Load LIME
# ----------------------------------------------------

lime = pd.read_csv(
    "results/figures/lime/lime_sample_0.csv"
)

lime.columns=["Gene","LIME Weight"]

lime["LIME Weight"]=lime["LIME Weight"].abs()

# ----------------------------------------------------
# Merge
# ----------------------------------------------------

comparison = pd.merge(
    shap,
    lime,
    on="Gene",
    how="outer"
)

comparison.fillna(0,inplace=True)

comparison.to_csv(
    "results/reports/shap_vs_lime.csv",
    index=False
)

print(comparison)

# ----------------------------------------------------
# Plot
# ----------------------------------------------------

plt.figure(figsize=(12,6))

x=range(len(comparison))

plt.bar(
    [i-0.2 for i in x],
    comparison["SHAP Importance"],
    width=0.4,
    label="SHAP"
)

plt.bar(
    [i+0.2 for i in x],
    comparison["LIME Weight"],
    width=0.4,
    label="LIME"
)

plt.xticks(
    x,
    comparison["Gene"],
    rotation=90,
    fontsize=7
)

plt.ylabel("Importance")

plt.title("SHAP vs LIME Feature Importance")

plt.legend()

plt.tight_layout()

plt.savefig(
    "results/figures/shap_vs_lime.png",
    dpi=300
)

plt.close()

# ----------------------------------------------------
# Statistics
# ----------------------------------------------------

common = set(shap["Gene"]).intersection(
    set(lime["Gene"])
)

summary = f"""
==================================================
SHAP vs LIME COMPARISON
==================================================

Top SHAP Features : {len(shap)}

Top LIME Features : {len(lime)}

Common Features : {len(common)}

Agreement Percentage :
{(len(common)/len(shap))*100:.2f} %

Interpretation

SHAP provides global feature importance.

LIME provides local feature importance.

Genes appearing in both methods
are considered highly reliable biomarkers.
"""

with open(
    "results/reports/xai_summary.txt",
    "w"
) as f:
    f.write(summary)

print(summary)

print("\nSaved Files")

print("results/reports/shap_vs_lime.csv")
print("results/reports/xai_summary.txt")
print("results/figures/shap_vs_lime.png")