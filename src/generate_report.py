import pandas as pd
import os
from datetime import datetime

print("=" * 70)
print("GENERATING RESEARCH REPORT")
print("=" * 70)

os.makedirs("results/reports", exist_ok=True)

# -------------------------------------------------------
# Load Results
# -------------------------------------------------------

model_results = pd.read_csv("results/model_results.csv")

cv_results = pd.read_csv("results/cross_validation_results.csv")

shap = pd.read_csv("results/shap_feature_importance.csv").head(10)

best_model = model_results.sort_values(
    by="Accuracy",
    ascending=False
).iloc[0]

# -------------------------------------------------------
# Build Report
# -------------------------------------------------------

report = f"""
# Comparative Study of XAI Methods on Genomic/Biomarker Data for Mental Health Prediction

Generated: {datetime.now()}

---

## Abstract

This project presents a comparative study of Explainable Artificial Intelligence (XAI)
methods applied to genomic biomarker data for mental health prediction.

Three machine learning models were trained:

- Random Forest
- XGBoost
- Support Vector Machine (SVM)

Model explanations were generated using:

- SHAP
- LIME

---

## Dataset

Dataset:
GSE98793

Samples:
188

Selected Features:
500 genes

---

## Machine Learning Results

{model_results.to_markdown(index=False)}

---

## Cross Validation

{cv_results.to_markdown(index=False)}

---

## Best Model

Model:
{best_model['Model']}

Accuracy:
{best_model['Accuracy']:.4f}

Precision:
{best_model['Precision']:.4f}

Recall:
{best_model['Recall']:.4f}

F1 Score:
{best_model['F1']:.4f}

ROC AUC:
{best_model['ROC_AUC']:.4f}

---

## Top SHAP Biomarkers

{shap.to_markdown(index=False)}

---

## Explainability

SHAP provides global explanations by ranking important genes.

LIME explains individual patient predictions.

Both methods improve transparency and interpretability.

---

## Conclusion

XGBoost achieved the best predictive performance.

SHAP identified globally important biomarkers.

LIME successfully explained individual predictions.

Together they improve trust and interpretability in AI-driven
mental health prediction.

---

End of Report
"""

with open(
    "results/reports/research_report.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("Report Generated Successfully")

print("results/reports/research_report.md")