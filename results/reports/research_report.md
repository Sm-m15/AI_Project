
# Comparative Study of XAI Methods on Genomic/Biomarker Data for Mental Health Prediction

Generated: 2026-06-27 12:09:04.343408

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

| Model         |   Accuracy |   Precision |   Recall |       F1 |   ROC_AUC |
|:--------------|-----------:|------------:|---------:|---------:|----------:|
| Random Forest |   0.736842 |    0.727273 |     0.96 | 0.827586 |  0.867692 |
| XGBoost       |   0.815789 |    0.821429 |     0.92 | 0.867925 |  0.790769 |
| SVM           |   0.657895 |    0.657895 |     1    | 0.793651 |  0.726154 |

---

## Cross Validation

| Model         |   CV Mean Accuracy |     CV Std |
|:--------------|-------------------:|-----------:|
| Random Forest |           0.718634 | 0.0665934  |
| XGBoost       |           0.675533 | 0.0257205  |
| SVM           |           0.665007 | 0.00871085 |

---

## Best Model

Model:
XGBoost

Accuracy:
0.8158

Precision:
0.8214

Recall:
0.9200

F1 Score:
0.8679

ROC AUC:
0.7908

---

## Top SHAP Biomarkers

| Gene_ID         |   Mean_SHAP |
|:----------------|------------:|
| ENSG00000156414 |    0.531642 |
| ENSG00000159166 |    0.42621  |
| ENSG00000179639 |    0.399349 |
| ENSG00000113088 |    0.388238 |
| ENSG00000188613 |    0.284713 |
| ENSG00000258441 |    0.275293 |
| ENSG00000118113 |    0.177577 |
| ENSG00000142528 |    0.174162 |
| ENSG00000144671 |    0.172438 |
| ENSG00000188822 |    0.156806 |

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
