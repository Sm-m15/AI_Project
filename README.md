# Comparative Study of XAI Methods on Genomic/Biomarker Data for Mental Health Prediction

## Overview

This project presents a comparative study of Explainable Artificial Intelligence (XAI) methods for interpreting machine learning models trained on genomic biomarker data for mental health prediction.

The workflow includes data preprocessing, feature selection, machine learning model development, explainability analysis using SHAP and LIME, and comparison of explanation techniques.

---

## Objectives

- Predict mental health status using gene expression data.
- Compare multiple machine learning algorithms.
- Explain model predictions using SHAP and LIME.
- Identify important genomic biomarkers.
- Compare global and local explainability techniques.

---

## Dataset

**Dataset Name:** GSE98793

**Source:** NCBI Gene Expression Omnibus (GEO)

**Platform:** Affymetrix Human Genome U133 Plus 2.0 Array

### Dataset Summary

| Item | Value |
|------|------|
| Samples | 188 |
| Original Features | 20,056 Genes |
| Selected Features | 500 Genes |
| Classification | Mental Health Prediction |

---

## Project Workflow

```
Raw Dataset
      │
      ▼
Preprocessing
      │
      ▼
Feature Selection (ANOVA F-Test)
      │
      ▼
Machine Learning Models
      │
      ├── Random Forest
      ├── XGBoost
      └── Support Vector Machine
      │
      ▼
Model Evaluation
      │
      ▼
Explainability
      │
      ├── SHAP
      └── LIME
      │
      ▼
SHAP vs LIME Comparison
      │
      ▼
Research Report
```

---

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- SHAP
- LIME
- Matplotlib
- Joblib

---

## Repository Structure

```
AI_Project/

│

├── data/
│   └── GSE98793/

├── src/
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── explain_shap.py
│   ├── explain_lime.py
│   ├── compare_xai.py
│   └── generate_report.py

├── results/
│   ├── models/
│   ├── figures/
│   ├── reports/
│   ├── X_selected.npy
│   ├── y.npy
│   ├── model_results.csv
│   ├── selected_gene_names.csv
│   └── shap_feature_importance.csv

├── requirements.txt

└── README.md
```

---

## Machine Learning Models

The following models are trained and compared:

- Random Forest
- XGBoost
- Support Vector Machine (SVM)

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- 5-Fold Cross Validation

---

## Explainable AI

### SHAP

SHAP provides global explanations by measuring the contribution of each gene to the model prediction.

Generated outputs:

- SHAP Summary Plot
- SHAP Feature Importance Plot
- SHAP Feature Importance CSV

---

### LIME

LIME provides local explanations for individual patient predictions.

Generated outputs:

- HTML explanation files
- Feature importance CSV files
- Patient-level explanations

---

## Outputs

The project automatically generates:

- Processed dataset
- Selected genes
- Trained models
- Evaluation metrics
- ROC Curve
- Precision-Recall Curve
- Confusion Matrix
- SHAP plots
- LIME explanations
- SHAP vs LIME comparison
- Research report

---

## Future Improvements

- Deep Learning models
- Transformer-based genomic analysis
- Multi-class mental disorder prediction
- Multi-omics data integration
- Clinical decision support dashboard

---

## Author

**Shruti Mahajan**

Bachelor of Engineering

Artificial Intelligence & Machine Learning

---

## License

This project is developed for academic and research purposes.