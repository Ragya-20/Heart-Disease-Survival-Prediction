# Heart Failure Survival Prediction

A machine learning project predicting risk of death from heart failure using clinical records, with model comparison, hyperparameter tuning, and SHAP-based explainability.

![ROC Curve](images/roc_curve.png)

## Overview

Heart failure is a leading cause of death worldwide. This project uses the **[Heart Failure Clinical Records dataset](https://doi.org/10.1186/s12911-020-1023-5)** (299 patients, 13 clinical features) to build and evaluate models that predict whether a patient will experience a death event during the follow-up period, based on clinical measurements taken at intake.

**Result:** a tuned Random Forest classifier achieves **83.3% accuracy** and **0.905 ROC-AUC** on held-out test data.

## Dataset

- **Source:** Heart failure clinical records (Chicco & Jurman, 2020), 299 patients, single-center retrospective cohort.
- **Target:** `DEATH_EVENT` (1 = death during follow-up, 0 = survived) — moderately imbalanced (~68% survived / ~32% died).
- **Features:** age, sex, smoking, diabetes, anaemia, high blood pressure, ejection fraction, serum creatinine, serum sodium, platelets, creatinine phosphokinase, and follow-up `time`.

## Methodology

1. **EDA** — checked for missing values/duplicates (none found), examined the target distribution, and used boxplots + IQR to identify outliers.
2. **Feature engineering** — `creatinine_phosphokinase`, `platelets`, and `serum_creatinine` were heavily right-skewed (skew up to 4.46); applied `log1p` transforms, which reduced skew substantially (e.g. CPK: 4.46 → 0.42).
3. **Preprocessing** — 80/20 stratified train/test split; `StandardScaler` fit on training data only and applied to continuous features (binary flags left untouched).
4. **Model comparison** — trained and compared 5 classifiers (Logistic Regression, Decision Tree, Random Forest, KNN, SVM) on Accuracy, Precision, Recall, F1, and ROC-AUC.
5. **Hyperparameter tuning** — 5-fold `GridSearchCV` on Random Forest, optimizing ROC-AUC.
6. **Explainability** — SHAP `TreeExplainer` for global feature impact (beeswarm/bar plots) and individual-prediction explanations (waterfall, force plot).

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.817 | 0.750 | 0.632 | 0.686 | **0.899** |
| SVM | 0.783 | 0.714 | 0.526 | 0.606 | 0.886 |
| Logistic Regression | 0.817 | 0.833 | 0.526 | 0.645 | 0.860 |
| KNN | 0.800 | 0.889 | 0.421 | 0.571 | 0.854 |
| Decision Tree | 0.750 | 0.611 | 0.579 | 0.595 | 0.704 |

Random Forest was selected as the best model — it ties for the best accuracy but has the clearly best ROC-AUC, the more informative metric given the class imbalance. After `GridSearchCV` tuning (5-fold CV, scoring on ROC-AUC), the tuned model reaches:

| Metric | Score |
|---|---|
| Accuracy | 0.833 |
| ROC-AUC | 0.905 |
| Precision | 0.800 |
| Recall | 0.632 |
| F1 | 0.706 |

![Confusion Matrix](images/confusion_matrix.png)

### Feature Importance

![Feature Importance](images/feature_importance.png)

`time` (length of the follow-up period) is the dominant predictor, followed by `serum_creatinine_log` and `ejection_fraction`. This matches the correlation heatmap from the EDA stage and has a plausible clinical reading: elevated creatinine signals kidney/heart strain, and a low ejection fraction signals a weaker heart pump.

### Model Explainability (SHAP)

![SHAP Summary](images/shap_summary.png)

The SHAP beeswarm plot confirms the feature ranking and adds direction: low `time` and high `serum_creatinine_log` push predictions toward death, while high `ejection_fraction` pushes toward survival — consistent with clinical expectations.

## Limitations

- **`time` leakage risk:** `time` is the strongest feature by a wide margin, but it reflects the study's follow-up length, not a measurement available at intake for a new patient — patients who died necessarily have a shorter recorded follow-up. Results should be read as "shorter recorded follow-up correlates strongly with death in this dataset," not as a deployable early-warning signal on its own. A useful next step is retraining without `time` to see how performance and feature ranking shift.
- **Small, single-source dataset:** 299 patients from one study/institution; results may not generalize, and the 60-patient test set means metrics carry meaningful uncertainty.
- **No external validation:** the model hasn't been tested against an independent cohort or in a live clinical workflow.
- **Not a clinical tool:** built for educational/portfolio purposes; not validated for real medical decision-making.

## Project Structure

```
├── Heart_Failure_Prediction.ipynb   # Full analysis notebook
├── data.csv                         # Dataset (heart failure clinical records)
├── images/                          # Saved plots for this README
├── models/
│   ├── best_random_forest.pkl       # Trained model
│   ├── scaler.pkl                   # Fitted StandardScaler
│   └── feature_importance.csv
└── README.md
```

## Running This Project

```bash
pip install numpy pandas matplotlib seaborn scikit-learn shap joblib
jupyter notebook Heart_Failure_Prediction.ipynb
```

## Tech Stack

Python · pandas · scikit-learn · SHAP · seaborn/matplotlib

## Possible Extensions

- Retrain excluding `time` and compare performance/feature ranking.
- Add probability calibration analysis.
- Use repeated stratified k-fold CV for more robust performance estimates.
- Build a small Streamlit/Gradio demo around the saved model.

## Reference

Chicco, D., Jurman, G. *Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone.* BMC Medical Informatics and Decision Making 20, 16 (2020).
