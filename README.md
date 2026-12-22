# SWYNEX-Train-and-evaluate-baseline-models
SWYNEX Data Science Internship Task 03: Simulated customer churn baseline modeling using a split-before-preprocessing workflow. Compares a Majority Baseline against Logistic Regression with validation tests (T01–T03), metrics, and documented limitations.

# SWYNEX Task 03 — Train and Evaluate Baseline Models (Synthetic)

## Overview
Simulated customer churn baseline modeling using `practice-data.csv` (synthetic/fictional data).
- **Split-before-preprocessing**: `train_test_split` (80/20 stratified, `random_state=42`) is performed prior to fitting imputers, scalers, or encoders.
- **Data hygiene**: 160 complete rows (128 train / 32 test), 6 fields; `customer_id` excluded from features and preserved as text.

## Deliverables
- `task_03_baseline_models.ipynb` — Reproducible modeling notebook
- `metrics.json` — Baseline and Logistic Regression evaluation metrics
- `validation_results.csv` — T01–T03 validation log (normal, missing/empty, constraint violation)
- `baseline_comparison.png` — Metric comparison and confusion matrix

## Assumptions & Limitations
- Synthetic/fictional inputs only; no PII or credentials.
- Small sample size (160 rows) leads to wide variance on test metrics.
- `DummyClassifier(most_frequent)` yields 0 precision/recall/F1 on the minority churn class.
- Logistic Regression at the default 0.5 threshold underperforms the majority baseline on accuracy (0.7812 vs. 0.8125) and has ROC-AUC = 0.3846.

<img width="1600" height="632" alt="baseline_comparison" src="https://github.com/user-attachments/assets/56f185a9-5b7e-49b5-b52c-02956909ea1d" />
