# Customer Churn Prediction

A compact machine-learning application that estimates customer churn risk from tabular customer data and explains the strongest model signals.

The repository includes a deterministic synthetic demo dataset generator so the complete workflow runs immediately. Synthetic results are explicitly labelled and must not be interpreted as real-world business performance.

## Features

- Load the included generated demo data or upload a customer CSV.
- Preprocess numeric and categorical columns with a leakage-safe scikit-learn pipeline.
- Train a class-balanced logistic-regression baseline.
- Evaluate with precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Inspect the strongest positive and negative model coefficients.
- Explore the workflow in a local Streamlit dashboard.

## Technology

Python · pandas · NumPy · scikit-learn · Streamlit · pytest

## Run locally

```bash
git clone https://github.com/User0Dmj/customer-churn-prediction.git
cd customer-churn-prediction

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.

## Use your own dataset

Upload a CSV with a binary churn target column named `Churn` (or choose another target column in the interface). Accepted target values include:

- Yes / No
- True / False
- 1 / 0
- Churned / Stayed

Identifier columns such as `customerID` are excluded from model features. Numeric and categorical predictors are inferred from the remaining columns.

## Methodology

1. Select the target and remove rows with missing labels.
2. Exclude customer identifiers to avoid learning from arbitrary IDs.
3. Split into train and test subsets with stratification.
4. Impute missing numeric values with the training median and scale numeric features.
5. Impute categorical values with the training mode and one-hot encode them.
6. Fit a class-balanced logistic-regression classifier.
7. Evaluate only on the held-out test partition.

The preprocessing operations are part of a scikit-learn Pipeline, which prevents statistics from the test split being used during training.

## Metrics

The dashboard reports:

- **Precision:** among customers predicted to churn, the fraction who churned.
- **Recall:** among customers who churned, the fraction identified by the model.
- **F1-score:** harmonic mean of precision and recall.
- **ROC-AUC:** ranking quality across classification thresholds.
- **Confusion matrix:** counts of true/false positives and negatives.

The coefficient view is a model-level explanation for the linear baseline. It is not a causal explanation and should not be interpreted as proof that a feature causes churn.

## Synthetic demo data

The default dataset is generated deterministically in code from plausible customer attributes and a simulated churn probability. It exists to demonstrate the full application without downloading private or licensed data. Its metrics measure recovery of the synthetic generator's patterns, not performance on actual customers.

For a meaningful business assessment, use a properly licensed real dataset, document the data source, check for leakage, and evaluate on a representative holdout or time-based test set.

## Tests

```bash
pytest
```

## Limitations

- Logistic regression is a transparent baseline, not necessarily the best model for every dataset.
- Churn definitions and feature availability differ between industries.
- Class probabilities may require calibration before operational use.
- The demo generator is synthetic.
- No production decisioning, CRM integration, or automated customer outreach is included.

## Project status

**Implemented:** data generation, CSV upload, preprocessing pipeline, model training, holdout metrics, coefficient inspection, Streamlit dashboard, and automated tests.

**Not implemented:** production deployment, experiment tracking, model registry, probability calibration, and time-dependent validation.

Maintained by [Djelti Ilyes](https://github.com/User0Dmj).
