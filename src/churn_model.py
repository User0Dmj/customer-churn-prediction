"""Small, reproducible customer churn modelling workflow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ChurnEvaluation:
    """Trained model and holdout evaluation outputs."""

    model: Pipeline
    metrics: dict[str, float]
    confusion: np.ndarray
    feature_importance: pd.DataFrame
    test_rows: int


def make_demo_data(
    n_rows: int = 1200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create reproducible synthetic records for demonstrating the workflow.

    The labels are simulated and are not a substitute for real customer data.
    """
    if n_rows < 40:
        raise ValueError("n_rows must be at least 40.")

    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n_rows)
    monthly = rng.uniform(22, 125, size=n_rows).round(2)
    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.58, 0.25, 0.17],
    )
    internet = rng.choice(
        ["Fiber", "DSL", "No internet"],
        size=n_rows,
        p=[0.48, 0.38, 0.14],
    )
    payment = rng.choice(
        ["Electronic check", "Card", "Bank transfer", "Mailed check"],
        size=n_rows,
    )
    support_tickets = rng.poisson(1.2, size=n_rows)
    paperless = rng.choice(["Yes", "No"], size=n_rows, p=[0.72, 0.28])
    total = (tenure * monthly + rng.normal(0, 35, size=n_rows)).clip(min=0)

    contract_risk = np.select(
        [contracts == "Month-to-month", contracts == "One year"],
        [1.0, -0.55],
        default=-1.05,
    )
    log_odds = (
        -0.85
        + contract_risk
        - 0.035 * tenure
        + 0.018 * (monthly - 70)
        + 0.28 * support_tickets
        + 0.22 * (internet == "Fiber")
        + 0.20 * (payment == "Electronic check")
        + 0.12 * (paperless == "Yes")
    )
    probability = 1 / (1 + np.exp(-log_odds))
    churn = rng.binomial(1, probability, size=n_rows)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total.round(2),
            "contract": contracts,
            "internet_service": internet,
            "payment_method": payment,
            "support_tickets": support_tickets,
            "paperless_billing": paperless,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )


def encode_target(target: pd.Series) -> pd.Series:
    """Normalize common binary churn labels into 0 and 1."""
    values = target.astype(str).str.strip().str.lower()
    mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
        "churned": 1,
        "stayed": 0,
        "left": 1,
        "retained": 0,
    }
    encoded = values.map(mapping)
    if encoded.isna().any():
        unknown = sorted(values[encoded.isna()].unique().tolist())
        raise ValueError(
            "Target must contain binary churn labels "
            "(Yes/No, True/False, 1/0, Churned/Stayed). "
            f"Unsupported values: {unknown[:8]}"
        )
    return encoded.astype(int)


def train_evaluate(
    frame: pd.DataFrame,
    target_column: str = "Churn",
    test_size: float = 0.25,
    random_state: int = 42,
) -> ChurnEvaluation:
    """Fit a preprocessing + logistic-regression pipeline and evaluate holdout data."""
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4.")

    data = frame.copy()
    data = data.dropna(subset=[target_column])
    y = encode_target(data[target_column])

    excluded = {
        target_column,
        "customerID",
        "customerId",
        "customer_id",
        "CustomerID",
        "id",
        "ID",
    }
    feature_frame = data.drop(
        columns=[column for column in excluded if column in data.columns]
    )
    if feature_frame.empty:
        raise ValueError("No predictor columns remain after excluding identifiers.")

    # Some common telecom CSVs store TotalCharges as text despite containing numbers.
    for column in feature_frame.columns:
        if column.lower().replace("_", "").replace(" ", "") in {
            "totalcharges",
            "monthlycharges",
            "tenuremonths",
        }:
            feature_frame[column] = pd.to_numeric(
                feature_frame[column], errors="coerce"
            )

    numeric_columns = feature_frame.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in feature_frame.columns if column not in numeric_columns
    ]

    if not numeric_columns and not categorical_columns:
        raise ValueError("No usable predictor columns were found.")

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1500,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    class_counts = y.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError("The target must contain at least two examples of each class.")

    x_train, x_test, y_train, y_test = train_test_split(
        feature_frame,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    classifier = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = classifier.coef_[0]
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    ).sort_values("absolute_coefficient", ascending=False, ignore_index=True)

    return ChurnEvaluation(
        model=model,
        metrics=metrics,
        confusion=confusion_matrix(y_test, predictions, labels=[0, 1]),
        feature_importance=importance,
        test_rows=len(y_test),
    )
