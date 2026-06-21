from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_risk.evaluation import evaluate_predictions, get_fraud_proba
from fraud_risk.preprocessing import build_preprocessor


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    probabilities: pd.Series | None = None
    metrics: dict | None = None


def train_logistic_regression(X_train, y_train, random_state: int = 42) -> Pipeline:
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, random_state: int = 42) -> Pipeline:
    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=80,
                    max_depth=12,
                    min_samples_leaf=20,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, random_state: int = 42) -> Pipeline | None:
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / max(positive_count, 1)

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=random_state,
                    verbosity=0,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def train_all_models(X_train, y_train, X_test, y_test, random_state: int = 42) -> list[ModelResult]:
    trainers = [
        ("Logistic Regression", train_logistic_regression),
        ("Random Forest", train_random_forest),
    ]

    results: list[ModelResult] = []
    for name, trainer in trainers:
        pipeline = trainer(X_train, y_train, random_state=random_state)
        proba = get_fraud_proba(pipeline, X_test)
        metrics = evaluate_predictions(name, y_test, proba, threshold=0.5)
        results.append(ModelResult(name=name, pipeline=pipeline, probabilities=proba, metrics=metrics))

    xgb_pipeline = train_xgboost(X_train, y_train, random_state=random_state)
    if xgb_pipeline is not None:
        proba = get_fraud_proba(xgb_pipeline, X_test)
        metrics = evaluate_predictions("XGBoost", y_test, proba, threshold=0.5)
        results.append(ModelResult(name="XGBoost", pipeline=xgb_pipeline, probabilities=proba, metrics=metrics))

    return results


def select_best_model(results: list[ModelResult]) -> ModelResult:
    performance = pd.DataFrame([result.metrics for result in results]).sort_values(
        "pr_auc", ascending=False
    )
    best_name = performance.iloc[0]["model"]
    for result in results:
        if result.name == best_name:
            return result
    raise ValueError(f"Best model not found: {best_name}")
