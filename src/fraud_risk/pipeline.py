from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_risk.config import (
    RANDOM_STATE,
    SAMPLE_SIZE_DEFAULT,
    TARGET_COL,
    TEST_SIZE,
    THRESHOLDS_TO_TEST,
    ProjectPaths,
)
from fraud_risk.data import load_raw_data, stratified_sample_fraud_data
from fraud_risk.evaluation import build_threshold_strategy
from fraud_risk.features import FEATURE_COLUMNS, create_features
from fraud_risk.models import select_best_model, train_all_models
from fraud_risk.reporting import (
    build_fraud_by_type,
    build_fraud_monitoring_summary,
    build_overall_summary,
    save_eda_chart,
    save_monitoring_charts,
    save_precision_recall_chart,
)
from fraud_risk.risk_scoring import build_transaction_sample, score_transactions


def run_pipeline(
    sample_size: int | None = SAMPLE_SIZE_DEFAULT,
    project_root: Path | None = None,
    data_path: Path | None = None,
) -> dict:
    paths = ProjectPaths.from_root(project_root)
    if data_path is not None:
        paths = ProjectPaths(
            root=paths.root,
            data_path=Path(data_path),
            output_dir=paths.output_dir,
            table_dir=paths.table_dir,
            chart_dir=paths.chart_dir,
        )

    if not paths.data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {paths.data_path}")

    df_raw = load_raw_data(paths.data_path)
    df = stratified_sample_fraud_data(
        df_raw,
        sample_size=sample_size,
        target_col=TARGET_COL,
        random_state=RANDOM_STATE,
    )
    df_model = create_features(df)

    X = df_model[FEATURE_COLUMNS]
    y = df_model[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    overall_summary = build_overall_summary(df)
    overall_summary.to_csv(paths.table_dir / "overall_fraud_summary.csv", index=False)

    fraud_by_type = build_fraud_by_type(df)
    fraud_by_type.to_csv(paths.table_dir / "fraud_by_transaction_type.csv", index=False)
    save_eda_chart(fraud_by_type, paths)

    model_results = train_all_models(X_train, y_train, X_test, y_test, random_state=RANDOM_STATE)
    model_performance = pd.DataFrame([result.metrics for result in model_results]).sort_values(
        "pr_auc", ascending=False
    )
    model_performance.to_csv(paths.table_dir / "model_performance_summary.csv", index=False)

    best = select_best_model(model_results)
    save_precision_recall_chart(y_test, best.probabilities, best.name, paths)

    threshold_strategy = build_threshold_strategy(
        best.name,
        y_test,
        best.probabilities,
        THRESHOLDS_TO_TEST,
    )
    threshold_strategy.to_csv(paths.table_dir / "threshold_strategy_summary.csv", index=False)

    scored_transactions = score_transactions(X_test, y_test, best.probabilities)
    transaction_sample = build_transaction_sample(scored_transactions)
    transaction_sample.to_csv(paths.table_dir / "transaction_risk_scores_sample.csv", index=False)

    monitoring_summary = build_fraud_monitoring_summary(scored_transactions)
    monitoring_summary.to_csv(paths.table_dir / "fraud_monitoring_summary.csv", index=False)
    save_monitoring_charts(monitoring_summary, paths)

    return {
        "paths": paths,
        "sample_rows": len(df),
        "best_model": best.name,
        "model_performance": model_performance,
        "threshold_strategy": threshold_strategy,
        "monitoring_summary": monitoring_summary,
    }
