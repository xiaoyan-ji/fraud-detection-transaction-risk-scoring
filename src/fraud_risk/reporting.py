import matplotlib.pyplot as plt
import pandas as pd

from fraud_risk.config import ProjectPaths
from fraud_risk.risk_scoring import assign_action


def build_overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    total_txn = len(df)
    fraud_txn = int(df["isFraud"].sum())
    return pd.DataFrame(
        {
            "metric": [
                "total_transactions",
                "fraud_transactions",
                "fraud_rate",
                "total_amount",
                "fraud_amount",
            ],
            "value": [
                total_txn,
                fraud_txn,
                fraud_txn / total_txn,
                df["amount"].sum(),
                df.loc[df["isFraud"] == 1, "amount"].sum(),
            ],
        }
    )


def build_fraud_by_type(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("type")
        .agg(
            transaction_count=("isFraud", "size"),
            fraud_count=("isFraud", "sum"),
            total_amount=("amount", "sum"),
            avg_amount=("amount", "mean"),
        )
        .reset_index()
    )
    summary["fraud_rate"] = summary["fraud_count"] / summary["transaction_count"]
    return summary.sort_values("fraud_rate", ascending=False)


def build_fraud_monitoring_summary(scored_transactions: pd.DataFrame) -> pd.DataFrame:
    summary = (
        scored_transactions.groupby("risk_bucket")
        .agg(
            transaction_count=("actual_isFraud", "size"),
            fraud_count=("actual_isFraud", "sum"),
            total_amount=("amount", "sum"),
            avg_risk_score=("risk_score", "mean"),
        )
        .reset_index()
    )
    summary["fraud_rate"] = summary["fraud_count"] / summary["transaction_count"]
    summary["recommended_action"] = summary["risk_bucket"].apply(assign_action)

    bucket_order = {"High": 1, "Medium": 2, "Low": 3}
    summary["bucket_order"] = summary["risk_bucket"].map(bucket_order)
    return summary.sort_values("bucket_order").drop(columns="bucket_order")


def save_eda_chart(fraud_by_type: pd.DataFrame, paths: ProjectPaths) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(fraud_by_type["type"], fraud_by_type["fraud_rate"])
    plt.title("Fraud Rate by Transaction Type")
    plt.xlabel("Transaction Type")
    plt.ylabel("Fraud Rate")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(paths.chart_dir / "fraud_rate_by_type.png", dpi=150)
    plt.close()


def save_precision_recall_chart(y_test, fraud_proba, model_name: str, paths: ProjectPaths) -> None:
    from sklearn.metrics import precision_recall_curve

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, fraud_proba)
    plt.figure(figsize=(7, 5))
    plt.plot(recall_curve, precision_curve)
    plt.title(f"Precision-Recall Curve: {model_name}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(paths.chart_dir / "precision_recall_curve.png", dpi=150)
    plt.close()


def save_monitoring_charts(monitoring_summary: pd.DataFrame, paths: ProjectPaths) -> None:
    plt.figure(figsize=(7, 5))
    plt.bar(monitoring_summary["risk_bucket"], monitoring_summary["transaction_count"])
    plt.title("Transaction Count by Risk Bucket")
    plt.xlabel("Risk Bucket")
    plt.ylabel("Transaction Count")
    plt.tight_layout()
    plt.savefig(paths.chart_dir / "risk_bucket_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.bar(monitoring_summary["risk_bucket"], monitoring_summary["fraud_rate"])
    plt.title("Fraud Rate by Risk Bucket")
    plt.xlabel("Risk Bucket")
    plt.ylabel("Fraud Rate")
    plt.tight_layout()
    plt.savefig(paths.chart_dir / "fraud_rate_by_risk_bucket.png", dpi=150)
    plt.close()
