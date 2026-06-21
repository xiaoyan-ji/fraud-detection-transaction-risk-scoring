import pandas as pd

from fraud_risk.config import LOW_RISK_CUTOFF, SELECTED_THRESHOLD

HIGH_RISK_CUTOFF = SELECTED_THRESHOLD * 100

TRANSACTION_OUTPUT_COLS = [
    "transaction_index",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "actual_isFraud",
    "fraud_probability",
    "risk_score",
    "predicted_isFraud_at_0_70",
    "risk_bucket",
    "recommended_action",
]


def assign_risk_bucket(score: float) -> str:
    if score >= HIGH_RISK_CUTOFF:
        return "High"
    if score >= LOW_RISK_CUTOFF:
        return "Medium"
    return "Low"


def assign_action(bucket: str) -> str:
    if bucket == "High":
        return "Block / Review"
    if bucket == "Medium":
        return "Manual Review"
    return "Approve"


def score_transactions(
    X_test: pd.DataFrame,
    y_test,
    fraud_proba,
    threshold: float = SELECTED_THRESHOLD,
) -> pd.DataFrame:
    scored = X_test.copy()
    scored["actual_isFraud"] = y_test.values
    scored["fraud_probability"] = fraud_proba
    scored["risk_score"] = scored["fraud_probability"] * 100
    scored["predicted_isFraud_at_0_70"] = (
        scored["fraud_probability"] >= threshold
    ).astype(int)
    scored["risk_bucket"] = scored["risk_score"].apply(assign_risk_bucket)
    scored["recommended_action"] = scored["risk_bucket"].apply(assign_action)
    return scored.reset_index().rename(columns={"index": "transaction_index"})


def build_transaction_sample(
    scored_transactions: pd.DataFrame,
    sample_size: int = 500,
) -> pd.DataFrame:
    return (
        scored_transactions[TRANSACTION_OUTPUT_COLS]
        .sort_values("risk_score", ascending=False)
        .head(sample_size)
    )
