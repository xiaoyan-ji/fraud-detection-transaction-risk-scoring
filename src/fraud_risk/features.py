import pandas as pd

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_change",
    "orig_amount_diff",
    "amount_to_oldbalance_org",
    "dest_balance_change",
    "dest_amount_diff",
    "amount_to_oldbalance_dest",
    "orig_had_zero_balance",
    "orig_balance_mismatch_flag",
    "zero_balance_after_txn",
    "high_amount_to_balance_flag",
    "dest_had_zero_balance",
    "dest_balance_mismatch_flag",
    "is_transfer_or_cashout",
]

CATEGORICAL_FEATURES = [
    "type",
    "orig_prefix",
    "dest_prefix",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    data = dataframe.copy()
    eps = 1e-6

    data["orig_balance_change"] = data["oldbalanceOrg"] - data["newbalanceOrig"]
    data["orig_amount_diff"] = data["orig_balance_change"] - data["amount"]
    data["amount_to_oldbalance_org"] = data["amount"] / (data["oldbalanceOrg"] + eps)
    data["orig_had_zero_balance"] = (data["oldbalanceOrg"] == 0).astype(int)
    data["orig_balance_mismatch_flag"] = (data["orig_amount_diff"].abs() > 1).astype(int)
    data["zero_balance_after_txn"] = (data["newbalanceOrig"] == 0).astype(int)
    data["high_amount_to_balance_flag"] = (
        data["amount_to_oldbalance_org"] >= 0.9
    ).astype(int)

    data["dest_balance_change"] = data["newbalanceDest"] - data["oldbalanceDest"]
    data["dest_amount_diff"] = data["dest_balance_change"] - data["amount"]
    data["amount_to_oldbalance_dest"] = data["amount"] / (data["oldbalanceDest"] + eps)
    data["dest_had_zero_balance"] = (data["oldbalanceDest"] == 0).astype(int)
    data["dest_balance_mismatch_flag"] = (data["dest_amount_diff"].abs() > 1).astype(int)

    data["is_transfer_or_cashout"] = data["type"].isin(["TRANSFER", "CASH_OUT"]).astype(int)
    data["orig_prefix"] = data["nameOrig"].str[0]
    data["dest_prefix"] = data["nameDest"].str[0]

    return data
