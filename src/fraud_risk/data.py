import pandas as pd


def load_raw_data(data_path) -> pd.DataFrame:
    return pd.read_csv(data_path)


def stratified_sample_fraud_data(
    df: pd.DataFrame,
    sample_size: int | None = 300_000,
    target_col: str = "isFraud",
    random_state: int = 42,
) -> pd.DataFrame:
    if sample_size is None or sample_size >= len(df):
        return df.copy()

    fraud_df = df[df[target_col] == 1]
    nonfraud_df = df[df[target_col] == 0]

    nonfraud_n = max(sample_size - len(fraud_df), int(sample_size * 0.8))
    nonfraud_n = min(nonfraud_n, len(nonfraud_df))

    sampled_df = pd.concat(
        [
            fraud_df,
            nonfraud_df.sample(n=nonfraud_n, random_state=random_state),
        ],
        axis=0,
    )
    return sampled_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
