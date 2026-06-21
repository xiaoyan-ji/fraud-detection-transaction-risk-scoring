# Payment Fraud Detection & Transaction Risk Scoring

End-to-end fraud analytics project built on the [PaySim Mobile Money Fraud Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1). The workflow covers EDA, feature engineering, model comparison, threshold tuning, transaction-level risk scoring, and monitoring summaries.

## Highlights

- **3 models compared:** Logistic Regression, Random Forest, XGBoost
- **Imbalanced data handling:** stratified sampling, class weights, PR-AUC evaluation
- **Business-ready outputs:** risk buckets (Low / Medium / High), recommended actions, monitoring tables
- **Selected model:** Random Forest (best PR-AUC)
- **Operating threshold:** 0.70 (reduces false positives vs default 0.50)

## Results (300K sample run)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.998 | 0.996 | 0.996 | 0.996 |
| XGBoost | 0.998 | 0.996 | 0.996 | 0.996 |
| Logistic Regression | 0.996 | 0.979 | 0.996 | 0.987 |

**Threshold 0.70 (Random Forest):** 1 false positive, 8 false negatives, 2,045 true positives.

**Risk bucket separation:**

| Bucket | Fraud Rate | Action |
|---|---:|---|
| High | 99.95% | Block / Review |
| Medium | 11.11% | Manual Review |
| Low | 0.01% | Approve |

## Project Structure

```text
.
├── src/fraud_risk/                   # reusable Python package
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── risk_scoring.py
│   ├── reporting.py
│   └── pipeline.py
├── scripts/
│   └── run_pipeline.py               # CLI entry point
├── notebooks/
│   └── payment_fraud_detection_risk_scoring.ipynb
├── data/
│   └── raw/                          # download CSV here (not in repo)
├── outputs/
│   ├── tables/
│   └── charts/
├── requirements.txt
└── README.md
```

Run the notebook from the project root, or use `scripts/run_pipeline.py` to regenerate all outputs.

## Setup

1. Clone the repository.
2. Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and place the file at:

```text
data/raw/PS_20174392719_1491204439457_log.csv
```

The raw CSV (~471 MB) is excluded from GitHub via `.gitignore`.

## Run

### Option 1: Script (recommended)

From the project root:

```bash
python scripts/run_pipeline.py
```

Use the full dataset:

```bash
python scripts/run_pipeline.py --full
```

Custom sample size:

```bash
python scripts/run_pipeline.py --sample-size 100000
```

### Option 2: Notebook

```bash
jupyter notebook notebooks/payment_fraud_detection_risk_scoring.ipynb
```

Or execute headlessly:

```bash
jupyter nbconvert --to notebook --execute notebooks/payment_fraud_detection_risk_scoring.ipynb
```

By default, both paths use a 300K sample. In the notebook, set `SAMPLE_SIZE = None` for the full dataset (~6.36M rows).

## Source Modules

| Module | Responsibility |
|---|---|
| `data.py` | Load CSV, stratified sampling |
| `features.py` | Feature engineering |
| `preprocessing.py` | scikit-learn preprocessing pipeline |
| `models.py` | Train Logistic Regression, Random Forest, XGBoost |
| `evaluation.py` | Metrics and threshold comparison |
| `risk_scoring.py` | Risk score, buckets, recommended actions |
| `reporting.py` | Summary tables and charts |
| `pipeline.py` | End-to-end orchestration |

## Generated Outputs

### Tables

- `outputs/tables/overall_fraud_summary.csv`
- `outputs/tables/fraud_by_transaction_type.csv`
- `outputs/tables/model_performance_summary.csv`
- `outputs/tables/threshold_strategy_summary.csv`
- `outputs/tables/transaction_risk_scores_sample.csv`
- `outputs/tables/fraud_monitoring_summary.csv`

### Charts

- `outputs/charts/fraud_rate_by_type.png`
- `outputs/charts/precision_recall_curve.png`
- `outputs/charts/risk_bucket_distribution.png`
- `outputs/charts/fraud_rate_by_risk_bucket.png`

## Methodology

1. **EDA** — fraud rate, fraud by transaction type, legacy rule gap analysis
2. **Feature engineering** — balance mismatch flags, account drain signals, high-risk transaction types
3. **Modeling** — scikit-learn pipelines with numeric scaling and categorical one-hot encoding
4. **Threshold strategy** — compare precision/recall trade-offs at multiple cutoffs
5. **Risk scoring** — map fraud probability to 0–100 score and operational buckets

## Tech Stack

Python, pandas, scikit-learn, XGBoost, matplotlib, Jupyter

## License

Dataset: see [Kaggle PaySim dataset page](https://www.kaggle.com/datasets/ealaxi/paysim1) for terms of use.
