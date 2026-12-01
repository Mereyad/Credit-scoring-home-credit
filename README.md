# Credit scoring: predicting borrower default

This is my end-to-end credit scoring project on the Home Credit Default Risk data from Kaggle.
The goal is to predict which loan applicants will have trouble repaying, and then turn that
prediction into an actual lending decision: approve or reject, with the cutoff chosen by how
much money the bank makes or loses.

## The problem

Each row in `application_train.csv` is one loan application (`SK_ID_CURR`). `TARGET` is 1 if the
client later had payment difficulties and 0 otherwise. About 8% of applications are defaults, so
the classes are heavily imbalanced.

The model outputs a probability of default (PD) for each applicant. I evaluate it mainly with:

- **ROC-AUC**, which measures how well the model ranks risky clients above safe ones,
  regardless of where the cutoff is.
- **PR-AUC**, which is more honest when the positive class is rare. With 8% defaults a model can
  look fine on ROC-AUC and still be weak at actually finding the bad loans.

Accuracy is not useful here: predicting "no default" for everyone already gives 92%.

## Data

Home Credit gives seven tables that link to the application by client or loan ID:

| Table | What it contains |
|---|---|
| `application_train` / `application_test` | the application itself: income, loan amount, age, employment, external scores |
| `bureau`, `bureau_balance` | the client's loans at other banks and their monthly delinquency status |
| `previous_application` | earlier applications at Home Credit, including rejected ones |
| `installments_payments` | payment history on previous loans |
| `POS_CASH_balance`, `credit_card_balance` | monthly balances on point-of-sale loans and credit cards |

The raw files are about 2.5 GB, so they are not in the repo. Download them from the
[competition page](https://www.kaggle.com/c/home-credit-default-risk/data) and put the CSVs in `data/raw/`.

## Plan

1. Problem statement and metrics
2. Merge all sources into one table, one row per applicant
3. EDA: missing values, class imbalance, data quality issues
4. Feature engineering: debt burden, delinquency history, previous rejections
5. Baseline: logistic regression
6. LightGBM / CatBoost with cross-validation and hyperparameter tuning
7. Model interpretation with SHAP
8. Choosing the approval threshold that maximizes the bank's profit
9. Results, conclusions and limitations, plus a small Streamlit demo

I'll update this README with results as each step is done.

## Setup

```bash
pip install -r requirements.txt
```
