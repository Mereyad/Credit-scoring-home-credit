# Credit scoring: predicting borrower default

This is my end-to-end credit scoring project on the Give Me Some Credit data from Kaggle.
The goal is to predict which borrowers will run into serious financial trouble in the next two
years, and then turn that prediction into an actual lending decision: approve or reject, with the
cutoff chosen by how much money the bank makes or loses.

## The problem

Each row is one borrower. The target, `SeriousDlqin2yrs`, is 1 if the person was 90 or more days
past due on a payment at some point in the following two years. About 6.7% of the 150,000
borrowers are defaults, so the classes are heavily imbalanced.

The model outputs a probability of default (PD) for each borrower. I evaluate it mainly with:

- **ROC-AUC**, which measures how well the model ranks risky borrowers above safe ones,
  regardless of where the cutoff is.
- **PR-AUC**, which is more honest when the positive class is rare. With under 7% defaults a model
  can look fine on ROC-AUC and still be weak at actually finding the bad loans.

Accuracy is not useful here: predicting "no default" for everyone already gives 93%.

## Data

The data comes from the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
competition. I only use `cs-training.csv`, since the test file has no labels. Download it and put it
in `data/raw/`. Data files are not committed to the repo.

There are ten features per borrower, which fall into three groups:

| Group | Columns |
|---|---|
| Client profile | age, monthly income, number of dependents |
| Credit and debt | revolving utilization, debt ratio, open credit lines, real estate loans |
| Delinquency history | times 30-59, 60-89 and 90+ days late |

## Plan

1. Problem statement and metrics
2. Build the modeling table from separate sources
3. EDA: missing values, class imbalance, data quality issues
4. Feature engineering: debt burden, delinquency history
5. Baseline: logistic regression
6. LightGBM / CatBoost with cross-validation and hyperparameter tuning
7. Model interpretation with SHAP
8. Choosing the approval threshold that maximizes the bank's profit
9. Results, conclusions and limitations, plus a small Streamlit demo

I'll update this README with results as each step is done.

## Building the dataset

The Kaggle file is one flat table, but in a real bank this data would come from different systems.
To keep the pipeline realistic, `src/data.py` splits it into three source tables (profile, credit,
delinquency) plus labels, all keyed by `client_id`, and joins them back with checks that no client
is duplicated or lost along the way. The walkthrough is in `notebooks/02_build_dataset.ipynb`.

## What the data looks like

![Default rate by feature](reports/figures/default_rate_by_feature.png)

The main things I found in the EDA (`notebooks/03_eda.ipynb`):

- Revolving utilization and past late payments separate defaulters best. Clients in the top
  utilization decile default at 23%, compared with about 2% at the bottom.
- Younger borrowers are clearly riskier: 11% default in the youngest decile against 2% in the oldest.
- Income is missing for 20% of clients, and those clients default less often than the rest, so
  missingness is kept as a signal.
- The late-payment columns contain 96 and 98, which are reporting codes and not counts. They
  appear for 269 clients, and over half of those clients default.
- When income is missing, `debt_ratio` holds the raw debt amount instead of a ratio.

Cleaning rules based on this are in `src/clean.py`.

## Features

On top of the ten original columns I added two groups of features (`src/features.py`):

- **Debt burden**: monthly debt in money, free income after debt payments, income per family
  member, an over-limit flag, and a fix for `debt_ratio`, which holds a debt amount instead of a
  ratio when income is missing or zero.
- **Delinquency history**: total late payments, a severity score that weights 90+ day delays more,
  "ever late" flags and late payments per credit line.

![Information value](reports/figures/information_value.png)

Delinquency history is by far the most informative group. The combined `late_total` beats each
of the three original late-payment columns. Before any of this analysis, 20% of the data was put
aside as a stratified test set (`src/split.py`), and IV is computed on the training part only.

## Baseline: logistic regression

I compared three logistic regressions with 5-fold stratified cross-validation on the training set
(`notebooks/05_baseline.ipynb`):

| Model | ROC-AUC | PR-AUC | Gini | KS |
|---|---|---|---|---|
| Logistic regression, 10 original columns | 0.853 | 0.383 | 0.706 | 0.549 |
| Logistic regression, all 24 features | 0.857 | 0.384 | 0.714 | 0.560 |
| WoE scorecard | **0.859** | **0.386** | **0.718** | **0.564** |

The WoE scorecard is the classic bank approach: each feature is binned and replaced by its weight
of evidence, then weak (IV < 0.02) and redundant (correlation > 0.7) features are dropped. It ends
up with 12 features, all with the expected sign, and its probabilities are reasonably well
calibrated. This is the baseline the boosting models have to beat.

## Gradient boosting

Next I tried LightGBM and CatBoost, tuned with Optuna (50 and 20 trials) on a separate 3-fold split,
then compared on the same 5-fold CV as the baseline (`notebooks/06_boosting.ipynb`):

| Model | ROC-AUC | PR-AUC | Gini | KS |
|---|---|---|---|---|
| WoE scorecard (baseline) | 0.859 | 0.386 | 0.718 | 0.564 |
| LightGBM, default | 0.864 | 0.400 | 0.729 | 0.576 |
| CatBoost, default | 0.865 | 0.395 | 0.731 | 0.581 |
| LightGBM, tuned | 0.866 | **0.407** | 0.733 | 0.581 |
| CatBoost, tuned | 0.866 | 0.403 | 0.733 | 0.581 |
| Average of both tuned | **0.867** | 0.406 | **0.734** | **0.582** |

Boosting beats the scorecard by about 0.008 ROC-AUC and 0.02 PR-AUC, and its probabilities are well
calibrated. Averaging the two models adds only 0.0005 AUC, which is within the noise, so I went with
**tuned LightGBM** as the main model. It's the simplest of the top options and the fastest to train.

## What drives the predictions

![SHAP summary](reports/figures/shap_beeswarm.png)

SHAP values for the final LightGBM model (`notebooks/07_shap.ipynb`) tell the same story as the
scorecard. Credit card utilization and delinquency history are the two main drivers, about equally
strong, followed by age. Utilization starts adding risk at around 25% and keeps climbing up to the
limit. Age risk drops sharply between about 53 and 65. Every individual prediction can be broken
down feature by feature, which is what you'd need to give a client the reasons for a refusal.

## Approval threshold

![Profit curve](reports/figures/profit_curve.png)

The data has no loan amounts, so I used simple unit economics: a repaid loan earns 100 and a
default costs 500 (`notebooks/08_threshold.ipynb`). The cutoff was picked on out-of-fold
predictions from the training set:

| Strategy | Approved | Default rate among approved | Profit per applicant |
|---|---|---|---|
| Approve everyone | 100% | 6.7% | 59.9 |
| WoE scorecard, PD < 14.5% | 89% | 3.3% | 71.6 |
| LightGBM, PD < 16% | 89% | 3.2% | **72.0** |

The model rejects 58% of future defaulters and only 7.7% of good clients, which brings in about
20% more profit than approving everyone. Because the PDs are well calibrated, the best cutoff
lands next to the break-even PD, `gain / (gain + loss)` = 16.7%. The profit curve is also flat
between roughly 10% and 25%, so the exact choice isn't fragile. In money terms the gap between
LightGBM and the scorecard is small.

## Running it

```bash
pip install -r requirements.txt
python -m src.data        # writes data/processed/model_table.parquet
python -m src.features    # cleaning, features, train/test split
python -m src.boosting    # Optuna tuning, writes reports/best_params.json (~20 min)
python -m src.train       # fits the final model, writes models/lightgbm.txt
pytest
```
