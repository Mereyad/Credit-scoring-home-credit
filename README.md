# Credit scoring: predicting borrower default

This is an end-to-end credit scoring project on the Give Me Some Credit data from Kaggle. I predict
which borrowers will run into serious payment trouble within two years, explain what drives those
predictions, and turn them into an approve/reject rule chosen by how much money the bank makes.

**Result on a held-out test set of 30,000 clients:** LightGBM reaches ROC-AUC 0.870 and PR-AUC 0.408.
With a cutoff of PD < 16% it approves 89% of applicants, halves the default rate among approved
clients (6.7% to 3.1%) and makes about 21% more profit than approving everyone.

![Demo](reports/figures/app_demo.png)

## The problem

Each row is one borrower. The target, `SeriousDlqin2yrs`, is 1 if the person was 90 or more days
past due at some point in the following two years. About 6.7% of the 150,000 borrowers are
defaults, so the classes are heavily imbalanced.

The model outputs a probability of default (PD). I evaluate it mainly with **ROC-AUC**, which
measures how well it ranks risky borrowers above safe ones, and **PR-AUC**, which is more honest
when the positive class is rare. Accuracy is useless here, since predicting "no default" for
everyone already gives 93%.

## Data

The data comes from the [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
competition. I only use `cs-training.csv`, since the competition's test file has no labels. Put it
in `data/raw/`. Data files are not committed.

There are ten features per borrower in three groups:

| Group | Columns |
|---|---|
| Client profile | age, monthly income, number of dependents |
| Credit and debt | revolving utilization, debt ratio, open credit lines, real estate loans |
| Delinquency history | times 30-59, 60-89 and 90+ days late |

The Kaggle file is one flat table. In a bank these would come from different systems, so
`src/data.py` splits it into profile, credit and delinquency tables keyed by `client_id` and joins
them back with checks that no client is duplicated or lost.

## What I found in the data

![Default rate by feature](reports/figures/default_rate_by_feature.png)

- Revolving utilization and past late payments separate defaulters best. The top utilization
  decile defaults at 23%, the bottom at about 2%.
- Younger borrowers are clearly riskier: 11% default in the youngest decile against 2% in the oldest.
- Income is missing for 20% of clients, and those clients default less often, so missingness is
  kept as a signal.
- The late-payment columns contain 96 and 98, which are reporting codes and not counts. They appear
  for 269 clients, and over half of them default.
- When income is missing or zero, `debt_ratio` holds the raw debt amount instead of a ratio.

Cleaning rules are in `src/clean.py`. Imputation is left to the model pipeline so it's fit on
training folds only.

## Features

I added 14 features in two groups (`src/features.py`):

- **Debt burden**: monthly debt in money, free income after debt payments, income per family
  member, an over-limit flag, and the `debt_ratio` fix.
- **Delinquency history**: total late payments, a severity score that weights 90+ day delays more,
  "ever late" flags, late payments per credit line.

![Information value](reports/figures/information_value.png)

Before any of this, 20% of the data was put aside as a stratified test set and not touched until
the final evaluation.

## Models

All models were compared with the same 5-fold stratified cross-validation on the training set.
Every step that learns from data (imputation, binning, feature selection) runs inside the folds.

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Logistic regression, 10 original columns | 0.853 | 0.383 |
| Logistic regression, all features | 0.857 | 0.384 |
| WoE scorecard | 0.859 | 0.386 |
| LightGBM, default | 0.864 | 0.400 |
| CatBoost, default | 0.865 | 0.395 |
| **LightGBM, tuned** | **0.866** | **0.407** |
| CatBoost, tuned | 0.866 | 0.403 |
| Average of both tuned | 0.867 | 0.406 |

The **WoE scorecard** is the classic bank model. Each feature is binned and replaced by its weight
of evidence, weak and redundant features are dropped, and a logistic regression is fit on what's
left (12 features, all with the expected sign). **LightGBM and CatBoost** were tuned with Optuna on
a separate 3-fold split, so the CV scores above aren't measured on the folds the parameters were
picked on. Averaging the two boosting models added only 0.0005 AUC, so I kept tuned LightGBM on its
own.

## What drives the predictions

![SHAP summary](reports/figures/shap_beeswarm.png)

SHAP values tell the same story as the scorecard. Credit card utilization and delinquency history
are the two main drivers, about equally strong, followed by age. Utilization starts adding risk at
around 25% and keeps climbing up to the limit. Age risk drops sharply between about 53 and 65. Every
individual prediction can be broken down feature by feature, which is what you'd need to tell a
client why they were refused.

## Approval threshold

The data has no loan amounts, so I used simple unit economics: a repaid loan earns 100 and a
default costs 500. Lending pays off below a PD of 100 / (100 + 500) = 16.7%. The cutoff was chosen
on out-of-fold predictions from the training set.

![Profit curve](reports/figures/profit_curve.png)

The best cutoff came out at 16%, right next to the break-even PD, which only works because the
predicted probabilities are well calibrated. The profit curve is flat between roughly 10% and 25%,
so the choice isn't fragile. The higher the cost of a default relative to the gain, the stricter
the cutoff and the more the model is worth: at a 10:1 ratio it more than doubles profit.

## Final results on the test set

![Test evaluation](reports/figures/test_evaluation.png)

| | LightGBM | WoE scorecard |
|---|---|---|
| ROC-AUC | **0.870** | 0.863 |
| PR-AUC | **0.408** | 0.386 |
| Gini | **0.740** | 0.727 |
| KS | **0.586** | 0.576 |
| Approval rate at chosen cutoff | 88.9% | 89.4% |
| Default rate among approved | **3.1%** | 3.3% |
| Profit vs approving everyone | **+20.7%** | +19.8% |

Test scores match cross-validation (slightly higher, in fact), so nothing was overfit. LightGBM is
better by 0.0065 ROC-AUC, with a 95% bootstrap interval of 0.004 to 0.009, so the gap is real. In
money terms, though, it's under one percentage point of profit. A bank that values a fully
transparent model could pick the scorecard and lose very little.

## Limitations

- **No dates.** The data has no application dates, so I couldn't test the model on a later time
  period. The test set is a random sample from the same period, which is why PSI between train and
  test is close to zero. In production the model would need out-of-time validation and monthly
  PSI monitoring.
- **Simplified economics.** One loan size and a fixed gain and loss. Real decisions would use loan
  amounts, interest rates and recovery rates per client.
- **Reject inference.** The data only covers people who already got credit. Rejected applicants are
  missing, so the model may be less reliable for the riskiest part of the real applicant pool.
- **Few features.** Ten raw columns is a thin profile. Bureau data, transaction history or
  application details would likely improve the model more than further tuning.
- **Fairness.** Age is one of the strongest features. Many jurisdictions restrict how age can be used
  in credit decisions, so this would need a legal review before going anywhere near production.

## Project structure

```
src/
  data.py        load the raw file, split into source tables and join them back
  clean.py       cleaning rules from the EDA
  features.py    feature engineering, writes train/test parquet files
  split.py       fixed stratified 80/20 split
  woe.py         binning, weight of evidence, information value
  models.py      logistic regression pipelines, WoE scorecard, cross-validation
  boosting.py    LightGBM / CatBoost and Optuna tuning
  train.py       fits the final model
  business.py    profit curve and break-even PD
  metrics.py     ROC-AUC, PR-AUC, Gini, KS, calibration
  stability.py   PSI
notebooks/       02-09, one per stage, with outputs
app/             Streamlit demo
models/          final LightGBM model
reports/         figures and result tables
tests/           unit tests
```

## Running it

```bash
pip install -r requirements.txt
python -m src.data        # writes data/processed/model_table.parquet
python -m src.features    # cleaning, features, train/test split
python -m src.boosting    # Optuna tuning, writes reports/best_params.json (~20 min)
python -m src.train       # fits the final model, writes models/lightgbm.txt
pytest
streamlit run app/streamlit_app.py
```

The trained model is already in `models/`, so the demo runs without the data.
