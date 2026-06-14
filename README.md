# Deployment Guide — Transaction Prediction Model

## What this model predicts
The model predicts **`transacted`** — the probability that a recipient
makes a purchase (i.e. `transaction_amount` is not null) associated
with a given email send. It was trained with `class_weight="balanced"`
and SMOTE on the training split due to severe class imbalance (~2%
positive rate).

## Files
- `random_forest_model.pkl` — trained RandomForestClassifier (transacted target)
- `features.pkl` — list of 10 feature columns in correct order
- `label_encoder.pkl` — LabelEncoder fit on `email_name`
- `predict.py` — full pipeline: raw CSV → feature engineering → predictions
- `requirements.txt` — pinned dependency versions

## Setup (VSCode)
1. Place all files in the same folder, along with your input CSV.
2. Open a terminal in that folder.
3. (Recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   ```
4. Activate it:
   - Command Prompt: `venv\Scripts\activate.bat`
   - PowerShell (after `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`): `venv\Scripts\activate`
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run Predictions
```bash
python predict.py --input "Email Marketing Data Set.csv.csv" --output predictions.csv
```

### Input CSV requirements (raw format, same as training data)
```
index, name, account_number, email_name, sent_date,
open_date, click_date, bounce_date, transaction_date, transaction_amount
```

`email_name` must be one of the 4 known values (exact text):
```
Email 1 - Welcome to Wanderlust Adventures
Email 2 - Offers tailored just for you
Email 3 - Don't miss out on your next adventures, book now and get 20% off
Email 4 - Thanks for choosing Wanderlust Adventures
```

`sent_date`, `open_date`, `click_date` can be in mixed date formats
(handled automatically via `pd.to_datetime(..., format="mixed")`).

## How feature engineering works
`predict.py` reproduces the exact training pipeline:

- `sent_hour`, `sent_dow`, `sent_month`, `is_weekend` — parsed from `sent_date`
- `time_bucket` — `pd.cut` on `sent_hour` with bins `[-1,5,11,16,20,23]` → 0-4
- `email_label` — `email_name` encoded via the saved `LabelEncoder`
- `email_seq` — the number extracted from `email_name` ("Email N")
- `user_open_rate`, `user_click_rate`, `user_email_count` — computed per
  `account_number` from **prior** emails only (sorted by `sent_date`).
  New/first-time accounts default to `0.5`, `0.2`, and `0` respectively
  (same defaults as training).

## Output
Adds two columns to the input data:
- `prediction` — 0 or 1 (1 = predicted to transact)
- `probability` — probability of transacting (class 1)

## Important caveats
- Because `user_*` features depend on each account's **prior** email
  history, predictions for an account improve as more of its historical
  rows are included in the same input file. A single-row CSV for a
  brand-new account will use the training-time defaults (0.5/0.2/0).
- The model has low precision for the positive class (~5%) due to class
  imbalance — `probability` is more informative than the binary
  `prediction` for ranking/prioritizing accounts.
- Version-matching: trained with `scikit-learn==1.6.1`. The pinned
  `requirements.txt` avoids `InconsistentVersionWarning`.
