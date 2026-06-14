"""
Email Marketing - Transaction Prediction (Local Deployment Script)
====================================================================
Loads the trained RandomForest model (trained to predict `transacted`,
i.e. whether a recipient makes a purchase after receiving an email)
and produces predictions on new raw data.

Usage:
    python predict.py --input "Email Marketing Data Set.csv.csv" --output predictions.csv

Required input CSV columns (raw, same format as training data):
    index, name, account_number, email_name, sent_date,
    open_date, click_date, bounce_date, transaction_date, transaction_amount

email_name must be one of:
    Email 1 - Welcome to Wanderlust Adventures
    Email 2 - Offers tailored just for you
    Email 3 - Don't miss out on your next adventures, book now and get 20% off
    Email 4 - Thanks for choosing Wanderlust Adventures

Notes:
- This model predicts the probability a recipient makes a transaction
  (column `transaction_amount` not null) related to a given email send.
- user_open_rate / user_click_rate / user_email_count are computed from
  each account's PRIOR emails (rows must be sortable by sent_date).
  For brand-new accounts these default to 0.5 / 0.2 / 0, matching the
  defaults used during training.
"""

import argparse
import sys
import joblib
import pandas as pd

MODEL_PATH = "random_forest_model.pkl"
FEATURES_PATH = "features.pkl"
ENCODER_PATH = "label_encoder.pkl"


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, features, le


def engineer_features(df: pd.DataFrame, le) -> pd.DataFrame:
    df = df.copy()

    # --- date parsing ---
    for col in ["sent_date", "open_date", "click_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

    df = df.sort_values("sent_date").reset_index(drop=True)

    # --- target-derived helper columns (used only for user_* aggregates) ---
    df["opened"] = df["open_date"].notna().astype(int)
    df["clicked"] = df["click_date"].notna().astype(int)

    # --- date-derived features ---
    df["sent_hour"] = df["sent_date"].dt.hour
    df["sent_dow"] = df["sent_date"].dt.dayofweek
    df["sent_month"] = df["sent_date"].dt.month
    df["is_weekend"] = df["sent_dow"].isin([5, 6]).astype(int)
    df["time_bucket"] = pd.cut(
        df["sent_hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=[0, 1, 2, 3, 4]
    ).astype(float)

    # --- email label encoding ---
    unseen = set(df["email_name"].unique()) - set(le.classes_)
    if unseen:
        raise ValueError(
            f"Unseen email_name values not in training data: {unseen}\n"
            f"Known values: {list(le.classes_)}"
        )
    df["email_label"] = le.transform(df["email_name"])
    df["email_seq"] = df["email_name"].str.extract(r"Email (\d)").astype(float)

    # --- per-account historical rate features (based on prior emails only) ---
    df["user_open_rate"] = (
        df.groupby("account_number")["opened"]
          .transform(lambda x: x.shift(1).expanding().mean())
          .fillna(0.5)
    )
    df["user_click_rate"] = (
        df.groupby("account_number")["clicked"]
          .transform(lambda x: x.shift(1).expanding().mean())
          .fillna(0.2)
    )
    df["user_email_count"] = (
        df.groupby("account_number")["opened"]
          .transform(lambda x: x.shift(1).expanding().count())
          .fillna(0)
    )

    return df


def main():
    parser = argparse.ArgumentParser(description="Run RandomForest 'transacted' predictions")
    parser.add_argument("--input", required=True, help="Path to raw input CSV")
    parser.add_argument("--output", default="predictions.csv", help="Path to output CSV")
    args = parser.parse_args()

    model, features, le = load_artifacts()

    df = pd.read_csv(
        args.input,
        dtype={"index": "int32", "account_number": "int32", "transaction_amount": "float32"},
        low_memory=True
    )

    df = engineer_features(df, le)

    X = df[features]
    if X.isnull().any().any():
        before = len(X)
        valid_idx = X.dropna().index
        X = X.loc[valid_idx]
        df = df.loc[valid_idx]
        print(f"⚠ Dropped {before - len(X)} rows with missing feature values "
              f"(e.g. unparseable sent_date)")

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    result = df.copy()
    result["prediction"] = preds          # 1 = likely to transact
    result["probability"] = probs         # probability of transacting

    result.to_csv(args.output, index=False)
    print(f"✓ Predictions saved to {args.output}")
    print(result[["account_number", "email_name", "prediction", "probability"]].head(10))


if __name__ == "__main__":
    sys.exit(main())
