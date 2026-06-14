"""
Interactive Transaction Prediction
====================================
Enter details for a single email send and get an immediate prediction
of whether the recipient is likely to transact.

Usage:
    python predict_interactive.py
"""

import joblib
import pandas as pd

MODEL_PATH = "random_forest_model.pkl"
FEATURES_PATH = "features.pkl"
ENCODER_PATH = "label_encoder.pkl"


def time_bucket_from_hour(hour: int) -> float:
    return float(pd.cut([hour], bins=[-1, 5, 11, 16, 20, 23], labels=[0, 1, 2, 3, 4])[0])


def main():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    le = joblib.load(ENCODER_PATH)

    print("=" * 50)
    print("Email Marketing — Transaction Predictor")
    print("=" * 50)

    # --- email choice ---
    print("\nWhich email is being sent?")
    for i, name in enumerate(le.classes_, 1):
        print(f"  {i}. {name}")
    while True:
        choice = input(f"Enter 1-{len(le.classes_)}: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(le.classes_):
            email_name = le.classes_[int(choice) - 1]
            break
        print("Invalid choice, try again.")

    email_label = le.transform([email_name])[0]
    email_seq = float(email_name.split()[1])  # "Email 2 - ..." -> 2

    # --- send date/time ---
    print("\nWhen will this email be sent?")
    sent_dt = pd.to_datetime(input("Date & time (YYYY-MM-DD HH:MM): ").strip())

    sent_hour = sent_dt.hour
    sent_dow = sent_dt.dayofweek
    sent_month = sent_dt.month
    is_weekend = int(sent_dow in [5, 6])
    time_bucket = time_bucket_from_hour(sent_hour)

    # --- recipient history ---
    print("\nRecipient's email history (press Enter to use defaults for new contacts):")

    raw = input("Open rate so far (0-1) [default 0.5]: ").strip()
    user_open_rate = float(raw) if raw else 0.5

    raw = input("Click rate so far (0-1) [default 0.2]: ").strip()
    user_click_rate = float(raw) if raw else 0.2

    raw = input("Number of emails sent before this one [default 0]: ").strip()
    user_email_count = float(raw) if raw else 0.0

    # --- assemble feature row ---
    row = {
        "sent_hour": sent_hour,
        "sent_dow": sent_dow,
        "sent_month": sent_month,
        "is_weekend": is_weekend,
        "time_bucket": time_bucket,
        "email_seq": email_seq,
        "email_label": email_label,
        "user_open_rate": user_open_rate,
        "user_click_rate": user_click_rate,
        "user_email_count": user_email_count,
    }

    X = pd.DataFrame([row])[features]

    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0, 1]

    print("\n" + "=" * 50)
    print("RESULT")
    print("=" * 50)
    print(f"Email           : {email_name}")
    print(f"Sent at         : {sent_dt}")
    print(f"Predicted class : {'WILL TRANSACT' if pred == 1 else 'will NOT transact'}")
    print(f"Probability     : {prob:.2%}")


if __name__ == "__main__":
    main()
