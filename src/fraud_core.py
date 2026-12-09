"""Shared data-cleaning + feature engineering for the Iraq payment-fraud model.

Used by: train.py, the notebook, and the Streamlit app (app.py), so the exact same
transformations are applied at training and inference time.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ID_COL = "Transaction_ID"
TARGET = "Is_Fraud"

CITY_MAP = {
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "basra": "Basra", "البصرة": "Basra", "البصره": "Basra",
    "erbil": "Erbil", "أربيل": "Erbil", "اربيل": "Erbil",
    "najaf": "Najaf", "النجف": "Najaf",
    "karbala": "Karbala", "كربلاء": "Karbala",
    "nineveh": "Nineveh", "نينوى": "Nineveh", "mosul": "Nineveh",
    "sulaymaniyah": "Sulaymaniyah", "السليمانية": "Sulaymaniyah",
}
CITIES = ["Baghdad", "Basra", "Erbil", "Najaf", "Karbala", "Nineveh", "Sulaymaniyah"]

PAYMENT_MAP = {
    "mastercardrafidain": "MasterCard_Rafidain",
    "qicard": "QiCard",
    "zaincash": "ZainCash",
    "fibcard": "FIB_Card",
    "asiahawala": "AsiaHawala",
}
PAYMENTS = list(PAYMENT_MAP.values())
MERCHANTS = ["Supermarket", "Telecom_Recharge", "Fuel_Station", "Online_Shopping",
             "Electronics", "Restaurant", "Travel_Booking"]
DEVICES = ["Android", "iOS", "POS_Terminal", "Web_Browser", "Unknown"]

# Plausibility bounds – values outside are treated as data-entry errors (-> NaN, then imputed)
BOUNDS = {
    "Amount_IQD": (0, 100_000_000),          # negative or >= 100M IQD sentinel values (999999999, 500000000)
    "Distance_From_Home_km": (0, 2_000),     # -50 / 25000 km are impossible inside Iraq
    "Account_Age_Days": (0, 3_650),          # -15 / 45000 / 99999 days are impossible
    "Hour_of_Day": (0, 23),
    "Tx_Count_Last_1H": (0, 100),
}

CATEGORICAL = ["City", "Payment_Method", "Merchant_Category", "Device_Type"]
NUMERIC = ["Hour_of_Day", "Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H",
           "Account_Age_Days", "Is_Foreign_IP",
           # engineered
           "Log_Amount", "Is_Night", "Log_Distance", "Is_New_Account",
           "Amount_Was_Invalid", "Distance_Was_Invalid", "Age_Was_Invalid"]
RAW_FEATURES = ["Hour_of_Day", "City", "Payment_Method", "Merchant_Category", "Device_Type",
                "Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H",
                "Account_Age_Days", "Is_Foreign_IP"]


def _norm_city(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    return CITY_MAP.get(s.lower(), CITY_MAP.get(s, s.title()))


def _norm_payment(v):
    if pd.isna(v):
        return np.nan
    key = re.sub(r"[\s_\-]+", "", str(v)).lower()
    return PAYMENT_MAP.get(key, str(v).strip())


def clean(df: pd.DataFrame, drop_duplicates: bool = False) -> pd.DataFrame:
    """Standardise text, flag & null-out impossible values, add engineered features.

    Missing values are left as NaN here; they are imputed inside the sklearn pipeline
    (fit on training folds only -> no leakage).
    """
    df = df.copy()
    if drop_duplicates:
        df = df.drop_duplicates()
        if ID_COL in df:
            df = df.drop_duplicates(subset=[ID_COL], keep="first")

    df["City"] = df["City"].map(_norm_city)
    df["Payment_Method"] = df["Payment_Method"].map(_norm_payment)
    df["Merchant_Category"] = df["Merchant_Category"].astype(str).str.strip()
    df["Device_Type"] = df["Device_Type"].fillna("Unknown").astype(str).str.strip()

    for col in BOUNDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Is_Foreign_IP"] = pd.to_numeric(df["Is_Foreign_IP"], errors="coerce").fillna(0).clip(0, 1)

    invalid_flags = {"Amount_IQD": "Amount_Was_Invalid",
                     "Distance_From_Home_km": "Distance_Was_Invalid",
                     "Account_Age_Days": "Age_Was_Invalid"}
    for col, (lo, hi) in BOUNDS.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        if col in invalid_flags:
            df[invalid_flags[col]] = bad.astype(int)
        df.loc[bad, col] = np.nan

    df["Log_Amount"] = np.log1p(df["Amount_IQD"])
    df["Log_Distance"] = np.log1p(df["Distance_From_Home_km"])
    df["Is_Night"] = df["Hour_of_Day"].between(0, 5).astype(int)
    df["Is_New_Account"] = (df["Account_Age_Days"] < 180).astype(float)
    df.loc[df["Account_Age_Days"].isna(), "Is_New_Account"] = np.nan
    return df


def build_preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
