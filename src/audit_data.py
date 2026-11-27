import pandas as pd
import numpy as np

TRAIN_PATH = "data/train.csv"
HOLDOUT_PATH = "data/holdout_features.csv"
TARGET = "litres_per_day"

def audit():
    df = pd.read_csv(TRAIN_PATH)
    holdout = pd.read_csv(HOLDOUT_PATH)

    print(f"=== DATASET SHAPE ===")
    print(f"train.csv:   {df.shape}")
    print(f"holdout.csv: {holdout.shape}\n")

    print("=== 1. MISSING VALUES ===")
    missing = df.isna().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No standard NaN values found.")
    for col in df.select_dtypes(include="object").columns:
        weird = df[col].astype(str).str.strip().str.lower().isin(["na", "n/a", "null", "none", "?", ""])
        if weird.sum() > 0:
            print(f"  Hidden missing strings in '{col}': {weird.sum()}")
    print()

    print("=== 2. DUPLICATES ===")
    exact_dupes = df.duplicated().sum()
    id_dupes = df["record_id"].duplicated().sum() if "record_id" in df.columns else 0
    feature_cols = [c for c in df.columns if c != "record_id"]
    content_dupes = df.duplicated(subset=feature_cols).sum()
    print(f"Exact full-row duplicates: {exact_dupes}")
    print(f"Duplicate record_id:       {id_dupes}")
    print(f"Duplicate content rows:    {content_dupes}\n")

    print("=== 3. CATEGORICAL VALUES ===")
    for col in ["ownership", "zone"]:
        if col in df.columns:
            print(f"Value counts for '{col}':")
            print(df[col].value_counts(dropna=False))
            print()

    print("=== 4. DATA TYPES & DATES ===")
    print(df.dtypes)
    if "date" in df.columns:
        parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        bad_dates = parsed_dates.isna().sum()
        print(f"\nUnparseable dates: {bad_dates}")
        print(f"Min date: {parsed_dates.min()} | Max date: {parsed_dates.max()}")
        out_of_window = ((parsed_dates < "2026-01-01") | (parsed_dates > "2026-06-30")).sum()
        print(f"Dates outside Jan-Jun 2026: {out_of_window}\n")

    print("=== 5. IMPOSSIBLE / DOMAIN-VIOLATING VALUES ===")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            print(f"  '{col}' has {neg_count} negative values (min={df[col].min()})")

    if "trucks_passing" in df.columns:
        print(f"  trucks_passing > 4000: {(df['trucks_passing'] > 4000).sum()}")
    if "temp_c" in df.columns:
        print(f"  temp_c < 2.5:          {(df['temp_c'] < 2.5).sum()}")
        print(f"  temp_c > 55:           {(df['temp_c'] > 55).sum()}")
    if "staff" in df.columns:
        print(f"  staff <= 0:            {(df['staff'] <= 0).sum()}")
    if "price_rs" in df.columns:
        print(f"  price_rs <= 0 or >200: {((df['price_rs'] <= 0) | (df['price_rs'] > 200)).sum()}")
    print()

    print("=== 6. STATISTICAL OUTLIERS (1.5 * IQR) ===")
    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        print(f"  {col:30s} | min={df[col].min():10.2f} | max={df[col].max():10.2f} | outliers={outliers}")
    print()

    print("=== 7. DATA LEAKAGE CHECK ===")
    extra_cols = set(df.columns) - set(holdout.columns) - {TARGET}
    print(f"Columns in train.csv but NOT in holdout_features.csv (excluding target): {extra_cols}")
    if TARGET in df.columns:
        corrs = df[numeric_cols].corr()[TARGET].sort_values(ascending=False)
        print("\nCorrelations with target (litres_per_day):")
        print(corrs)

if __name__ == "__main__":
    audit()