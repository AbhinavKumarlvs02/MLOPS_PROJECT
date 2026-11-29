import pandas as pd

RAW_TRAIN_PATH = "data/train.csv"
CLEAN_TRAIN_PATH = "data/train_clean.csv"

LEAKING_COL = "litres_from_tank_dip_next_day"
STUCK_START = "2026-04-18"
STUCK_END = "2026-05-07"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    if LEAKING_COL in df.columns:
        df = df.drop(columns=[LEAKING_COL])

    if "date" in df.columns and "temp_c" in df.columns:
        stuck_mask = (df["date"] >= STUCK_START) & (df["date"] <= STUCK_END) & (df["temp_c"] == 33.2)
        valid_median = df.loc[~stuck_mask, "temp_c"].median()
        df.loc[stuck_mask, "temp_c"] = round(float(valid_median), 2)

    return df


def main():
    raw_df = pd.read_csv(RAW_TRAIN_PATH)
    clean_df = clean_dataframe(raw_df)
    clean_df.to_csv(CLEAN_TRAIN_PATH, index=False)
    print(f"Cleaned data saved to {CLEAN_TRAIN_PATH}: {len(raw_df)} -> {len(clean_df)} rows, {clean_df.shape[1]} columns.")


if __name__ == "__main__":
    main()