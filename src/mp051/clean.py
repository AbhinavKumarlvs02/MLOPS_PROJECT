import numpy as np
import pandas as pd

LEAKING_COL = "litres_from_tank_dip_next_day"

FEATURES = [
    "highway_distance_km",
    "nearby_pumps",
    "price_rs",
    "trucks_passing",
    "temp_c",
    "staff",
    "ownership",
    "zone",
]
TARGET = "litres_per_day"


def clean_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    df = df.copy()

    if LEAKING_COL in df.columns:
        df = df.drop(columns=[LEAKING_COL])

    df = df.drop_duplicates()

    for col in ["ownership", "zone"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            if col == "ownership":
                df[col] = df[col].str.lower()
            elif col == "zone":
                df[col] = df[col].str.title()

    if "date" in df.columns and "temp_c" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        stuck_mask = (
            (dates >= "2026-04-18")
            & (dates <= "2026-05-07")
            & (np.isclose(df["temp_c"], 33.2))
        )
        df.loc[stuck_mask, "temp_c"] = np.nan

    for col in ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "staff"]:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan

    if is_train and TARGET in df.columns:
        df = df[df[TARGET].notna() & (df[TARGET] > 0)]

    num_cols = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]
    for col in num_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in ["ownership", "zone"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    return df.reset_index(drop=True)