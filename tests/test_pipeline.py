import pandas as pd
from src.clean import clean_dataframe, LEAKING_COL


def test_clean_removes_duplicates_and_leakage():
    df = pd.DataFrame({
        "record_id": ["R1", "R1", "R2"],
        "date": ["2026-04-20", "2026-04-20", "2026-01-10"],
        "highway_distance_km": [5.0, 5.0, 3.0],
        "nearby_pumps": [4, 4, 2],
        "price_rs": [100.0, 100.0, 99.0],
        "trucks_passing": [500, 500, 600],
        "temp_c": [33.2, 33.2, 25.0],
        "staff": [10, 10, 8],
        "ownership": ["private", "private", "cooperative"],
        "zone": ["Highway", "Highway", "City"],
        LEAKING_COL: [10000, 10000, 12000],
        "litres_per_day": [10050, 10050, 11950],
    })

    cleaned = clean_dataframe(df)

    assert len(cleaned) == 2
    assert LEAKING_COL not in cleaned.columns
    assert cleaned.loc[0, "temp_c"] == 25.0