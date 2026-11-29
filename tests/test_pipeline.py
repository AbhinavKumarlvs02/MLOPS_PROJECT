import pandas as pd
from src.mp051.clean import clean_dataframe, LEAKING_COL
from src.mp051.monitor_retrain import calculate_psi


def test_clean_drops_leaking_and_fixes_stuck_temp():
    df = pd.DataFrame({
        "record_id": [1, 2],
        "date": ["2026-04-20", "2026-06-01"],
        "highway_distance_km": [2.0, 5.0],
        "nearby_pumps": [2, 4],
        "price_rs": [101.0, 102.0],
        "trucks_passing": [500, 800],
        "temp_c": [33.2, 31.0],
        "staff": [8, 12],
        "ownership": [" Private ", "COCO"],
        "zone": ["highway", " URBAN "],
        LEAKING_COL: [9999.0, 8888.0],
        "litres_per_day": [5000.0, 7000.0],
    })
    cleaned = clean_dataframe(df, is_train=True)
    assert LEAKING_COL not in cleaned.columns
    assert cleaned.loc[0, "temp_c"] == 31.0
    assert cleaned.loc[0, "ownership"] == "private"
    assert cleaned.loc[1, "zone"] == "Urban"


def test_psi_detects_shift():
    base = pd.Series([100, 110, 120, 130, 140] * 20)
    shifted = pd.Series([500, 520, 540, 560, 580] * 20)
    assert calculate_psi(base, shifted) > 0.2