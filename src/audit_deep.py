import pandas as pd

train = pd.read_csv("data/train.csv").drop_duplicates()
later = pd.read_csv("data/later.csv")

num_cols = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]

print("=== 1. UNIT MIXUP CHECK (Mean by zone: train vs later) ===")
for col in num_cols:
    t_grp = train.groupby("zone")[col].agg(["min", "mean", "max"])
    l_grp = later.groupby("zone")[col].agg(["min", "mean", "max"])
    ratio = (t_grp["mean"] / l_grp["mean"]).round(3)
    print(f"\n--- {col} (train_mean / later_mean) ---")
    print(pd.DataFrame({"train_mean": t_grp["mean"].round(2), "later_mean": l_grp["mean"].round(2), "ratio": ratio}))

print("\n=== 2. SENTINEL VALUE CHECK (Top 5 most frequent values per column) ===")
for col in num_cols:
    top5 = train[col].value_counts().head(5)
    print(f"\n--- {col} ---")
    print(top5)

print("\n=== 3. STUCK SENSOR CHECK (Consecutive dates with identical values) ===")
train_sorted = train.sort_values("date").reset_index(drop=True)
for col in num_cols:
    s = train_sorted[col]
    run_id = (s != s.shift()).cumsum()
    runs = train_sorted.groupby(run_id).agg(
        value=(col, "first"),
        count=(col, "size"),
        start_date=("date", "min"),
        end_date=("date", "max"),
    )
    longest = runs.sort_values("count", ascending=False).head(3)
    print(f"\n--- {col} (top 3 longest identical runs) ---")
    print(longest.to_string(index=False))