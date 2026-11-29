import os
import yaml
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.mp051.clean import clean_dataframe, FEATURES, TARGET

NUM_FEATURES = ["highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff"]
CAT_FEATURES = ["ownership", "zone"]


def calculate_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected.dropna(), quantiles))
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts = np.histogram(expected.dropna(), bins=bin_edges)[0] / len(expected.dropna())
    act_counts = np.histogram(actual.dropna(), bins=bin_edges)[0] / len(actual.dropna())

    exp_counts = np.where(exp_counts == 0, 1e-6, exp_counts)
    act_counts = np.where(act_counts == 0, 1e-6, act_counts)

    psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
    return float(round(psi, 4))


def build_pipeline(random_state: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=random_state)),
        ]
    )


def subgroup_mae(df: pd.DataFrame, preds: np.ndarray, group_col: str) -> dict:
    temp = df.copy()
    temp["pred"] = preds
    scores = {}
    for grp, sub in temp.groupby(group_col):
        scores[str(grp)] = round(float(mean_absolute_error(sub[TARGET], sub["pred"])), 2)
    return scores


def main():
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    mlflow.set_tracking_uri(params["tracking"]["tracking_uri"])
    mlflow.set_experiment(params["tracking"]["experiment_name"])
    model_name = params["tracking"]["registered_model_name"]
    client = MlflowClient()
    rs = params["model"]["random_state"]

    train_df = clean_dataframe(pd.read_csv(params["data"]["raw_train"]), is_train=True)
    later_df = clean_dataframe(pd.read_csv(params["data"]["raw_later"]), is_train=True)

    X_tr, X_val, y_tr, y_val = train_test_split(
        train_df[FEATURES], train_df[TARGET], test_size=params["model"]["test_size"], random_state=rs
    )
    with mlflow.start_run(run_name="v1-baseline-gbr") as run_v1:
        v1_model = build_pipeline(rs)
        v1_model.fit(X_tr, y_tr)
        val_preds = v1_model.predict(X_val)
        v1_val_mae = round(float(mean_absolute_error(y_val, val_preds)), 2)
        mlflow.log_params({"stage": "v1_baseline", "model_type": "GradientBoostingRegressor"})
        mlflow.log_metrics({"val_mae": v1_val_mae})
        mlflow.sklearn.log_model(v1_model, artifact_path="model", registered_model_name=model_name)
        v1_run_id = run_v1.info.run_id

    v1_version = client.search_model_versions(f"run_id='{v1_run_id}'")[0].version
    client.set_registered_model_alias(model_name, "champion", v1_version)

    psi_scores = {
        col: calculate_psi(train_df[col], later_df[col], bins=params["monitoring"]["num_bins"])
        for col in NUM_FEATURES
    }
    drifted = {k: v for k, v in psi_scores.items() if v >= params["monitoring"]["psi_threshold"]}

    later_train, later_eval = train_test_split(
        later_df, test_size=params["model"]["later_eval_size"], random_state=rs
    )
    v1_later_preds_all = v1_model.predict(later_df[FEATURES])
    v1_later_mae_all = round(float(mean_absolute_error(later_df[TARGET], v1_later_preds_all)), 2)
    v1_later_eval_mae = round(float(mean_absolute_error(later_eval[TARGET], v1_model.predict(later_eval[FEATURES]))), 2)
    zone_mae_v1 = subgroup_mae(later_df, v1_later_preds_all, "zone")
    ownership_mae_v1 = subgroup_mae(later_df, v1_later_preds_all, "ownership")

    combined_train = pd.concat([train_df, later_train], ignore_index=True)
    with mlflow.start_run(run_name="v2-retrained-gbr") as run_v2:
        v2_model = build_pipeline(rs)
        v2_model.fit(combined_train[FEATURES], combined_train[TARGET])
        v2_eval_preds = v2_model.predict(later_eval[FEATURES])
        v2_eval_mae = round(float(mean_absolute_error(later_eval[TARGET], v2_eval_preds)), 2)
        v2_eval_rmse = round(float(root_mean_squared_error(later_eval[TARGET], v2_eval_preds)), 2)
        v2_eval_r2 = round(float(r2_score(later_eval[TARGET], v2_eval_preds)), 4)

        mlflow.log_params({"stage": "v2_retrained", "train_rows": len(combined_train)})
        mlflow.log_metrics({
            "later_eval_mae": v2_eval_mae,
            "later_eval_rmse": v2_eval_rmse,
            "later_eval_r2": v2_eval_r2,
            "v1_later_eval_mae": v1_later_eval_mae,
        })
        mlflow.sklearn.log_model(v2_model, artifact_path="model", registered_model_name=model_name)
        v2_run_id = run_v2.info.run_id

    v2_version = client.search_model_versions(f"run_id='{v2_run_id}'")[0].version

    if v2_eval_mae < v1_later_eval_mae:
        client.set_registered_model_alias(model_name, "champion", v2_version)
        client.set_registered_model_alias(model_name, "previous_champion", v1_version)
        promoted = f"v{v2_version} (run_id={v2_run_id})"
    else:
        promoted = f"v{v1_version} (kept v1)"

    champion_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
    os.makedirs("models", exist_ok=True)
    joblib.dump(champion_model, params["model"]["export_path"])

    holdout_raw = pd.read_csv(params["data"]["holdout"])
    holdout_clean = clean_dataframe(holdout_raw, is_train=False)
    holdout_preds = champion_model.predict(holdout_clean[FEATURES])

    os.makedirs("predictions", exist_ok=True)
    out_df = pd.DataFrame({
        "record_id": holdout_raw["record_id"],
        "litres_per_day": np.round(holdout_preds, 2),
    })
    out_df.to_csv(params["model"]["predictions_path"], index=False)

    print("\n=== STAGE 4 SUMMARY (COPY INTO reports/findings.yaml) ===")
    print(f"v1_run_id: {v1_run_id} | v1_train_val_mae: {v1_val_mae}")
    print(f"v1_later_overall_mae: {v1_later_mae_all} | v1_later_eval_mae: {v1_later_eval_mae}")
    print(f"v2_run_id: {v2_run_id} | v2_later_eval_mae: {v2_eval_mae} | v2_rmse: {v2_eval_rmse} | v2_r2: {v2_eval_r2}")
    print(f"Promoted @champion: {promoted}")
    print(f"PSI scores: {psi_scores}")
    print(f"Drifted features (PSI >= {params['monitoring']['psi_threshold']}): {drifted}")
    print(f"Subgroup MAE (zone): {zone_mae_v1}")
    print(f"Subgroup MAE (ownership): {ownership_mae_v1}")
    print(f"Saved {len(out_df)} rows to {params['model']['predictions_path']}")


if __name__ == "__main__":
    main()