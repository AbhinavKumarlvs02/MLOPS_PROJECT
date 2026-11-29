import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLEAN_TRAIN_PATH = "data/train_clean.csv"
EXPERIMENT_NAME = "mp051-fuel-sales"
REGISTERED_MODEL_NAME = "mp051-fuel-model"

NUM_FEATURES = [
    "highway_distance_km",
    "nearby_pumps",
    "price_rs",
    "trucks_passing",
    "temp_c",
    "staff",
]
CAT_FEATURES = ["ownership", "zone"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "litres_per_day"


def build_pipeline(model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(CLEAN_TRAIN_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    best_mae = float("inf")
    best_run_id = None
    best_name = None

    for name, model in candidates.items():
        with mlflow.start_run(run_name=f"v1_{name}") as run:
            pipe = build_pipeline(model)
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_val)
            mae = float(mean_absolute_error(y_val, preds))

            mlflow.log_param("model_type", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_metric("val_mae", mae)
            mlflow.sklearn.log_model(pipe, artifact_path="model")

            print(f"{name:20s} | val_mae = {mae:.2f} | run_id = {run.info.run_id}")

            if mae < best_mae:
                best_mae = mae
                best_run_id = run.info.run_id
                best_name = name

    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=mv.version,
    )

    print("\n=== TRACKING SUMMARY FOR findings.yaml ===")
    print(f"experiment_name:       {EXPERIMENT_NAME}")
    print(f"best_run_id:           {best_run_id}")
    print(f"registered_model_name: {REGISTERED_MODEL_NAME}")
    print(f"champion_version:      {mv.version}")
    print(f"best_model:            {best_name} (val_mae={best_mae:.2f})")


if __name__ == "__main__":
    main()