import os
import joblib
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
os.makedirs("models", exist_ok=True)

model = mlflow.sklearn.load_model("models:/mp051-fuel-model@champion")
joblib.dump(model, "models/model.joblib")
print("Exported @champion model to models/model.joblib")