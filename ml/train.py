import pandas as pd
import numpy as np
import mlflow
import mlflow.pyfunc
import os
import json
import warnings
warnings.filterwarnings("ignore")

from autots import AutoTS

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_PATH      = "data/cash_flow_clean.csv"
FORECAST_MONTHS = 6          # how many months ahead to forecast
TARGET_COLUMN   = "net_cashflow"
EXPERIMENT_NAME = "CashFlow_Forecasting"

# ── CUSTOM MLFLOW WRAPPER ─────────────────────────────────────────────────────
# AutoTS doesn't support MLflow autologging so we wrap it manually
class AutoTSWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model, last_date, forecast_months):
        self.model          = model
        self.last_date      = last_date
        self.forecast_months = forecast_months

    def predict(self, context, model_input):
        forecast = self.model.predict()
        df = forecast.forecast.reset_index()
        df.columns = ["ds", "forecast"]
        return df

# ── MAIN TRAINING FUNCTION ────────────────────────────────────────────────────
def train():
    print("📂 Loading clean data...")
    df = pd.read_csv(INPUT_PATH, parse_dates=["ds"])
    print(f"   Months available : {len(df)}")
    print(f"   Target column    : {TARGET_COLUMN}")

    # Prepare series for AutoTS (needs date + value columns)
    series = df[["ds", TARGET_COLUMN]].copy()
    series = series.rename(columns={"ds": "datetime", TARGET_COLUMN: "value"})

    print(f"\n🧠 Training AutoTS model...")
    print(f"   Forecasting {FORECAST_MONTHS} months ahead...")

    # ── AUTOTS MODEL ──────────────────────────────────────────────────────────
    model = AutoTS(
        forecast_length       = FORECAST_MONTHS,
        frequency             = "MS",           # Month Start
        prediction_interval   = 0.95,
        ensemble              = "simple",
        model_list            = "fast",         # faster training for beginners
        transformer_list      = "fast",
        drop_most_recent      = 1,
        max_generations       = 3,
        num_validations       = 2,
        validation_method     = "backwards",
        n_jobs                = 1,
        verbose               = 0,
    )

    model = model.fit(series, date_col="datetime", value_col="value", id_col=None)

    # ── GET FORECAST ──────────────────────────────────────────────────────────
    forecast_obj    = model.predict()
    forecast_df     = forecast_obj.forecast.reset_index()
    forecast_df.columns = ["ds", "forecast"]
    forecast_df["ds"]   = pd.to_datetime(forecast_df["ds"])

    upper_df = forecast_obj.upper_forecast.reset_index()
    lower_df = forecast_obj.lower_forecast.reset_index()
    upper_df.columns = ["ds", "upper"]
    lower_df.columns = ["ds", "lower"]

    forecast_df = forecast_df.merge(upper_df, on="ds").merge(lower_df, on="ds")
    forecast_df = forecast_df.round(2)

    print(f"\n📈 Forecast results:")
    print(forecast_df.to_string(index=False))

    # ── MLFLOW LOGGING ────────────────────────────────────────────────────────
    os.makedirs("ml", exist_ok=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="AutoTS_CashFlow_Run") as run:
        # Log parameters
        mlflow.log_param("forecast_months",  FORECAST_MONTHS)
        mlflow.log_param("target_column",    TARGET_COLUMN)
        mlflow.log_param("model_list",       "fast")
        mlflow.log_param("best_model",       str(model.best_model_name))
        mlflow.log_param("frequency",        "MS")

        # Log metrics
        best_score = model.best_model_score if hasattr(model, "best_model_score") else None
        if best_score is not None:
            mlflow.log_metric("best_smape", round(float(best_score), 4))

        mlflow.log_metric("forecast_mean",   round(float(forecast_df["forecast"].mean()), 2))
        mlflow.log_metric("forecast_max",    round(float(forecast_df["forecast"].max()), 2))
        mlflow.log_metric("forecast_min",    round(float(forecast_df["forecast"].min()), 2))

        # Save forecast CSV as artifact
        forecast_path = "data/forecast_results.csv"
        forecast_df.to_csv(forecast_path, index=False)
        mlflow.log_artifact(forecast_path)

        # Log the wrapped model
        wrapper = AutoTSWrapper(model, df["ds"].max(), FORECAST_MONTHS)
        mlflow.pyfunc.log_model(
            artifact_path = "autots_model",
            python_model  = wrapper,
        )

        run_id = run.info.run_id

    print(f"\n✅ Model logged to MLflow!")
    print(f"   Experiment : {EXPERIMENT_NAME}")
    print(f"   Run ID     : {run_id}")
    print(f"   Best model : {model.best_model_name}")
    print(f"\n✅ Forecast saved → 'data/forecast_results.csv'")
    print(f"\n💡 To view MLflow UI run:")
    print(f"   mlflow ui")
    print(f"   Then open: http://127.0.0.1:5000")

if __name__ == "__main__":
    train()
