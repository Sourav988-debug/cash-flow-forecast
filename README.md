# Cash Flow Forecasting ML Pipeline

**Student:** Sourav Kumar Singh | **Roll:** 2300125
**Program:** SAP Data/Analytics Engineer (C_BCBDC - SAP Certified Associate - SAP Business Data Cloud)

## Project Overview
An end-to-end SAP BDC-inspired ML forecasting solution that predicts 6-month cash flow using AutoTS, tracks experiments with MLflow, and visualizes results in a Streamlit dashboard.

## Architecture
SAP S/4HANA (simulated) -> Delta Share -> Data Prep -> AutoTS ML Model -> MLflow -> Streamlit Dashboard

## Tech Stack
- Python, Pandas, Faker
- AutoTS (multi-model forecasting)
- MLflow (experiment tracking)
- Streamlit + Plotly (dashboard)
- Delta Sharing Protocol (simulated)

## How to Run
### 1. Install dependencies
pip install -r requirements.txt

### 2. Generate Data
python generate_data.py

### 3. Run ML Pipeline
python ml/preprocess.py
python ml/train.py

### 4. Launch Dashboard
streamlit run app.py

### 5. Delta Share Simulation
python delta_share_sim.py

## Project Structure
cash_flow_forecast/
+-- data/                  # Generated CSV and forecast results
+-- ml/
¦   +-- preprocess.py      # Data cleaning pipeline
¦   +-- train.py           # AutoTS + MLflow training
+-- generate_data.py       # Synthetic SAP data generator
+-- app.py                 # Streamlit dashboard
+-- delta_share_sim.py     # Delta Share simulation
