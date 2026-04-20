import pandas as pd
import os

INPUT_PATH  = "data/cash_flow_raw.csv"
OUTPUT_PATH = "data/cash_flow_clean.csv"

def preprocess():
    print("🔄 Loading raw data...")
    df = pd.read_csv(INPUT_PATH)
    print(f"   Raw records      : {len(df)}")
    print(f"   Null dates       : {df['POSTING_DATE'].isnull().sum()}")
    print(f"   Null amounts     : {df['AMOUNT'].isnull().sum()}")

    # ── STEP 1: Drop rows with null posting dates or amounts ──────────────────
    df = df.dropna(subset=["POSTING_DATE", "AMOUNT"])
    print(f"\n✅ After dropping nulls : {len(df)} records remain")

    # ── STEP 2: Parse and validate dates ──────────────────────────────────────
    df["POSTING_DATE"] = pd.to_datetime(df["POSTING_DATE"], errors="coerce")
    df = df.dropna(subset=["POSTING_DATE"])
    print(f"✅ After fixing dates   : {len(df)} records remain")

    # ── STEP 3: Separate Inflows and Outflows ─────────────────────────────────
    df_inflow  = df[df["FLOW_TYPE"] == "Inflow"].copy()
    df_outflow = df[df["FLOW_TYPE"] == "Outflow"].copy()

    # ── STEP 4: Floor date to month (aggregate by month) ──────────────────────
    df_inflow["MONTH"]  = df_inflow["POSTING_DATE"].dt.to_period("M").dt.to_timestamp()
    df_outflow["MONTH"] = df_outflow["POSTING_DATE"].dt.to_period("M").dt.to_timestamp()

    # ── STEP 5: Group by month and sum amounts ────────────────────────────────
    inflow_monthly  = df_inflow.groupby("MONTH")["AMOUNT"].sum().reset_index()
    outflow_monthly = df_outflow.groupby("MONTH")["AMOUNT"].sum().reset_index()

    inflow_monthly.columns  = ["ds", "inflow"]
    outflow_monthly.columns = ["ds", "outflow"]

    # ── STEP 6: Merge and compute net cash flow ───────────────────────────────
    monthly = pd.merge(inflow_monthly, outflow_monthly, on="ds", how="outer").fillna(0)
    monthly = monthly.sort_values("ds").reset_index(drop=True)
    monthly["net_cashflow"] = monthly["inflow"] - monthly["outflow"]

    # ── STEP 7: Fill any missing months (continuous time series) ──────────────
    full_range = pd.date_range(start=monthly["ds"].min(),
                               end=monthly["ds"].max(), freq="MS")
    monthly = monthly.set_index("ds").reindex(full_range).fillna(0).reset_index()
    monthly.rename(columns={"index": "ds"}, inplace=True)

    # ── STEP 8: Round values ──────────────────────────────────────────────────
    monthly["inflow"]       = monthly["inflow"].round(2)
    monthly["outflow"]      = monthly["outflow"].round(2)
    monthly["net_cashflow"] = monthly["net_cashflow"].round(2)

    # ── SAVE ──────────────────────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)
    monthly.to_csv(OUTPUT_PATH, index=False)

    print(f"\n📊 Monthly time series created:")
    print(f"   Rows (months)    : {len(monthly)}")
    print(f"   Date range       : {monthly['ds'].min()} → {monthly['ds'].max()}")
    print(f"   Avg monthly inflow  : ${monthly['inflow'].mean():,.2f}")
    print(f"   Avg monthly outflow : ${monthly['outflow'].mean():,.2f}")
    print(f"   Avg net cash flow   : ${monthly['net_cashflow'].mean():,.2f}")
    print(f"\n✅ Clean data saved → '{OUTPUT_PATH}'")
    print(monthly.tail(6).to_string(index=False))

if __name__ == "__main__":
    preprocess()