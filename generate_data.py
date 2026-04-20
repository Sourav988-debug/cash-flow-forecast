import pandas as pd
import numpy as np
from faker import Faker
from datetime import date
import random
import os

fake = Faker()
np.random.seed(42)
random.seed(42)

# ── CONFIG ────────────────────────────────────────────────────────────────────
START_DATE    = date(2021, 1, 1)
END_DATE      = date(2024, 12, 31)
NUM_RECORDS   = 3000
OUTPUT_PATH   = "data/cash_flow_raw.csv"

# SAP-style reference data
COMPANY_CODES  = ["US01", "DE02", "IN03", "GB04"]
COST_CENTERS   = ["CC100", "CC200", "CC300", "CC400", "CC500"]
GL_ACCOUNTS    = ["100100", "200200", "300300", "400400", "500500"]
FLOW_TYPES     = ["Inflow", "Outflow"]
CURRENCIES     = ["USD", "EUR", "GBP", "INR"]

# ── GENERATE BASE DATA ────────────────────────────────────────────────────────
records = []

for _ in range(NUM_RECORDS):
    posting_date = fake.date_between(start_date=START_DATE, end_date=END_DATE)
    flow_type    = random.choice(FLOW_TYPES)

    # Seasonal pattern
    month = posting_date.month

    if flow_type == "Inflow":
        base_amount = np.random.lognormal(mean=9, sigma=1.2)
        if month in [10, 11, 12]:
            base_amount *= random.uniform(1.3, 1.8)
    else:
        base_amount = np.random.lognormal(mean=8.5, sigma=1.1)
        if month in [1, 2, 3]:
            base_amount *= random.uniform(1.2, 1.6)

    # Inject data issues
    posting_date_val = posting_date if random.random() > 0.03 else None
    amount_val       = round(base_amount, 2) if random.random() > 0.02 else None

    records.append({
        "POSTING_DATE"  : posting_date_val,
        "COMPANY_CODE"  : random.choice(COMPANY_CODES),
        "COST_CENTER"   : random.choice(COST_CENTERS),
        "GL_ACCOUNT"    : random.choice(GL_ACCOUNTS),
        "FLOW_TYPE"     : flow_type,
        "AMOUNT"        : amount_val,
        "CURRENCY"      : random.choice(CURRENCIES),
        "DOCUMENT_ID"   : fake.bothify(text="DOC-####-????").upper(),
        "CREATED_BY"    : fake.user_name(),
    })

# ── DATAFRAME ────────────────────────────────────────────────────────────────
df = pd.DataFrame(records)

# ✅ CRITICAL FIX: convert to datetime
df["POSTING_DATE"] = pd.to_datetime(df["POSTING_DATE"], errors="coerce")

# ── SAVE ──────────────────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# ── SAFE SUMMARY (no crash) ───────────────────────────────────────────────────
print(f"✅ Generated {len(df)} records → saved to '{OUTPUT_PATH}'")

print(f"\n📋 Sample rows:")
print(df.head(5).to_string(index=False))

print(f"\n📊 Data shape : {df.shape}")

# ✅ Safe date handling
if df["POSTING_DATE"].notna().any():
    min_date = df["POSTING_DATE"].min().date()
    max_date = df["POSTING_DATE"].max().date()
    print(f"📅 Date range : {min_date} → {max_date}")
else:
    print("📅 Date range : No valid dates")

print(f"💰 Flow types : {df['FLOW_TYPE'].value_counts().to_dict()}")
print(f"🏢 Companies  : {df['COMPANY_CODE'].unique().tolist()}")
print(f"⚠️  Null dates : {df['POSTING_DATE'].isnull().sum()}")
print(f"⚠️  Null amounts: {df['AMOUNT'].isnull().sum()}")