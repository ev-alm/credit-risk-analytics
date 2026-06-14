import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("Task 3 and 4_Loan_Data.csv")

# Assume columns
fico_col = None
default_col = None

for col in df.columns:
    if "fico" in col.lower():
        fico_col = col
    if "default" in col.lower():
        default_col = col

# Fallback
if fico_col is None:
    fico_col = df.columns[0]
if default_col is None:
    default_col = df.columns[-1]

# ==============================
# 1. CREATE BUCKETS
# ==============================
def create_fico_buckets(df, n_buckets=5):
    
    df = df.copy()
    
    # Create quantile buckets
    df['bucket'], bins = pd.qcut(df[fico_col], q=n_buckets, retbins=True, duplicates='drop')
    
    return df, bins

# ==============================
# 2. CALCULATE PD PER BUCKET
# ==============================
def calculate_pd(df):
    
    grouped = df.groupby('bucket')[default_col].agg(['count', 'sum'])
    
    grouped['PD'] = grouped['sum'] / grouped['count']
    
    return grouped

# ==============================
# 3. MAP FICO → RATING
# ==============================
def assign_rating(df):
    
    # Sort buckets (higher FICO = better → lower risk)
    df = df.sort_values(by='bucket')
    
    bucket_order = df['bucket'].unique()
    
    rating_map = {}
    
    for i, bucket in enumerate(bucket_order):
        rating_map[bucket] = i + 1   # 1 = best
    
    df['rating'] = df['bucket'].map(rating_map)
    
    return df, rating_map

# ==============================
# 4. RUN PIPELINE
# ==============================
df_bucketed, bins = create_fico_buckets(df, n_buckets=5)

pd_table = calculate_pd(df_bucketed)

df_final, rating_map = assign_rating(df_bucketed)

# ==============================
# OUTPUT
# ==============================
print("Bucket Boundaries:", bins)
print("\nPD per Bucket:\n", pd_table)
print("\nSample Mapping:\n", df_final[[fico_col, 'bucket', 'rating']].head())