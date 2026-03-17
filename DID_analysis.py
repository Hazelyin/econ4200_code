"""
US-China Trade War DID Analysis
==============================
Implements two Difference-in-Differences models:
  H1 (Baseline): Effect of trade war and COVID on tradable vs. non-tradable industries
  H2 (Heterogeneity): Differential effects by tariff exposure (high/medium vs. low)

Run: python analysis.py
Requires: pip install -r requirements.txt
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

from data_config import industry_class, normalize_industry_name, build_industry_lookup

# =============================================================================
# 1. LOAD AND RESHAPE DATA
# =============================================================================
file_path = 'Table.xlsx'
df_raw = pd.read_excel(file_path, header=[0, 1], skiprows=5)

line_col = df_raw.columns[0]
name_col = df_raw.columns[1]

# Convert line to numeric (coerce invalid/empty cells to NaN)
line_vals = pd.to_numeric(df_raw[line_col], errors='coerce')
# Keep only rows with valid line numbers (drop blank rows, subheaders, etc.)
valid_mask = line_vals.notna()
df_raw = df_raw.loc[valid_mask].copy()
df_raw['line'] = line_vals.loc[valid_mask].astype(int)
df_raw['industry'] = df_raw[name_col].astype(str)

df_raw = df_raw.drop(columns=[line_col, name_col])

# Flatten MultiIndex columns to quarter strings (e.g., 2013Q1)
# Skip 'line' and 'industry'; only rename year-quarter columns
new_columns = []
for col in df_raw.columns:
    # Skip our id columns (handle both plain names and MultiIndex tuples)
    if col in ('line', 'industry'):
        new_columns.append(col)
        continue
    if isinstance(col, tuple) and len(col) >= 1 and col[0] in ('line', 'industry'):
        new_columns.append(col[0])
        continue
    try:
        year, quarter = col
        year_str = str(int(float(year))) if pd.notna(year) else ''
        quarter_str = str(quarter) if pd.notna(quarter) else ''
        if year_str and quarter_str:
            new_columns.append(f"{year_str}{quarter_str}")
        else:
            new_columns.append(f"{year_str}_{quarter_str}")
    except (TypeError, ValueError):
        new_columns.append(str(col))

df_raw.columns = new_columns

# Reshape to long format
df_long = df_raw.melt(
    id_vars=['line', 'industry'],
    var_name='quarter',
    value_name='rva'
)

df_long['quarter_period'] = pd.PeriodIndex(df_long['quarter'], freq='Q')
df_long = df_long.sort_values(['line', 'quarter_period'])
df_long = df_long.dropna(subset=['rva']).copy()

# =============================================================================
# 2. ASSIGN EXPOSURE GROUPS FROM industry_class (by industry name)
# =============================================================================
lookup = build_industry_lookup()

def get_classification(row):
    name_norm = normalize_industry_name(row['industry'])
    # Exact match first
    if name_norm in lookup:
        return lookup[name_norm]
    # Try case-insensitive match
    for k, v in lookup.items():
        if k.lower() == name_norm.lower():
            return v
    return (None, None)

df_long['classification'] = df_long.apply(get_classification, axis=1)
df_long['tradable'] = df_long['classification'].apply(lambda x: x[0] if x else None)
df_long['exposure'] = df_long['classification'].apply(lambda x: x[1] if x else None)

# Exclude aggregate rows (tradable is None)
df_long = df_long[df_long['tradable'].notna()].copy()

# Validation: report unmatched industries (if any)
data_industries = set(normalize_industry_name(n) for n in df_long['industry'].unique())
class_industries = set(lookup.keys())
unmatched = data_industries - class_industries
if unmatched:
    print("Note: The following industries in the data were not in industry_class and were excluded:")
    for u in sorted(unmatched):
        print(f"  - {u}")
    print()

# Convert to numeric for regression
df_long['tradable'] = df_long['tradable'].astype(int)

# =============================================================================
# 3. TIME INDICATORS AND INTERACTION TERMS
# =============================================================================
# Post_t: 1 for quarters after 2018Q3 tariffs; 0 otherwise
# COVID_t: 1 for quarters from 2020Q1 onward
post_start = pd.Period('2018Q3', freq='Q')
covid_start = pd.Period('2020Q1', freq='Q')

df_long['post'] = (df_long['quarter_period'] >= post_start).astype(int)
df_long['covid'] = (df_long['quarter_period'] >= covid_start).astype(int)

# Baseline model: Tradable_i × Post_t, Tradable_i × COVID_t
df_long['tradable_post'] = df_long['tradable'] * df_long['post']
df_long['tradable_covid'] = df_long['tradable'] * df_long['covid']

# Heterogeneity model: High_i, Medium_i (Low is reference)
df_long['high_i'] = (df_long['exposure'] == 'high').astype(int)
df_long['medium_i'] = (df_long['exposure'] == 'medium').astype(int)
# low is reference: high_i=0, medium_i=0

df_long['high_post'] = df_long['high_i'] * df_long['post']
df_long['medium_post'] = df_long['medium_i'] * df_long['post']
df_long['high_covid'] = df_long['high_i'] * df_long['covid']
df_long['medium_covid'] = df_long['medium_i'] * df_long['covid']

# =============================================================================
# 4. CONTROLS (if available in Table.xlsx)
# =============================================================================
# The methodology includes γControls_it (time-varying industry characteristics).
# If Table.xlsx has additional columns (e.g., employment, output), add them here.
# For now we run without extra controls; add as needed.
control_cols = []  # e.g., ['employment', 'output'] if present

# =============================================================================
# 5. PANEL INDEX
# =============================================================================
# Use (industry identifier, time) for PanelOLS
# PanelOLS requires time to be numeric or date-like (not string)
df_long['industry_id'] = df_long.groupby('industry').ngroup()
df_long['time'] = df_long['quarter_period'].dt.to_timestamp()
df_long = df_long.set_index(['industry_id', 'time'])

# =============================================================================
# 6. BASELINE DID MODEL (H1)
# =============================================================================
# RV_A_it = β₀ + β(Tradable_i × Post_t) + θ(Tradable_i × COVID_t) + γControls + δ_i + λ_t + ε_it
# β = differential post-trade war effect on tradable industries
# θ = differential COVID impact on tradable industries

y = df_long['rva']
exog_cols = ['tradable_post', 'tradable_covid'] + control_cols
exog_baseline = df_long[exog_cols].copy()
exog_baseline = sm.add_constant(exog_baseline)

mod_baseline = PanelOLS(y, exog_baseline, entity_effects=True, time_effects=True)
res_baseline = mod_baseline.fit(cov_type='clustered', cluster_entity=True)

print("\n" + "=" * 60)
print("BASELINE DID MODEL (H1)")
print("=" * 60)
print("RV_A_it = β₀ + β(Tradable×Post) + θ(Tradable×COVID) + δ_i + λ_t + ε_it")
print("  β = differential post-trade war effect on tradable industries")
print("  θ = differential COVID impact on tradable industries")
print("=" * 60)
print(res_baseline)

# =============================================================================
# 7. HETEROGENEITY DID MODEL (H2)
# =============================================================================
# RV_A_it = β₀ + β_H(High×Post) + β_M(Medium×Post) + θ_H(High×COVID) + θ_M(Medium×COVID)
#         + γControls + δ_i + λ_t + ε_it
# Low-exposure tradable industries are the reference group.

exog_het_cols = ['high_post', 'medium_post', 'high_covid', 'medium_covid'] + control_cols
exog_het = df_long[exog_het_cols].copy()
exog_het = sm.add_constant(exog_het)

mod_het = PanelOLS(y, exog_het, entity_effects=True, time_effects=True)
res_het = mod_het.fit(cov_type='clustered', cluster_entity=True)

print("\n" + "=" * 60)
print("HETEROGENEITY DID MODEL (H2)")
print("=" * 60)
print("RV_A_it = β₀ + β_H(High×Post) + β_M(Medium×Post) + θ_H(High×COVID) + θ_M(Medium×COVID)")
print("         + δ_i + λ_t + ε_it")
print("  Reference group: low-exposure tradable industries")
print("  β_H = trade war effect on high vs. low exposure")
print("  β_M = trade war effect on medium vs. low exposure")
print("=" * 60)
print(res_het)

# =============================================================================
# 8. SAVE RESULTS
# =============================================================================
with open('results_baseline.txt', 'w') as f:
    f.write("BASELINE DID MODEL (H1)\n")
    f.write("=" * 60 + "\n")
    f.write(str(res_baseline))

with open('results_heterogeneity.txt', 'w') as f:
    f.write("HETEROGENEITY DID MODEL (H2)\n")
    f.write("=" * 60 + "\n")
    f.write(str(res_het))

print("\nResults saved to results_baseline.txt and results_heterogeneity.txt")

# =============================================================================
# 9. SUMMARY TABLE (optional)
# =============================================================================
print("\n" + "=" * 60)
print("SAMPLE SUMMARY")
print("=" * 60)
print(f"Industries: {df_long.index.get_level_values(0).nunique()}")
print(f"Quarters: {df_long.index.get_level_values(1).nunique()}")
print(f"Observations: {len(df_long)}")
n_trad = df_long.groupby(level=0)['tradable'].first().eq(1).sum()
n_non = df_long.groupby(level=0)['tradable'].first().eq(0).sum()
print(f"Tradable industries: {n_trad}")
print(f"Non-tradable (control): {n_non}")
