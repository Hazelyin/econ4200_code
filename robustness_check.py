"""
Robustness Check: Employment Effects
====================================
Replaces Real Value Added with industry-level employment as the outcome variable.
Same DID specification (baseline + heterogeneity) and tariff exposure classification.

Data: employment_control (non-tradable) and employment_treatment/{high,medium,low}
- Each CSV: observation_date (monthly) + value column(s)
- Monthly data averaged to quarterly
- If a sector has multiple files (e.g., part-time + full-time), add to AGGREGATIONS
  and they will be summed: AGGREGATIONS = {'Sector name': ['CES001', 'CES002']}
Run: python robustness_check.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

from data_config import industry_class
from fred_config import fred_map

TRADE_WAR_START = pd.Period('2018Q3', freq='Q')
COVID_START = pd.Period('2020Q1', freq='Q')
# Match RVA analysis date range
START_QUARTER = pd.Period('2013Q1', freq='Q')
END_QUARTER = pd.Period('2023Q4', freq='Q')

# Optional: map sector names to lists of series IDs to sum (parttime + fulltime, etc.)
# Add entries like {'Sector name': ['CES123', 'CES456']} to aggregate multiple series
AGGREGATIONS = {}

def load_employment_csv(path):
    """Load a single CSV, return (dates, values)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    date_col = [c for c in df.columns if 'date' in c.lower() or c == 'observation_date'][0]
    value_cols = [c for c in df.columns if c != date_col]
    df[date_col] = pd.to_datetime(df[date_col])
    if len(value_cols) > 1:
        df['employment'] = df[value_cols].sum(axis=1)
    else:
        df['employment'] = pd.to_numeric(df[value_cols[0]], errors='coerce')
    return df[[date_col, 'employment']].rename(columns={date_col: 'date'})


def monthly_to_quarterly(df):
    """Convert monthly to quarterly (average employment in quarter)."""
    df = df.copy()
    df['quarter'] = df['date'].dt.to_period('Q')
    return df.groupby('quarter')['employment'].mean().reset_index()


def build_series_meta():
    """
    Build mapping from CES series ID to (industry, tradable, exposure),
    using the RVA classification (industry_class) and the fred_map provided
    for the robustness check.
    Only industries present in industry_class and with tradable in {0,1}
    are used; others are skipped.
    """
    meta = {}
    for industry, series_id in fred_map.items():
        if industry not in industry_class:
            print(f"Warning: Industry '{industry}' in fred_map is not in industry_class; skipping for consistency with RVA sample.")
            continue
        tradable, exposure = industry_class[industry]
        if tradable is None:
            # Aggregate rows excluded from RVA should also be excluded here
            print(f"Note: Industry '{industry}' is aggregate (tradable=None) in industry_class; skipping.")
            continue
        meta[series_id] = {
            'industry': industry,
            'tradable': tradable,
            'exposure': exposure,
        }
    return meta


def find_series_path(series_id: str) -> Path | None:
    """
    Locate the CSV file for a given CES series ID anywhere under
    employment_control/ or employment_treatment/.
    """
    root_dirs = [Path('employment_control'), Path('employment_treatment')]
    for root in root_dirs:
        if not root.exists():
            continue
        for p in root.rglob('*.csv'):
            if p.stem.replace(' (1)', '').strip() == series_id:
                return p
    return None


def load_all_employment():
    """Load employment using fred_map + industry_class (whitelist-based)."""
    records = []
    meta = build_series_meta()

    for series_id, info in meta.items():
        path = find_series_path(series_id)
        if path is None:
            print(f"Warning: No CSV file found for series '{series_id}' (industry '{info['industry']}'); skipping.")
            continue
        try:
            df = load_employment_csv(path)
            df_q = monthly_to_quarterly(df)
            for _, row in df_q.iterrows():
                records.append({
                    'industry': info['industry'],
                    'tradable': info['tradable'],
                    'exposure': info['exposure'],
                    'quarter_period': row['quarter'],
                    'employment': row['employment'],
                })
        except Exception as e:
            print(f"Warning: Could not load {path} for series '{series_id}': {e}")

    df = pd.DataFrame(records)
    if len(df) == 0:
        raise ValueError("No employment data loaded. Check fred_map and employment_* CSV paths.")
    return df


def apply_aggregations(df):
    """If AGGREGATIONS is set, sum employment for sectors with multiple series."""
    if not AGGREGATIONS:
        return df

    all_agg_series = set()
    for series_list in AGGREGATIONS.values():
        all_agg_series.update(series_list)

    agg_records = []
    for sector, series_list in AGGREGATIONS.items():
        sub = df[df['industry'].apply(lambda x: any(s in str(x) for s in series_list))]
        if len(sub) > 0:
            summed = sub.groupby(['quarter_period', 'tradable', 'exposure'])['employment'].sum().reset_index()
            summed['industry'] = sector
            agg_records.append(summed)

    if agg_records:
        agg_df = pd.concat(agg_records, ignore_index=True)
        to_drop = df['industry'].apply(lambda x: any(s in str(x) for s in all_agg_series))
        df = df[~to_drop].copy()
        df = pd.concat([df, agg_df], ignore_index=True)

    return df


def main():
    print("Loading employment data...")
    df = load_all_employment()

    if AGGREGATIONS:
        df = apply_aggregations(df)

    df = df.dropna(subset=['employment'])
    df = df[df['employment'] > 0]

    # Restrict to same date range as RVA analysis
    df = df[(df['quarter_period'] >= START_QUARTER) & (df['quarter_period'] <= END_QUARTER)]

    print(f"Observations: {len(df)}, Industries: {df['industry'].nunique()}, Quarters: {df['quarter_period'].nunique()}")
    print(f"Date range: {df['quarter_period'].min()} to {df['quarter_period'].max()}")

    # Time indicators
    df['post'] = (df['quarter_period'] >= TRADE_WAR_START).astype(int)
    df['covid'] = (df['quarter_period'] >= COVID_START).astype(int)

    # Baseline: Tradable × Post, Tradable × COVID
    df['tradable_post'] = df['tradable'] * df['post']
    df['tradable_covid'] = df['tradable'] * df['post']

    # Fix: tradable_covid should be tradable * covid
    df['tradable_covid'] = df['tradable'] * df['covid']

    # Heterogeneity: High, Medium (Low reference)
    df['high_i'] = (df['exposure'] == 'high').astype(int)
    df['medium_i'] = (df['exposure'] == 'medium').astype(int)
    df['high_post'] = df['high_i'] * df['post']
    df['medium_post'] = df['medium_i'] * df['post']
    df['high_covid'] = df['high_i'] * df['covid']
    df['medium_covid'] = df['medium_i'] * df['covid']

    # Panel index
    df['industry_id'] = df.groupby('industry').ngroup()
    df['time'] = df['quarter_period'].dt.to_timestamp()
    df = df.set_index(['industry_id', 'time'])

    y = df['employment']
    control_cols = []

    # ========== BASELINE DID (H1) ==========
    exog_baseline = df[['tradable_post', 'tradable_covid'] + control_cols].copy()
    exog_baseline = sm.add_constant(exog_baseline)

    mod_baseline = PanelOLS(y, exog_baseline, entity_effects=True, time_effects=True)
    res_baseline = mod_baseline.fit(cov_type='clustered', cluster_entity=True)

    print("\n" + "=" * 70)
    print("ROBUSTNESS CHECK: EMPLOYMENT EFFECTS")
    print("=" * 70)
    print("\n--- BASELINE DID MODEL (H1) ---")
    print("Employment_it = β₀ + β(Tradable×Post) + θ(Tradable×COVID) + δ_i + λ_t + ε_it")
    print("\n")
    print(res_baseline)

    # ========== HETEROGENEITY DID (H2) ==========
    exog_het = df[['high_post', 'medium_post', 'high_covid', 'medium_covid'] + control_cols].copy()
    exog_het = sm.add_constant(exog_het)

    mod_het = PanelOLS(y, exog_het, entity_effects=True, time_effects=True)
    res_het = mod_het.fit(cov_type='clustered', cluster_entity=True)

    print("\n--- HETEROGENEITY DID MODEL (H2) ---")
    print("Employment_it = β₀ + β_H(High×Post) + β_M(Medium×Post) + θ_H(High×COVID) + θ_M(Medium×COVID)")
    print("                + δ_i + λ_t + ε_it")
    print("  Reference: low-exposure tradable industries")
    print("\n")
    print(res_het)

    # Save results
    with open('results_robustness_baseline.txt', 'w') as f:
        f.write("ROBUSTNESS CHECK - EMPLOYMENT (BASELINE)\n")
        f.write("=" * 60 + "\n")
        f.write(str(res_baseline))

    with open('results_robustness_heterogeneity.txt', 'w') as f:
        f.write("ROBUSTNESS CHECK - EMPLOYMENT (HETEROGENEITY)\n")
        f.write("=" * 60 + "\n")
        f.write(str(res_het))

    print("\nResults saved to results_robustness_baseline.txt and results_robustness_heterogeneity.txt")

    # Summary
    n_trad = df.groupby(level=0)['tradable'].first().eq(1).sum()
    n_non = df.groupby(level=0)['tradable'].first().eq(0).sum()
    print(f"\nIndustries: {df.index.get_level_values(0).nunique()} (tradable: {n_trad}, non-tradable: {n_non})")


if __name__ == '__main__':
    main()
