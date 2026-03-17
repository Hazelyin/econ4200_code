"""
US-China Trade War DID Analysis — Rolling Heterogeneity Over Time
=================================================================

Purpose: investigate why the medium-exposure group shows a larger
effect than the high-exposure group by estimating the heterogeneity
DID model quarter-by-quarter over time.

For each end-quarter T from 2016Q1 to 2023Q4, we:
  1. Use the same preprocessing as DID_analysis.py (RVA, industry_class).
  2. Estimate the heterogeneity DID:
       RV_A_it = β₀
                 + β_H (High_i × Post_t)
                 + β_M (Medium_i × Post_t)
                 + θ_H (High_i × COVID_t)
                 + θ_M (Medium_i × COVID_t)
                 + δ_i + λ_t + ε_it
     where Post_t and COVID_t are defined as in the main analysis.
  4. Store β_H(T), β_M(T) and their standard errors and p-values.

Output:
  - rolling_het_results.csv : one row per end-quarter with β_H, β_M.
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

from data_config import normalize_industry_name, build_industry_lookup


def load_and_preprocess():
    """Replicate DID_analysis.py preprocessing and return df_long (panel)."""
    file_path = "Table.xlsx"
    df_raw = pd.read_excel(file_path, header=[0, 1], skiprows=5)

    line_col = df_raw.columns[0]
    name_col = df_raw.columns[1]

    line_vals = pd.to_numeric(df_raw[line_col], errors="coerce")
    valid_mask = line_vals.notna()
    df_raw = df_raw.loc[valid_mask].copy()
    df_raw["line"] = line_vals.loc[valid_mask].astype(int)
    df_raw["industry"] = df_raw[name_col].astype(str)
    df_raw = df_raw.drop(columns=[line_col, name_col])

    new_columns = []
    for col in df_raw.columns:
        if col in ("line", "industry"):
            new_columns.append(col)
            continue
        if isinstance(col, tuple) and len(col) >= 1 and col[0] in ("line", "industry"):
            new_columns.append(col[0])
            continue
        try:
            year, quarter = col
            year_str = str(int(float(year))) if pd.notna(year) else ""
            quarter_str = str(quarter) if pd.notna(quarter) else ""
            if year_str and quarter_str:
                new_columns.append(f"{year_str}{quarter_str}")
            else:
                new_columns.append(f"{year_str}_{quarter_str}")
        except (TypeError, ValueError):
            new_columns.append(str(col))

    df_raw.columns = new_columns

    df_long = df_raw.melt(
        id_vars=["line", "industry"], var_name="quarter", value_name="rva"
    )
    df_long["quarter_period"] = pd.PeriodIndex(df_long["quarter"], freq="Q")
    df_long = df_long.sort_values(["line", "quarter_period"])
    df_long = df_long.dropna(subset=["rva"]).copy()

    lookup = build_industry_lookup()

    def get_classification(row):
        name_norm = normalize_industry_name(row["industry"])
        if name_norm in lookup:
            return lookup[name_norm]
        for k, v in lookup.items():
            if k.lower() == name_norm.lower():
                return v
        return (None, None)

    df_long["classification"] = df_long.apply(get_classification, axis=1)
    df_long["tradable"] = df_long["classification"].apply(lambda x: x[0] if x else None)
    df_long["exposure"] = df_long["classification"].apply(lambda x: x[1] if x else None)

    # Drop aggregates / unmatched (tradable is None)
    df_long = df_long[df_long["tradable"].notna()].copy()
    df_long["tradable"] = df_long["tradable"].astype(int)

    # Time indicators
    post_start = pd.Period("2018Q3", freq="Q")
    covid_start = pd.Period("2020Q1", freq="Q")
    df_long["post"] = (df_long["quarter_period"] >= post_start).astype(int)
    df_long["covid"] = (df_long["quarter_period"] >= covid_start).astype(int)

    # Heterogeneity interactions (same as DID_analysis.py)
    df_long["high_i"] = (df_long["exposure"] == "high").astype(int)
    df_long["medium_i"] = (df_long["exposure"] == "medium").astype(int)
    df_long["high_post"] = df_long["high_i"] * df_long["post"]
    df_long["medium_post"] = df_long["medium_i"] * df_long["post"]
    df_long["high_covid"] = df_long["high_i"] * df_long["covid"]
    df_long["medium_covid"] = df_long["medium_i"] * df_long["covid"]

    # Panel index
    df_long["industry_id"] = df_long.groupby("industry").ngroup()
    df_long["time"] = df_long["quarter_period"].dt.to_timestamp()
    df_long = df_long.set_index(["industry_id", "time"])

    return df_long


def run_rolling_heterogeneity(df_long):
    """
    For each end-quarter T from 2016Q1 to 2023Q4, estimate the
    heterogeneity DID model on data with quarter_period <= T.
    """
    results = []

    all_quarters = sorted(df_long["quarter_period"].unique())
    start = pd.Period("2016Q1", freq="Q")
    end = pd.Period("2023Q4", freq="Q")
    selected_quarters = [q for q in all_quarters if start <= q <= end]

    y_full = df_long["rva"]

    for q in selected_quarters:
        sub = df_long[df_long["quarter_period"] <= q].copy()
        if sub["high_i"].sum() == 0 or sub["medium_i"].sum() == 0:
            # Not enough variation yet; skip
            continue

        # Keep only regressors that have variation in this window to avoid rank issues
        base_cols = ["high_post", "medium_post", "high_covid", "medium_covid"]
        exog_cols = [c for c in base_cols if sub[c].var() > 0]
        if not exog_cols:
            continue

        exog = sub[exog_cols].copy()
        exog = sm.add_constant(exog)

        y = y_full.loc[sub.index]

        mod = PanelOLS(y, exog, entity_effects=True, time_effects=True, check_rank=False)
        res = mod.fit(cov_type="clustered", cluster_entity=True)

        params = res.params
        bse = res.std_errors
        pvalues = res.pvalues

        results.append(
            {
                "end_quarter": str(q),
                "beta_H": params.get("high_post", np.nan),
                "se_H": bse.get("high_post", np.nan),
                "p_H": pvalues.get("high_post", np.nan),
                "beta_M": params.get("medium_post", np.nan),
                "se_M": bse.get("medium_post", np.nan),
                "p_M": pvalues.get("medium_post", np.nan),
            }
        )

    return pd.DataFrame(results)


def main():
    print("Loading and preprocessing RVA data (same as DID_analysis.py)...")
    df_long = load_and_preprocess()
    print(
        f"Prepared panel: industries={df_long.index.get_level_values(0).nunique()}, "
        f"quarters={df_long['quarter_period'].nunique()}, obs={len(df_long)}"
    )

    print("Running rolling heterogeneity DID from 2016Q1 to 2023Q4...")
    df_roll = run_rolling_heterogeneity(df_long)
    df_roll = df_roll.sort_values("end_quarter")
    df_roll.to_csv("rolling_het_results.csv", index=False)

    print("\nRolling heterogeneity results (last few quarters):")
    print(df_roll.tail().to_string(index=False))


if __name__ == "__main__":
    main()

