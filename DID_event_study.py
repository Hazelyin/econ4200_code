"""
US-China Trade War DID — Event-Study (Quarter-Specific Effects)
==============================================================

Goal
----
Estimate quarter-specific differences for high- and medium-exposure industries
relative to the reference quarter (default: 2018Q2), using the same RVA data
pipeline and fixed effects structure as the current heterogeneity DID.

Model (with industry FE and time FE)
-----------------------------------
RVA_it = α
         + Σ_{t≠t0} β_H(t) [High_i × 1(q=t)]
         + Σ_{t≠t0} β_M(t) [Medium_i × 1(q=t)]
         + δ_i + λ_t + ε_it

Notes
-----
- We keep the sample definition and exposure assignment exactly as in DID_analysis.py
  (via data_config.industry_class and name matching).
- With time fixed effects, we include only the interaction terms (no raw quarter dummies).
- Reference quarter t0 is omitted for both High and Medium interactions.

Outputs
-------
- event_study_results.csv : quarter-by-quarter β_H(t), β_M(t) with SEs and p-values
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import statsmodels.api as sm

from data_config import normalize_industry_name, build_industry_lookup


REF_QUARTER = pd.Period("2018Q2", freq="Q")   # reference quarter (omitted)
START_QUARTER = pd.Period("2016Q1", freq="Q")
END_QUARTER = pd.Period("2023Q4", freq="Q")


def load_and_preprocess():
    """Replicate DID_analysis.py preprocessing and return a panel df (with FE-ready index)."""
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

    df_long = df_raw.melt(id_vars=["line", "industry"], var_name="quarter", value_name="rva")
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

    # Drop aggregates / unmatched (strict whitelist behavior via industry_class keys)
    df_long = df_long[df_long["tradable"].notna()].copy()
    df_long["tradable"] = df_long["tradable"].astype(int)

    # Exposure indicators (same as DID_analysis.py heterogeneity)
    df_long["high_i"] = (df_long["exposure"] == "high").astype(int)
    df_long["medium_i"] = (df_long["exposure"] == "medium").astype(int)

    # Panel index
    df_long["industry_id"] = df_long.groupby("industry").ngroup()
    df_long["time"] = df_long["quarter_period"].dt.to_timestamp()
    df_long = df_long.set_index(["industry_id", "time"])

    return df_long


def build_event_study_design(df_long: pd.DataFrame):
    """
    Build quarter-specific interaction regressors:
      high_q_<YYYYQ#> = high_i × 1[q=<YYYYQ#>]
      med_q_<YYYYQ#>  = medium_i × 1[q=<YYYYQ#>]
    for quarters START_QUARTER..END_QUARTER excluding REF_QUARTER.
    """
    df = df_long.copy()

    quarters = sorted(df["quarter_period"].unique())
    quarters = [q for q in quarters if START_QUARTER <= q <= END_QUARTER]

    # ensure reference quarter exists in data (otherwise results are hard to interpret)
    if REF_QUARTER not in set(quarters):
        raise ValueError(f"Reference quarter {REF_QUARTER} not present in data range.")

    used_quarters = [q for q in quarters if q != REF_QUARTER]

    exog = pd.DataFrame(index=df.index)
    for q in used_quarters:
        q_str = str(q)  # e.g. '2018Q3'
        is_q = (df["quarter_period"] == q).astype(int)
        exog[f"high_{q_str}"] = df["high_i"] * is_q
        exog[f"medium_{q_str}"] = df["medium_i"] * is_q

    exog = sm.add_constant(exog)
    return used_quarters, exog


def main():
    print("Loading and preprocessing RVA data (same as DID_analysis.py)...")
    df_long = load_and_preprocess()
    print(
        f"Prepared panel: industries={df_long.index.get_level_values(0).nunique()}, "
        f"quarters={df_long['quarter_period'].nunique()}, obs={len(df_long)}"
    )

    print(f"Building event-study design (reference quarter: {REF_QUARTER})...")
    used_quarters, exog = build_event_study_design(df_long)

    y = df_long["rva"]
    mod = PanelOLS(y, exog, entity_effects=True, time_effects=True, check_rank=False)
    res = mod.fit(cov_type="clustered", cluster_entity=True)

    print("\nEvent-study regression completed. Extracting coefficients...")

    rows = []
    for q in used_quarters:
        q_str = str(q)
        name_h = f"high_{q_str}"
        name_m = f"medium_{q_str}"
        rows.append(
            {
                "quarter": q_str,
                "beta_H": float(res.params.get(name_h, np.nan)),
                "se_H": float(res.std_errors.get(name_h, np.nan)),
                "p_H": float(res.pvalues.get(name_h, np.nan)),
                "beta_M": float(res.params.get(name_m, np.nan)),
                "se_M": float(res.std_errors.get(name_m, np.nan)),
                "p_M": float(res.pvalues.get(name_m, np.nan)),
            }
        )

    out = pd.DataFrame(rows).sort_values("quarter")
    out.to_csv("event_study_results.csv", index=False)

    print("\nSaved: event_study_results.csv")
    print("\nEvent-study results (around tariff start):")
    around = out[(out["quarter"] >= "2017Q1") & (out["quarter"] <= "2019Q4")]
    print(around.to_string(index=False))

    print("\nEvent-study results (last 5 quarters):")
    print(out.tail().to_string(index=False))


if __name__ == "__main__":
    main()

