"""
Descriptive Analysis (Group-Level): RVA by Tariff Exposure
==========================================================

Implements a three-step descriptive analysis commonly used in DiD papers:

Step 1 — Summary statistics (overall picture)
  - Overall mean / sd / min / max of RVA
  - Mean quarterly RVA growth pre- vs post-trade war

Step 2 — Group comparison (by exposure group)
  - Average quarterly RVA growth for low / medium / high exposure industries
    in pre-trade-war vs post-trade-war windows

Step 3 — Time trend visualization
  - Plot average RVA over time by exposure group (High, Medium, Low)
  - Both in levels and indexed to 2017=100

Run: python descriptive_analysis_groups.py
"""

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from data_config import normalize_industry_name, build_industry_lookup

TRADE_WAR_START = pd.Period("2018Q3", freq="Q")

# Pre: 2013Q1–2018Q2, Post: 2018Q3–2019Q4 (pre-COVID)
PRE_START = pd.Period("2013Q1", freq="Q")
PRE_END = pd.Period("2018Q2", freq="Q")
POST_START = pd.Period("2018Q3", freq="Q")
POST_END = pd.Period("2019Q4", freq="Q")

BASE_INDEX_YEAR = 2017  # for index = 2017 = 100

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    """Load Table.xlsx and reshape to long format: (industry, quarter, rva)."""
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
        id_vars=["line", "industry"],
        var_name="quarter",
        value_name="rva",
    )
    df_long["quarter_period"] = pd.PeriodIndex(df_long["quarter"], freq="Q")
    df_long = df_long.sort_values(["industry", "quarter_period"])
    df_long = df_long.dropna(subset=["rva"]).copy()

    return df_long


def assign_exposure(df: pd.DataFrame) -> pd.DataFrame:
    """Assign exposure group (high, medium, low, control) using data_config.industry_class."""
    lookup = build_industry_lookup()

    def get_class(row):
        n = normalize_industry_name(row["industry"])
        if n in lookup:
            return lookup[n]
        for k, v in lookup.items():
            if k.lower() == n.lower():
                return v
        return (None, None)

    df = df.copy()
    df["classification"] = df.apply(get_class, axis=1)
    df["tradable"] = df["classification"].apply(lambda x: x[0] if x else None)
    df["exposure"] = df["classification"].apply(lambda x: x[1] if x else None)

    # Drop aggregates (tradable is None)
    df = df[df["tradable"].notna()].copy()

    df["tradable"] = df["tradable"].astype(int)
    df["exposure_group"] = df["exposure"].fillna("control")
    return df


def add_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Add quarterly log growth of RVA at the industry level."""
    df = df.copy()
    # Ensure numeric and positive before taking logs
    df["rva"] = pd.to_numeric(df["rva"], errors="coerce")
    df = df[df["rva"] > 0].copy()
    df["log_rva"] = np.log(df["rva"])
    df = df.sort_values(["industry", "quarter_period"])
    df["growth"] = df.groupby("industry")["log_rva"].diff()
    return df


def step1_summary_stats(df: pd.DataFrame):
    """Print overall summary statistics and average growth pre/post trade war."""
    print("\n" + "=" * 70)
    print("STEP 1 — SUMMARY STATISTICS (OVERALL)")
    print("=" * 70)

    # Core RVA stats
    desc = df["rva"].describe()[["mean", "std", "min", "max"]]
    print("\nReal Value Added (RVA) — overall:")
    print(desc.to_frame("RVA").T.round(2).to_string())

    # Growth stats (if available)
    if "growth" in df.columns:
        pre = df[(df["quarter_period"] >= PRE_START) & (df["quarter_period"] <= PRE_END)]
        post = df[(df["quarter_period"] >= POST_START) & (df["quarter_period"] <= POST_END)]
        pre_mean = pre["growth"].mean()
        post_mean = post["growth"].mean()
        print("\nAverage quarterly RVA growth (log-diff):")
        print(f"  Pre-trade war  ({PRE_START}–{PRE_END}):  {pre_mean:.4f}")
        print(f"  Post-trade war ({POST_START}–{POST_END}): {post_mean:.4f}")

    # Exposure distribution (by industry)
    print("\nExposure classification (number of industries):")
    n_ind = df.groupby("exposure_group")["industry"].nunique()
    print(n_ind.sort_index().to_string())


def step2_group_comparison(df: pd.DataFrame):
    """Compute avg quarterly RVA growth by exposure group, pre vs post."""
    print("\n" + "=" * 70)
    print("STEP 2 — GROUP COMPARISON (GROWTH PRE VS POST)")
    print("=" * 70)

    pre = df[(df["quarter_period"] >= PRE_START) & (df["quarter_period"] <= PRE_END)]
    post = df[(df["quarter_period"] >= POST_START) & (df["quarter_period"] <= POST_END)]

    group_pre = pre.groupby("exposure_group")["growth"].mean()
    group_post = post.groupby("exposure_group")["growth"].mean()

    table = pd.concat([group_pre, group_post], axis=1)
    table.columns = ["pre_mean_growth", "post_mean_growth"]
    table = table.loc[["low", "medium", "high"]]  # order

    print("\nAverage quarterly log RVA growth by exposure group:")
    print(table.round(4).to_string())


def step3_time_trends(df: pd.DataFrame):
    """Plot average RVA over time by exposure group (High, Medium, Low)."""
    print("\n" + "=" * 70)
    print("STEP 3 — TIME TREND VISUALIZATION")
    print("=" * 70)

    # Aggregate average RVA by quarter and exposure group
    agg = (
        df.groupby(["quarter_period", "exposure_group"])["rva"]
        .mean()
        .reset_index()
    )
    agg["date"] = agg["quarter_period"].dt.to_timestamp()

    # Levels
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"high": "#e74c3c", "medium": "#f39c12", "low": "#27ae60"}
    for group in ["high", "medium", "low"]:
        sub = agg[agg["exposure_group"] == group].sort_values("date")
        if len(sub) == 0:
            continue
        ax.plot(
            sub["date"],
            sub["rva"],
            label=f"{group.capitalize()} exposure",
            color=colors.get(group, "gray"),
            linewidth=2,
        )

    ax.axvline(pd.Period("2018Q3", freq="Q").to_timestamp(), color="red", linestyle="--", alpha=0.7, label="Trade war start (2018Q3)")
    ax.set_ylabel("Average Real Value Added")
    ax.set_xlabel("Quarter")
    ax.set_title("Average RVA by Tariff Exposure Group (Levels)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out1 = OUTPUT_DIR / "rva_trend_levels_by_exposure.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out1}")

    # Index = 2017 average = 100
    agg["year"] = agg["quarter_period"].dt.year
    base = (
        agg[agg["year"] == BASE_INDEX_YEAR]
        .groupby("exposure_group")["rva"]
        .mean()
        .rename("base_rva")
    )
    agg = agg.merge(base, on="exposure_group", how="left")
    agg["rva_index"] = 100 * agg["rva"] / agg["base_rva"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for group in ["high", "medium", "low"]:
        sub = agg[agg["exposure_group"] == group].sort_values("date")
        if len(sub) == 0:
            continue
        ax.plot(
            sub["date"],
            sub["rva_index"],
            label=f"{group.capitalize()} exposure",
            color=colors.get(group, "gray"),
            linewidth=2,
        )

    ax.axvline(pd.Period("2018Q3", freq="Q").to_timestamp(), color="red", linestyle="--", alpha=0.7)
    ax.axhline(100, color="black", linestyle="-", alpha=0.3)
    ax.set_ylabel(f"RVA Index (base year {BASE_INDEX_YEAR} = 100)")
    ax.set_xlabel("Quarter")
    ax.set_title("Average RVA by Tariff Exposure Group (Index)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out2 = OUTPUT_DIR / "rva_trend_index_by_exposure.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out2}")


def main():
    print("Loading data...")
    df = load_data()
    df = assign_exposure(df)
    df = add_growth(df)

    print(
        f"Industries: {df['industry'].nunique()}, "
        f"Quarters: {df['quarter_period'].nunique()}, "
        f"Observations: {len(df)}"
    )

    step1_summary_stats(df)
    step2_group_comparison(df)
    step3_time_trends(df)

    print("\nDescriptive group-level analysis complete.")


if __name__ == "__main__":
    main()

