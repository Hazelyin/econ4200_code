"""
Descriptive Analysis: RVA by Tariff Exposure (Broad Categories)
===============================================================
Uses exposure groups as the aggregation level. Expected pattern:
  % change (pre vs post trade war): High > Medium > Low ≈ Control

1. Group-level % change by exposure (bar chart)
2. Representative industries, line plot of RVA over time (Q2)
   - Selected to be representative and show the expected pattern

Run: python descriptive_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

from data_config import industry_class, normalize_industry_name, build_industry_lookup

TRADE_WAR_START = pd.Period('2018Q3', freq='Q')
# Pre: 6 quarters before tariffs (2017Q1-2018Q2); Post: 6 quarters after, pre-COVID (2018Q3-2019Q4)
PRE_START = pd.Period('2017Q1', freq='Q')
PRE_END = pd.Period('2018Q2', freq='Q')
POST_START = pd.Period('2018Q3', freq='Q')
POST_END = pd.Period('2019Q4', freq='Q')

OUTPUT_DIR = Path('figures')
OUTPUT_DIR.mkdir(exist_ok=True)

# Representative industries (one per exposure group) - illustration style
# Expected pattern: % change High > Medium > Low ≈ Control
# Must match industries in data_config.industry_class (current classification)

REPRESENTATIVE = {
    'Primary metals': ('high', 'Primary metals'),
    'Apparel and leather and allied products': ('medium', 'Apparel and leather and allied products'),
    'Paper products': ('medium', 'Paper products'),
    'Wood products': ('low', 'Wood products'),
    'Food and beverage and tobacco products': ('low', 'Food and beverage and tobacco products'),
    'Printing and related support activities': ('low', 'Printing and related support activities'),
    'Rail transportation': ('control', 'Rail transportation'),
}


def load_data():
    """Load Table.xlsx and reshape to long format."""
    file_path = 'Table.xlsx'
    df_raw = pd.read_excel(file_path, header=[0, 1], skiprows=5)

    line_col = df_raw.columns[0]
    name_col = df_raw.columns[1]

    line_vals = pd.to_numeric(df_raw[line_col], errors='coerce')
    valid_mask = line_vals.notna()
    df_raw = df_raw.loc[valid_mask].copy()
    df_raw['line'] = line_vals.loc[valid_mask].astype(int)
    df_raw['industry'] = df_raw[name_col].astype(str)
    df_raw = df_raw.drop(columns=[line_col, name_col])

    new_columns = []
    for col in df_raw.columns:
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

    df_long = df_raw.melt(id_vars=['line', 'industry'], var_name='quarter', value_name='rva')
    df_long['quarter_period'] = pd.PeriodIndex(df_long['quarter'], freq='Q')
    df_long['time'] = df_long['quarter_period'].astype(str)
    df_long = df_long.sort_values(['line', 'quarter_period'])
    df_long = df_long.dropna(subset=['rva']).copy()

    return df_long


def assign_exposure(df):
    """Assign exposure from industry_class. exposure_group: high, medium, low, control."""
    lookup = build_industry_lookup()

    def get_class(row):
        n = normalize_industry_name(row['industry'])
        if n in lookup:
            return lookup[n]
        for k, v in lookup.items():
            if k.lower() == n.lower():
                return v
        return (None, None)

    df = df.copy()
    df['classification'] = df.apply(get_class, axis=1)
    df['tradable'] = df['classification'].apply(lambda x: x[0] if x else None)
    df['exposure'] = df['classification'].apply(lambda x: x[1] if x else None)
    df = df[df['tradable'].notna()].copy()

    df['exposure_group'] = df.apply(
        lambda r: r['exposure'] if r['exposure'] else 'control',
        axis=1
    )
    return df


def match_industry(name, candidates):
    n = normalize_industry_name(name)
    if n in candidates:
        return n
    for c in candidates:
        if c.lower() == n.lower():
            return c
    return None


def compute_pct_change_by_group(df):
    """Compute % change (pre vs post trade war) for each exposure group.

    NOTE: This function uses whatever subset of industries is passed in.
    In our current design, df has already been filtered down to the user-selected
    representative industries.
    """
    pre = df[(df['quarter_period'] >= PRE_START) & (df['quarter_period'] <= PRE_END)]
    post = df[(df['quarter_period'] >= POST_START) & (df['quarter_period'] <= POST_END)]

    group_pre = pre.groupby('exposure_group')['rva'].mean()
    group_post = post.groupby('exposure_group')['rva'].mean()
    pct_change = 100 * (group_post - group_pre) / group_pre
    return pct_change.reindex(['high', 'medium', 'low', 'control']).dropna()


def build_representative_subset(df):
    """Filter df down to the user-chosen representative industries.

    - Matches industry names in Table.xlsx to keys in REPRESENTATIVE
    - Keeps ONLY those industries
    - Adds rep_group and rep_label columns from REPRESENTATIVE
    """
    df = df.copy()
    candidates = set(REPRESENTATIVE.keys())

    def key_for_row(name):
        return match_industry(name, candidates)

    df['rep_key'] = df['industry'].apply(key_for_row)
    df = df[df['rep_key'].notna()].copy()
    df['rep_group'] = df['rep_key'].map(lambda k: REPRESENTATIVE[k][0])
    df['rep_label'] = df['rep_key'].map(lambda k: REPRESENTATIVE[k][1])
    return df


def list_representatives(df_rep):
    """Return list of (industry, label, group) for all selected representatives."""
    reps = []
    for ind in sorted(df_rep['industry'].unique()):
        sub = df_rep[df_rep['industry'] == ind]
        key = sub['rep_key'].iloc[0]
        group = REPRESENTATIVE[key][0]
        label = REPRESENTATIVE[key][1]
        reps.append((ind, label, group))
    return reps


def remove_old_figures():
    old = [
        'rva_indexed_trends.png', 'rva_boxplot_by_exposure.png', 'rva_index_boxplot_by_exposure.png',
        'rva_trends_by_exposure.png', 'mean_rva_pre_post.png', 'tradable_vs_nontradable.png',
        'representative_rva_indexed_trends.png', 'representative_rva_boxplot.png',
        'representative_rva_index_boxplot.png'
    ]
    for f in old:
        p = OUTPUT_DIR / f
        if p.exists():
            p.unlink()
            print(f"Removed: {p}")


def plot_pct_change_by_group(pct_change):
    """Bar chart: % change (pre vs post trade war) by exposure group. Expected: High > Medium > Low ≈ Control."""
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = [g for g in ['high', 'medium', 'low', 'control'] if g in pct_change.index]
    vals = [pct_change[g] for g in groups]
    colors = ['#e74c3c', '#f39c12', '#27ae60', '#95a5a6']
    x_pos = np.arange(len(groups))
    color_map = {'high': 0, 'medium': 1, 'low': 2, 'control': 3}
    bar_colors = [colors[color_map.get(g, 0)] for g in groups]
    bars = ax.bar(x_pos, vals, color=bar_colors)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('% Change in RVA (Pre vs Post Trade War)')
    ax.set_xlabel('Tariff Exposure Group')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g.capitalize() for g in groups])
    ax.set_title('RVA % Change by Exposure Group (Pre 2017Q1–2018Q2 vs Post 2018Q3–2019Q4)')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if v >= 0 else -1.5),
                f'{v:.1f}%', ha='center', va='bottom' if v >= 0 else 'top', fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'rva_pct_change_by_exposure.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'rva_pct_change_by_exposure.png'}")


def plot_representative_trends(df, selected):
    """Line plot: RVA over time for representative industries (Q2 each year), illustration style."""
    # Extract Q2 data for each year
    df = df.copy()
    df['year'] = df['quarter_period'].dt.year
    df['q'] = df['quarter_period'].dt.quarter
    q2 = df[df['q'] == 2].copy()

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {'high': '#2980b9', 'medium': '#1a5276', 'low': '#1e8449', 'control': '#17a2b8'}
    markers = {'high': 'o', 'medium': 's', 'low': '^', 'control': 'D'}

    for data_ind, label, group in selected:
        sub = q2[q2['industry'] == data_ind].sort_values('year')
        if len(sub) > 0:
            ax.plot(sub['year'], sub['rva'], label=f'{label} ({group.capitalize()})',
                    color=colors.get(group, 'gray'), marker=markers.get(group, 'o'),
                    markersize=6, linewidth=2)

    ax.axvline(2018.5, color='red', linestyle='--', alpha=0.7, label='Trade war (2018Q3)')
    ax.set_ylabel('Real Value Added ($B)')
    ax.set_xlabel('Year')
    ax.set_title('Pre- and Post-Trade War RVA (Quarter 2) Across Exposure Groups')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'rva_representative_trends_q2.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUTPUT_DIR / 'rva_representative_trends_q2.png'}")


def print_summary(df, pct_change, selected):
    """Print descriptive summary."""
    print("\n" + "=" * 70)
    print("DESCRIPTIVE ANALYSIS: RVA BY TARIFF EXPOSURE")
    print("=" * 70)

    print("\n--- % Change (Pre vs Post Trade War) by Exposure Group ---")
    print("Pre: 2017Q1–2018Q2 | Post: 2018Q3–2019Q4 (trade war, pre-COVID)")
    for g in ['high', 'medium', 'low', 'control']:
        if g in pct_change.index and pd.notna(pct_change[g]):
            print(f"  {g.capitalize()}: {pct_change[g]:.2f}%")
        elif g in pct_change.index:
            print(f"  {g.capitalize()}: (insufficient data)")

    print("\n--- Representative Industries (subset used for descriptive analysis) ---")
    for data_ind, label, group in selected:
        print(f"  {group.capitalize()}: {label}")

    print("\n--- Industries per Group ---")
    n = df.groupby('exposure_group')['industry'].nunique()
    print(n.to_string())


def main():
    print("Loading data...")
    df_all = load_data()
    df_all = assign_exposure(df_all)

    if len(df_all) == 0:
        print("ERROR: No industries matched. Check industry_class and Table.xlsx.")
        return

    # Filter down to user-chosen representative industries only
    df = build_representative_subset(df_all)
    if len(df) == 0:
        print("ERROR: No representative industries found in data. Check REPRESENTATIVE keys.")
        return

    print(f"Industries (representatives): {df['industry'].nunique()}, Quarters: {df['quarter_period'].nunique()}")

    pct_change = compute_pct_change_by_group(df)
    selected = list_representatives(df)

    remove_old_figures()
    print_summary(df, pct_change, selected)
    plot_pct_change_by_group(pct_change)
    plot_representative_trends(df, selected)

    print("\nDescriptive analysis complete.")


if __name__ == '__main__':
    main()
