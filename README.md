# Econometric Analysis of the US–China Trade War

Python-based panel-data analysis of how US industries with different levels of tariff exposure evolved around the 2018 escalation of the US–China trade war. The repository combines data preparation, descriptive analysis, two-way fixed-effects difference-in-differences (DID), an event-study specification, rolling estimates, exposure heterogeneity, and an employment-outcome robustness check.

> The estimates in this repository are observational. Significant pre-treatment event-study coefficients raise concerns about the parallel-trends assumption, so the results should be interpreted as conditional associations rather than definitive causal effects.

## 1. Project Overview

The project studies quarterly industry outcomes from 2013Q1 through 2023Q4. Its main outcome is industry real value added (RVA). Industries are classified through an explicit whitelist as non-tradable controls or as tradable industries with high, medium, or low tariff exposure. The analysis treats 2018Q3 as the tariff-period onset and separately models an additional differential shift beginning in 2020Q1.

The main panel contains 66 industries, 44 quarters, and 2,904 observations. Estimation uses industry and quarter fixed effects with standard errors clustered by industry.

## 2. Research Background and Objectives

The 2018 tariff escalation affected industries unevenly because products appeared on different tariff lists and at different rates. This project asks whether industry outcomes changed differently for tradable industries and whether the estimated differences varied with tariff exposure. It also examines employment as an alternative outcome and uses dynamic estimates to assess whether the timing of the observed differences is consistent with a causal DID interpretation.

## 3. Research Questions

1. Did RVA in tradable industries change differentially after 2018Q3 relative to non-tradable industries?
2. Did high- and medium-exposure industries exhibit different post-2018 patterns?
3. How did quarter-specific exposure-group differences evolve before and after the tariff onset?
4. Are the main patterns also visible when industry employment replaces RVA as the outcome?

## 4. Dataset and Data Sources

### Real value added

`Table.xlsx` contains quarterly industry RVA data from the US Bureau of Economic Analysis (BEA). The workbook spans 2013Q1–2023Q4 and stores industries in rows and quarters in columns. `Table_cleaned.xlsx` is present in the repository, but the current analysis scripts read `Table.xlsx` directly.

### Employment robustness data

`fred_config.py` maps BEA-style industry names to US Bureau of Labor Statistics Current Employment Statistics (CES) series identifiers commonly distributed through FRED. `robustness_check.py` expects monthly CSV files under `employment_control/` and `employment_treatment/{high,medium,low}/`, converts them to quarterly averages, and restricts the sample to the same 2013Q1–2023Q4 period.

The employment CSV directories are **not included in the current repository**. The archived employment results can be inspected, but the robustness models cannot be reproduced from a fresh clone without supplying the mapped source series.

### Exposure classification

`data_config.py` is the source of truth for the analysis sample. It assigns each permitted industry to one of four groups:

- high exposure: early, high-rate tariff-list coverage;
- medium exposure: broader later-list coverage;
- low exposure: minimal or indirect coverage; or
- control: industries classified as non-tradable.

Rows that do not match the whitelist are excluded, reducing accidental double counting of aggregate sectors and their subindustries. The exposure labels are research classifications encoded by the project and should not be treated as an official BEA or BLS taxonomy.

## 5. Data Preprocessing Pipeline

1. Read the two-row Excel header and discard non-data header rows.
2. Retain rows with valid numeric BEA line identifiers.
3. Flatten year-quarter columns and reshape the workbook from wide to long format.
4. Normalize industry names and match them against the whitelist in `data_config.py`.
5. Drop unmatched aggregates and missing outcomes.
6. Create `post` for 2018Q3 onward and `covid` for 2020Q1 onward.
7. Construct treatment-by-period and exposure-by-period interactions.
8. Index the balanced RVA panel by industry and quarter for `PanelOLS`.

The descriptive scripts use the same whitelist. Monthly employment observations, when available locally, are averaged within calendar quarters before estimation.

## 6. Econometric Methodology

### Baseline two-way fixed-effects DID

The implemented baseline model is

$$
Y_{it} = \alpha + \beta(Tradable_i \times Post_t)
+ \theta(Tradable_i \times Covid_t) + \mu_i + \tau_t + \varepsilon_{it},
$$

where $Y_{it}$ is RVA for industry $i$ in quarter $t$, $Post_t$ begins in 2018Q3, $Covid_t$ begins in 2020Q1, $\mu_i$ denotes industry fixed effects, and $\tau_t$ denotes quarter fixed effects. Because both period indicators remain active after 2020Q1, $\theta$ is an incremental post-2020 differential association on top of the post-2018 term.

### Exposure heterogeneity

The second model replaces the tradable interaction with high- and medium-exposure interactions:

$$
\begin{aligned}
Y_{it} =\ &\alpha + \beta_H(High_i \times Post_t)
+ \beta_M(Medium_i \times Post_t) \\
&+ \theta_H(High_i \times Covid_t)
+ \theta_M(Medium_i \times Covid_t)
+ \mu_i + \tau_t + \varepsilon_{it}.
\end{aligned}
$$

The code comments describe low-exposure industries as the reference group. In the implemented full sample, however, both low-exposure tradable industries and non-tradable controls have zero values for these interaction terms. The coefficients therefore should not be described as a clean high-versus-low or medium-versus-low contrast without revising the specification or restricting the sample.

### Event study

`DID_event_study.py` estimates quarter-specific high- and medium-exposure interactions from 2016Q1 to 2023Q4, omitting 2018Q2 as the reference quarter. This provides a dynamic diagnostic for pre-treatment differences and post-treatment evolution.

### Rolling analysis

`DID_rolling_analysis.py` repeatedly estimates the heterogeneity model on expanding samples ending between 2018Q3 and 2023Q4. It records coefficient estimates, standard errors, and p-values for the high- and medium-exposure post terms.

## 7. Model Specifications

| Specification | Outcome | Sample | Fixed effects | Inference |
| --- | --- | --- | --- | --- |
| Baseline DID | RVA | 66 industries × 44 quarters | Industry and quarter | Clustered by industry |
| Exposure heterogeneity | RVA | Same RVA panel | Industry and quarter | Clustered by industry |
| Event study | RVA | 2016Q1–2023Q4 window | Industry and quarter | Clustered by industry |
| Rolling heterogeneity | RVA | Expanding end-quarter windows | Industry and quarter | Clustered by industry |
| Robustness DID | Employment | 37 series; 1,520 archived observations | Industry and quarter | Clustered by industry |

No additional time-varying controls are included in the current implementation.

## 8. Key Findings

The following values are taken directly from the tracked result files. Coefficients are in the level units of the outcome, not percentages.

| Model and term | Estimate | p-value | Statistical interpretation |
| --- | ---: | ---: | --- |
| RVA baseline: Tradable × Post | -48.552 | <0.0001 | Statistically significant |
| RVA baseline: Tradable × COVID | -47.993 | 0.0002 | Statistically significant |
| RVA heterogeneity: High × Post | -36.674 | <0.0001 | Statistically significant |
| RVA heterogeneity: Medium × Post | -38.884 | <0.0001 | Statistically significant |
| RVA heterogeneity: High × COVID | -51.044 | <0.0001 | Statistically significant |
| RVA heterogeneity: Medium × COVID | -45.928 | 0.0005 | Statistically significant |
| Employment robustness: Tradable × Post | -151.740 | 0.0010 | Statistically significant |
| Employment robustness: Tradable × COVID | -19.668 | 0.5911 | Not statistically significant |
| Employment heterogeneity: High × Post | -115.130 | 0.0053 | Statistically significant |
| Employment heterogeneity: Medium × Post | -122.620 | 0.0029 | Statistically significant |
| Employment heterogeneity: High × COVID | -30.039 | 0.3660 | Not statistically significant |
| Employment heterogeneity: Medium × COVID | -6.497 | 0.8316 | Not statistically significant |

The negative post-period coefficients show conditional differences in outcome levels under the implemented fixed-effects models. They do not, by themselves, establish that tariffs caused the changes. In particular, the event-study output contains statistically significant high- and medium-exposure coefficients before 2018Q3 relative to 2018Q2. This pattern is inconsistent with a simple flat pre-trend and materially weakens a causal interpretation.

## 9. Repository Structure

| File | Purpose |
| --- | --- |
| `DID_analysis.py` | Prepares the RVA panel and estimates the baseline and exposure-heterogeneity models. |
| `DID_event_study.py` | Estimates quarter-specific high- and medium-exposure interactions. |
| `DID_rolling_analysis.py` | Runs expanding-window heterogeneity regressions. |
| `robustness_check.py` | Re-estimates the models with monthly employment series aggregated to quarters. |
| `descriptive_analysis.py` | Produces representative-industry comparisons and figures. |
| `descriptive_analysis_groups.py` | Produces group-level summary statistics, growth comparisons, and trends. |
| `data_config.py` | Defines the industry whitelist, tradable status, and exposure groups. |
| `fred_config.py` | Maps industry labels to BLS CES/FRED series identifiers. |
| `DATA_PREPROCESSING_REPORT.md` | Documents the intended cleaning and classification workflow. |
| `results_*.txt` | Stores archived regression summaries. |
| `event_study_results.csv` | Stores dynamic coefficients, standard errors, and p-values. |
| `rolling_het_results.csv` | Stores expanding-window heterogeneity estimates. |
| `Table.xlsx` | Source workbook read by the RVA scripts. |

## 10. Installation and Dependencies

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Core dependencies are pandas, NumPy, linearmodels, statsmodels, openpyxl, and Matplotlib.

## 11. Reproduction Instructions

From the repository root, run:

```bash
python descriptive_analysis_groups.py
python descriptive_analysis.py
python DID_analysis.py
python DID_event_study.py
python DID_rolling_analysis.py
```

These commands read `Table.xlsx`; the regression scripts overwrite their corresponding tracked result files, and the descriptive scripts create a `figures/` directory.

To reproduce the employment robustness check, first obtain the CES series listed in `fred_config.py` and place the CSV files in the directory structure expected by `robustness_check.py`. Then run:

```bash
python robustness_check.py
```

Review data-source terms and redistribution permissions before publishing any downloaded employment files.

## 12. Limitations

- Significant pre-treatment event-study coefficients challenge the parallel-trends assumption.
- Exposure groups are manually encoded project classifications rather than a continuously measured tariff-rate variable.
- The heterogeneity specification's omitted interaction category combines low-exposure industries and non-tradable controls.
- The post and COVID indicators are nested, so later-period coefficients require incremental interpretation.
- No additional time-varying industry controls are included.
- RVA is modeled in levels; industry scale differences remain relevant even with fixed effects.
- Archived employment results are not reproducible from the public clone because their source CSV files are absent.
- The repository does not include a formal data-provenance manifest or automated test suite.

## 13. Technical Skills Demonstrated

- Reshaping and validating multi-index Excel data with pandas
- Reproducible industry classification and panel construction
- Two-way fixed-effects panel estimation with clustered inference
- Difference-in-differences, event-study, and heterogeneity analysis
- Robustness testing with an alternative outcome
- Statistical result interpretation and limitation-aware reporting
- Data visualization and modular Python analysis workflows

## Responsible Interpretation

This repository is an academic analysis, not policy or investment advice. Any extension should first formalize the tariff-exposure measure, reassess the comparison group, test pre-trend restrictions, and document the provenance and licensing of every input series.
