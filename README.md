# macro-yield-forecasting
Macro-Financial Forecasting Research Project - Python, SQL, Econometrics

**A reproducible macro-financial forecasting research project studying the information contained in the yield curve for future economic conditions and asset returns.**

> **Status:** Active development — data infrastructure and exploratory analysis
> **Primary market:** Canada
> **Benchmark market:** United States
> **Language:** Python 3.12

## Overview

This project investigates whether the term structure of interest rates contains useful information for forecasting future macroeconomic conditions and financial asset returns.

The project is designed as an end-to-end empirical research system rather than a standalone forecasting notebook. It combines:

* automated economic and financial data ingestion;
* reproducible data transformation and validation;
* yield-curve modelling and feature engineering;
* macroeconomic time-series analysis;
* recession and economic-downturn forecasting;
* out-of-sample forecast evaluation;
* bond and other asset-return prediction;
* macroeconomic scenario analysis; and
* a final empirical research paper.

Canada is the primary focus of the project, with U.S. data used for benchmark and replication exercises.

The project is currently under development. The first implemented component is a reproducible pipeline for the Bank of Canada's Government of Canada zero-coupon yield curve.

---

## Research Questions

The project is organized around several related questions:

1. **Does the slope of the yield curve predict future recessions or economic downturns?**
2. **Which conventional yield spread provides the strongest forecasting signal?**
3. **Does the full yield curve contain more information than individual spreads such as the 10Y–3M spread?**
4. **Do inflation expectations and macroeconomic variables provide incremental predictive information beyond the yield curve?**
5. **Can yield-curve information improve forecasts of Canadian GDP growth, inflation, and labour-market conditions?**
6. **Is yield-curve forecasting performance stable across monetary regimes and economic crises?**
7. **Do term-structure factors contain information about future bond excess returns?**
8. **How do macro-financial forecasts respond under alternative economic and interest-rate scenarios?**

A U.S. recession-forecasting exercise will first provide a benchmark replication of the established yield-curve literature. The main research extensions will then focus on Canadian macroeconomic and financial data.

---

## Methodology

The project follows a model hierarchy that begins with simple, interpretable benchmarks before introducing more complex methods.

### Yield-Curve Representation

The term structure will be represented using three approaches:

**Conventional yield spreads**

Examples include:

* 10Y–3M
* 10Y–2Y
* 5Y–2Y
* long-term yield minus policy rate

**Principal Component Analysis**

The complete yield curve will be decomposed into factors approximately corresponding to:

* level;
* slope; and
* curvature.

**Nelson–Siegel factors**

A parametric term-structure model will provide an alternative representation of level, slope, and curvature dynamics.

The predictive performance of these representations will then be compared out of sample.

### Forecasting Models

Planned models include:

* historical-mean and persistence benchmarks;
* OLS predictive regressions;
* autoregressive models;
* logit and probit recession models;
* ARIMAX models;
* vector autoregressions (VAR);
* Ridge, LASSO, and Elastic Net regression; and
* selected nonlinear machine-learning models as secondary comparisons.

Model complexity will only be considered useful when it improves genuine out-of-sample forecasting performance relative to simpler benchmarks.

### Forecast Evaluation

The project uses chronological rather than random train/test splitting.

Primary evaluation will use an **expanding-window walk-forward framework**, with rolling-window estimation used to investigate structural change.

All preprocessing operations that learn from data — including scaling, PCA, feature selection, and hyperparameter tuning — will be estimated using training information only.

Evaluation will include metrics such as:

* RMSE;
* MAE;
* out-of-sample (R^2);
* Brier score;
* log loss;
* ROC-AUC and PR-AUC;
* forecast calibration; and
* formal forecast-comparison tests where appropriate.

---

## Point-in-Time Forecasting

A major methodological objective of the project is to approximate the information that would actually have been available to a forecaster at each historical forecast origin.

Macroeconomic observations may be released with delays and subsequently revised. Using today's revised historical data can therefore introduce look-ahead bias into a historical forecasting experiment.

Where possible, the project will distinguish between:

* **observation date** — the period being measured;
* **release date** — when the observation became available; and
* **data vintage** — the version of the observation available at a particular time.

Statistics Canada's historical real-time GDP data will eventually be incorporated to evaluate the difference between forecasting with revised and real-time macroeconomic information.

---

## Data Sources

The planned data system combines several authoritative sources.

| Source                                   | Data                                                                                                                       |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| **Bank of Canada**                       | Government of Canada zero-coupon yield curve, policy rates, exchange rates, inflation-expectation and financial indicators |
| **Statistics Canada**                    | GDP, real-time GDP vintages, CPI, employment and unemployment                                                              |
| **Federal Reserve Economic Data (FRED)** | U.S. Treasury yields, recession indicators, policy rates and macroeconomic benchmark series                                |
| **Additional market sources**            | Canadian equity and other financial-market data where required                                                             |

### Current Dataset: Bank of Canada Zero-Coupon Curve

The first implemented dataset is the Bank of Canada's estimated Government of Canada zero-coupon yield curve.

The source contains daily estimated yields at quarterly maturity intervals from:

[
0.25,\ 0.50,\ 0.75,\ldots,\ 30.00 \text{ years}.
]

The raw Bank of Canada data are downloaded automatically and preserved in the project's Bronze data layer.

Source observations originally stored in wide format:

```text
Date        ZC025YR    ZC050YR    ...    ZC3000YR
1986-01-02  0.094851   0.092028   ...    NaN
```

are transformed into a standardized long representation:

```text
date        maturity_years    zero_yield
1986-01-02  0.25              0.094851
1986-01-02  0.50              0.092028
...
```

Missing historical yield estimates are preserved rather than silently imputed or removed.

---

## Data Architecture

The project follows a **Bronze → Silver → Gold** data architecture.

```text
External Sources
       │
       ▼
┌──────────────────┐
│      Bronze      │
│  Raw source data │
└────────┬─────────┘
         │
         ▼
   Parse + Validate
         │
         ▼
┌──────────────────┐
│      Silver      │
│ Clean standardized│
│ observations     │
└────────┬─────────┘
         │
         ▼
 Feature Engineering
         │
         ▼
┌──────────────────┐
│       Gold       │
│ Point-in-time    │
│ modelling panels │
└──────────────────┘
```

### Bronze

Raw files are preserved as closely as possible to the original source.

### Silver

Source-specific data are parsed, standardized, validated, and stored in analysis-friendly formats such as Parquet.

The current zero-curve Silver schema is:

```text
date
maturity_years
zero_yield
```

### Gold

The Gold layer will contain research-ready, point-in-time datasets including:

* yield spreads;
* PCA and Nelson–Siegel factors;
* macroeconomic transformations;
* forecasting targets;
* asset returns; and
* aligned historical information sets.

Gold-layer construction will be implemented in later stages.

---

## Current Pipeline

The implemented Bank of Canada pipeline follows:

```text
Bank of Canada
      │
      ▼
Download raw zero-curve data
      │
      ▼
Bronze CSV
      │
      ▼
Parse source data
      │
      ▼
Transform wide → long
      │
      ▼
Validate schema and economic constraints
      │
      ▼
Silver Parquet
      │
      ▼
Exploratory analysis
```

The data module separates downloading, reading, transformation, validation, and persistence rather than embedding the research workflow in notebooks.

---

## Validation

The zero-coupon yield pipeline performs explicit validation before data are accepted into the Silver layer.

Current checks include:

* expected schema;
* valid datetime observations;
* non-null maturities;
* maturity range of 0.25–30 years;
* quarter-year maturity grid;
* expected set of 120 maturities;
* uniqueness of date–maturity observations;
* plausible yield-value bounds; and
* missing-yield diagnostics.

Missing yields are treated separately from structural validation failures because missing historical estimates may legitimately occur in the source data.

---

## Repository Structure

```text
macro-yield-forecasting/
│
├── configs/
│   └── data_sources.yaml
│
├── data/
│   ├── bronze/              # Raw source data
│   ├── silver/              # Clean standardized data
│   └── gold/                # Model-ready datasets
│
├── docs/
│   └── research_protocol.md
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── scripts/
│   └── ingest.py
│
├── src/
│   └── macro_yield_forecasting/
│       ├── __init__.py
│       └── data/
│           ├── __init__.py
│           ├── boc.py
│           └── validation.py
│
├── README.md
├── LICENSE
├── pyproject.toml
└── uv.lock
```

As the project develops, additional modules will be introduced for feature engineering, real-time data construction, forecasting models, backtesting, evaluation, visualization, and scenario analysis.

---

## Installation

The project uses Python 3.12 and [`uv`](https://docs.astral.sh/uv/) for dependency and environment management.

Clone the repository:

```bash
git clone https://github.com/Qyzlax/macro-yield-forecasting.git
cd macro-yield-forecasting
```

For the latest development version:

```bash
git checkout develop
```

Install the project dependencies:

```bash
uv sync
```

---

## Running the Data Pipeline

Run the ingestion pipeline from the repository root:

```bash
uv run python scripts/ingest.py
```

The pipeline downloads source data into the Bronze layer, transforms and validates the observations, and writes standardized outputs to the Silver layer.

Raw and processed datasets are intentionally excluded from version control. They are reconstructed from the source using the project's ingestion pipeline.

---

## Exploratory Analysis

Initial data-quality and term-structure exploration is contained in:

```text
notebooks/01_data_exploration.ipynb
```

Notebooks are intended primarily for exploration, diagnostics, and communicating results.

Reusable downloading, transformation, validation, feature-engineering, and modelling logic is maintained in the Python package under `src/` rather than being implemented directly inside notebooks.

---

## Reproducibility Principles

The project follows several methodological rules throughout development:

1. **No random train/test splits for forecasting.**
2. **No future information in historical forecast inputs.**
3. **No full-sample preprocessing before out-of-sample evaluation.**
4. **Simple forecasting benchmarks must be established before complex models.**
5. **Forecasting relationships are not interpreted automatically as causal relationships.**
6. **Negative forecasting results are retained rather than tuned away.**
7. **Raw source data remain immutable.**
8. **Research outputs should be reproducible from code.**
9. **Data transformations and assumptions are documented.**
10. **Model performance is evaluated using genuine chronological forecasts.**

---

## Project Roadmap

### Stage 0 — Research Design

* [x] Define research questions
* [x] Establish primary forecast targets and horizons
* [x] Establish real-time forecasting principles
* [x] Define project architecture

### Stage 1 — Data Infrastructure

* [x] Initialize Python project
* [x] Implement Bank of Canada zero-curve ingestion
* [x] Transform zero curve to standardized long format
* [x] Implement zero-curve validation
* [x] Begin exploratory yield-curve analysis
* [ ] Add Bank of Canada policy-rate data
* [ ] Add Statistics Canada CPI and labour-market data
* [ ] Add Statistics Canada monthly GDP
* [ ] Add real-time GDP vintages
* [ ] Add U.S. FRED data
* [ ] Integrate Parquet datasets with DuckDB
* [ ] Complete unified ingestion pipeline

### Stage 2 — Yield-Curve Features

* [ ] Construct conventional yield spreads
* [ ] Convert daily financial observations to forecasting frequency
* [ ] Estimate level, slope, and curvature using PCA
* [ ] Estimate Nelson–Siegel factors
* [ ] Compare alternative curve representations

### Stage 3 — U.S. Recession Benchmark

* [ ] Reproduce baseline yield-spread recession model
* [ ] Estimate logit/probit specifications
* [ ] Implement expanding-window forecasts
* [ ] Evaluate discrimination and calibration

### Stage 4 — Canadian Macro Forecasting

* [ ] Construct point-in-time monthly macro panel
* [ ] Build GDP, inflation, and labour-market targets
* [ ] Establish autoregressive benchmarks
* [ ] Estimate yield-curve predictive regressions
* [ ] Add macroeconomic predictors
* [ ] Compare out-of-sample performance

### Stage 5 — Multivariate and Regularized Models

* [ ] VAR modelling
* [ ] Impulse-response analysis
* [ ] Ridge/LASSO/Elastic Net
* [ ] Structural-stability analysis
* [ ] Selected nonlinear model comparisons

### Stage 6 — Asset Returns

* [ ] Construct Canadian zero-coupon bond holding-period returns
* [ ] Construct excess returns
* [ ] Test term-structure return predictability
* [ ] Extend analysis to equity and FX returns where appropriate

### Stage 7 — Scenario Analysis

* [ ] Define baseline and stress scenarios
* [ ] Implement model-sensitivity scenarios
* [ ] Implement dynamic VAR scenarios
* [ ] Evaluate macro-financial responses

### Stage 8 — Research Outputs

* [ ] Interactive dashboard
* [ ] Reproducible paper figures and tables
* [ ] LaTeX research paper
* [ ] Technical documentation
* [ ] Executive research brief

---

## Planned Final Outputs

The completed project is intended to produce:

* a reproducible Python research package;
* an auditable macro-financial data pipeline;
* a point-in-time forecasting dataset;
* rigorous out-of-sample forecasting experiments;
* a Canadian yield-curve and macroeconomic dashboard;
* scenario-analysis tools;
* a LaTeX empirical research paper; and
* a concise research brief summarizing the main findings.

---

## Technology

Current and planned tools include:

* **Python 3.12**
* **pandas / NumPy**
* **SciPy**
* **statsmodels**
* **scikit-learn**
* **DuckDB**
* **Parquet / PyArrow**
* **Matplotlib / Plotly**
* **Jupyter**
* **pytest**
* **Ruff**
* **Git / GitHub**
* **LaTeX**

---

## Research Status

This repository represents ongoing independent research.

Results, models, data definitions, and project structure may change as the empirical work develops. Forecasting results should not be interpreted as investment advice or as official forecasts of the Bank of Canada, Statistics Canada, the Federal Reserve, or any other institution.

---

## License

This project is released under the MIT License.

## Author

**Nicholas Vergara**

BSc Mathematics and Economics
Minor in Statistics
University of Alberta