# Fama–French Factor Stability During COVID-19

**Structural Stability and Conditional Return Attribution Across U.S. Industries**

Team 13 — Data Analysis Challenge — Fall 2026  
Rutgers University | Regression Analysis (16:960:563)  
Professor Yifan Hu

**Authors:** Santiago Rosario, Saba Akhavansadr and Kavan Shah

## Project Overview

This research examines the stability of Fama–French risk-factor exposures and the conditional explanatory performance of seven regression specifications across six U.S. industry portfolios from January 2010 through December 2024.

The analysis combines static and rolling regression models, structural stability tests, Newey–West HAC inference, Holm multiple-testing correction, ridge regularization and robustness diagnostics to evaluate changes in systematic risk exposures during the COVID-19 era.

## Research Article

[View the interactive research article](https://srosario22.github.io/team13-fama-french-factor-stability/)

The article includes:

- Mathematical and statistical methodology.
- 25 statistical tables and 12 numbered equations.
- 12 research figures, including nine interactive visualizations.
- Robustness and sensitivity analyses.
- Statistical appendices and diagnostic results.
- Discussion, limitations, future research and lessons learned.

The website uses locally bundled Plotly scripts and pre-rendered equations. No external JavaScript service or Python server is required. Original static figures are retained as fallbacks and for printing.

## Repository Structure

- `index.html` — Interactive research article (named `Open_Research_Blog.html` in the offline package).
- `assets/` — Research figures, interactive chart data and visualization scripts.
- `reproducibility/analysis.py` — Python implementation of the statistical analysis.
- `reproducibility/requirements.txt` — Required Python packages.
- `reproducibility/archived-tables.zip` — Archived numerical results.
- `reproducibility/data_manifest.json` — Input-file identifiers and SHA-256 checksums.
- `reproducibility/environment.json` — Recorded software environment.
- `reproducibility/qq-diagnostics.zip` — Twelve residual Q–Q diagnostic plots.

## Data Sources

The analysis uses publicly available monthly financial data from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

- 12 Industry Portfolios (`12_Industry_Portfolios.csv`).
- Fama–French Three-Factor Model data (`F-F_Research_Data_Factors.csv`).
- Fama–French Five-Factor Model (2 × 3) data (`F-F_Research_Data_5_Factors_2x3.csv`).

Original input datasets are not redistributed in this repository.

## Reproducibility

The Python implementation, archived numerical results, input-file checksums and software environment are provided to support transparency and reproducibility. Exact numerical reproduction requires the same data vintage used in the original analysis, as historical financial data may be revised.

Obtain the three corresponding monthly CSV files and place them in the `reproducibility/` directory. From the repository root, run the following commands in a terminal using a Python environment:

```sh
cd reproducibility
python -m pip install -r requirements.txt
python analysis.py
```

The analysis writes results to `outputs/` within the working directory. On systems without a graphical display, set the Matplotlib backend to `Agg` before execution. Use the recorded environment and manifest to verify package versions and input-file checksums.

The website presents archived research results and interactive views derived from the original data and archived outputs. A complete new pipeline execution was not performed specifically for website publication.

## AI Integration

AI-assisted implementation and verification are documented in Section 2.5 of the research article, alongside the team's statistical methodology and validation procedures.

## Academic Context

This research was developed as a graduate-level final project for Regression Analysis at Rutgers University, Fall 2026.
