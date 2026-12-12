import os
import glob
import json
import shutil
import hashlib
import platform
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1200)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
SECTORS = ["BusEq", "Shops", "NoDur", "Hlth", "Enrgy", "Money"]
SECTOR_LABELS = {
    "BusEq": "BusEq (Tech / Digital)",
    "Shops": "Shops (Wholesale / Retail)",
    "NoDur": "NoDur (Consumer Staples)",
    "Hlth": "Hlth (Healthcare)",
    "Enrgy": "Enrgy (Oil, Gas & Coal)",
    "Money": "Money (Finance & Banks)",
}
CONTRAST_PAIRS = [
    ("Pair 1: Digital vs. Retail", "BusEq", "Shops"),
    ("Pair 2: Staples vs. Healthcare", "NoDur", "Hlth"),
    ("Pair 3: Energy vs. Finance", "Enrgy", "Money"),
]

THREE_STAGES = [
    ("Stage 1: Buffer (2010-2014)", "2010-01", "2014-12", "#6C757D"),
    ("Stage 2: Pre-COVID (2015-2019)", "2015-01", "2019-12", "#1B365D"),
    ("Stage 3: Post-COVID (2020-2024)", "2020-01", "2024-12", "#B22222"),
]

# Distinct published factor series for CAPM, standard FF3, and FF5
FACTORS_CAPM = ["Mkt-RF"]
FACTORS_FF3 = ["Mkt-RF3", "SMB3", "HML3"]
FACTORS_FF5 = ["Mkt-RF", "SMB5", "HML5", "RMW", "CMA"]
FF5_DISPLAY_NAMES = {"Mkt-RF": "Mkt-RF", "SMB5": "SMB", "HML5": "HML", "RMW": "RMW", "CMA": "CMA"}

SENTINELS = [-99.99, -999.00]  # Explicit Ken French missing codes (excluding -99.0)
HAC_LAGS = 3
BREAK_DATE = "2020-01-01"
RIDGE_ALPHAS = np.logspace(-6, 6, 13)

os.makedirs("outputs", exist_ok=True)


def save_environment_metadata():
    env_info = {
        "python": platform.python_version(),
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "packages": {
            p: version(p)
            for p in ["numpy", "pandas", "scipy", "matplotlib", "statsmodels", "scikit-learn"]
        },
    }
    with open("outputs/environment.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)


def locate_csv(patterns: list[str], friendly_name: str) -> str:
    """Locates Kenneth French CSVs in Colab (/content), current folder (.), or data/."""
    search_dirs = [".", "/content", "data", "/content/data"]
    for directory in search_dirs:
        for pat in patterns:
            matches = sorted(glob.glob(os.path.join(directory, pat)))
            if matches:
                return matches[0]

    try:
        from google.colab import files  # type: ignore
        print(f"Please upload {friendly_name} using the Colab file picker below:")
        files.upload()
        for directory in search_dirs:
            for pat in patterns:
                matches = sorted(glob.glob(os.path.join(directory, pat)))
                if matches:
                    return matches[0]
    except ImportError:
        pass

    raise FileNotFoundError(
        f"Could not find {friendly_name}. Upload it via the Files sidebar in Google Colab."
    )


# ==============================================================================
# 2. DATA INGESTION, SOURCE AUDIT & SYMMETRICAL TIMELINE VALIDATION
# ==============================================================================
def parse_ken_french_vw_monthly(filepath: str) -> pd.DataFrame:
    """
    Isolates ONLY the first contiguous Value-Weighted monthly (YYYYMM) block,
    strips Equal-Weighted and annual summary blocks, masks sentinels (-99.99, -999),
    and scales % to decimal.
    """
    with open(filepath, "r", encoding="utf-8-sig", errors="ignore") as f:
        lines = f.readlines()

    header_idx = None
    data_rows = []
    in_monthly_block = False

    for i, line in enumerate(lines):
        parts = [p.strip() for p in line.strip().split(",")]
        first_col = parts[0] if parts else ""

        if "equal" in line.lower() and "weight" in line.lower():
            if in_monthly_block:
                break

        if len(first_col) == 6 and first_col.isdigit():
            if not in_monthly_block:
                in_monthly_block = True
                header_idx = i - 1
                while header_idx >= 0 and not lines[header_idx].strip():
                    header_idx -= 1
            data_rows.append(parts)
        elif in_monthly_block:
            break

    raw_cols = [c.strip() for c in lines[header_idx].strip().split(",")]
    raw_cols[0] = "Date"

    df = pd.DataFrame(data_rows, columns=raw_cols)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.set_index("Date").sort_index()
    df.columns = [c.strip() for c in df.columns]

    assert df.index.is_unique and df.index.is_monotonic_increasing, f"Duplicate/unordered dates in {filepath}"

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace(SENTINELS, np.nan)
    df = df / 100.0
    return df


def load_and_verify_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    ff5_path = locate_csv(["*5_Factors*.csv", "*5_Factors*.CSV"], "F-F_Research_Data_5_Factors_2x3.csv")
    ff3_path = locate_csv(
        ["*Research_Data_Factors.csv", "*Research_Data_Factors.CSV", "*3_Factors*.csv"],
        "F-F_Research_Data_Factors.csv",
    )
    ind12_path = locate_csv(["*12_Industry*.csv", "*12_Industry*.CSV"], "12_Industry_Portfolios.csv")

    # Record SHA-256 checksums for reproducibility
    manifest = []
    for label, pth in [("FF5", ff5_path), ("FF3", ff3_path), ("Ind12", ind12_path)]:
        with open(pth, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        manifest.append({"source": label, "file": os.path.basename(pth), "sha256": digest})
    with open("outputs/data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    ff5 = parse_ken_french_vw_monthly(ff5_path).loc["2010-01":"2024-12"].copy()
    ff3 = parse_ken_french_vw_monthly(ff3_path).loc["2010-01":"2024-12"].copy()
    ind12 = parse_ken_french_vw_monthly(ind12_path).loc["2010-01":"2024-12", SECTORS].copy()

    expected_idx = pd.date_range("2010-01-31", "2024-12-31", freq="ME")
    assert ff5.index.equals(expected_idx) and ff3.index.equals(expected_idx) and ind12.index.equals(expected_idx), (
        f"Expected symmetrical 180-month index, got {len(ff5)}"
    )
    assert not ff5.isna().any().any() and not ff3.isna().any().any() and not ind12.isna().any().any(), (
        "Unexpected NaNs remain after sentinel masking!"
    )

    # Source audit comparing overlapping series between FF3 and FF5 published files
    audit_rows = []
    for col in ["Mkt-RF", "RF", "HML"]:
        diff = (ff3[col] - ff5[col]).abs()
        audit_rows.append({
            "Series": col,
            "Max_Abs_Diff": float(diff.max()),
            "Months_Differing": int((diff > 1e-12).sum()),
        })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv("outputs/00a_factor_source_audit.csv", index=False)

    # Require matching RF so every model is evaluated against the exact same excess return outcome
    np.testing.assert_allclose(ff3["RF"], ff5["RF"], rtol=0, atol=1e-10)

    factors = pd.concat(
        [
            ff3[["Mkt-RF", "SMB", "HML"]].rename(
                columns={"Mkt-RF": "Mkt-RF3", "SMB": "SMB3", "HML": "HML3"}
            ),
            ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].rename(
                columns={"SMB": "SMB5", "HML": "HML5"}
            ),
        ],
        axis=1,
    )
    excess_ret = ind12.sub(ff5["RF"], axis=0)

    print("=========================================================================")
    print("STEP 1: DATA HYGIENE, SOURCE AUDIT & SYMMETRICAL 180-MONTH TIMELINE")
    print("=========================================================================")
    print(f"FF5 CSV      : {ff5_path}")
    print(f"FF3 CSV      : {ff3_path}")
    print(f"Industry CSV : {ind12_path}")
    print("\n--- Published Factor File Comparison (FF3 vs. FF5 Files) ---")
    print(audit_df.to_string(index=False), "\n")
    for st_name, s_dt, e_dt, _ in THREE_STAGES:
        print(f"  {st_name:<34} | {s_dt} to {e_dt} | n = {len(factors.loc[s_dt:e_dt])} months")
    print()
    return factors, excess_ret, ind12, ff5["RF"].copy()


# ==============================================================================
# 3. THREE-STAGE ECONOMETRIC COMPARISON (2010-14 vs. 2015-19 vs. 2020-24)
# ==============================================================================
def run_three_stage_analysis(factors: pd.DataFrame, excess_ret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sector in SECTORS:
        for st_name, s_dt, e_dt, _ in THREE_STAGES:
            y_sub = excess_ret.loc[s_dt:e_dt, sector]
            X_sub = sm.add_constant(factors.loc[s_dt:e_dt, FACTORS_FF5])
            fit = sm.OLS(y_sub, X_sub).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True)

            rows.append({
                "Sector": sector,
                "Stage": st_name,
                "Monthly_Excess_Ret_pct": round(float(y_sub.mean() * 100), 4),
                "Monthly_SD_pct": round(float(y_sub.std() * 100), 4),
                "Ann_Excess_Ret": round(float(y_sub.mean() * 12), 4),
                "Ann_Volatility": round(float(y_sub.std() * np.sqrt(12)), 4),
                "Alpha": round(float(fit.params["const"]), 4),
                "Alpha_SE": round(float(fit.bse["const"]), 4),
                "Alpha_pval": round(float(fit.pvalues["const"]), 4),
                "Beta_Mkt": round(float(fit.params["Mkt-RF"]), 4),
                "Beta_SE": round(float(fit.bse["Mkt-RF"]), 4),
                "Beta_pval": round(float(fit.pvalues["Mkt-RF"]), 4),
                "SMB": round(float(fit.params["SMB5"]), 4),
                "SMB_SE": round(float(fit.bse["SMB5"]), 4),
                "SMB_pval": round(float(fit.pvalues["SMB5"]), 4),
                "HML": round(float(fit.params["HML5"]), 4),
                "HML_SE": round(float(fit.bse["HML5"]), 4),
                "HML_pval": round(float(fit.pvalues["HML5"]), 4),
                "RMW": round(float(fit.params["RMW"]), 4),
                "RMW_SE": round(float(fit.bse["RMW"]), 4),
                "RMW_pval": round(float(fit.pvalues["RMW"]), 4),
                "CMA": round(float(fit.params["CMA"]), 4),
                "CMA_SE": round(float(fit.bse["CMA"]), 4),
                "CMA_pval": round(float(fit.pvalues["CMA"]), 4),
                "In_Sample_R2": round(float(fit.rsquared), 4),
                "Adj_R2": round(float(fit.rsquared_adj), 4),
            })

    stage3_df = pd.DataFrame(rows)
    stage3_df.to_csv("outputs/00_three_stage_comparison_2010_2024.csv", index=False)

    print("=========================================================================")
    print("STEP 2: THREE-STAGE FF5 COMPARISON (STAGE 1 vs. STAGE 2 vs. STAGE 3)")
    print("=========================================================================")
    print("--- Market Beta (beta_i) Progression Across All 3 Stages ---")
    print(stage3_df.pivot(index="Sector", columns="Stage", values="Beta_Mkt").loc[SECTORS], "\n")
    print("--- Value/Growth Loading (h_i, HML5) Progression Across All 3 Stages ---")
    print(stage3_df.pivot(index="Sector", columns="Stage", values="HML").loc[SECTORS], "\n")
    print("--- Explanatory Power (In-Sample R^2) Across All 3 Stages ---")
    print(stage3_df.pivot(index="Sector", columns="Stage", values="In_Sample_R2").loc[SECTORS], "\n")
    print("--- Annualized Excess Return Across All 3 Stages ---")
    print(stage3_df.pivot(index="Sector", columns="Stage", values="Ann_Excess_Ret").loc[SECTORS], "\n")
    print("--- Annualized Sector Volatility Across All 3 Stages ---")
    print(stage3_df.pivot(index="Sector", columns="Stage", values="Ann_Volatility").loc[SECTORS], "\n")
    return stage3_df


# ==============================================================================
# 4. MULTICOLLINEARITY (VIF), FACTOR CORRELATIONS & RESIDUAL HAC DIAGNOSTICS
# ==============================================================================
def run_orthogonality_and_residual_diagnostics(factors: pd.DataFrame, excess_ret: pd.DataFrame):
    vif_cols = {}
    for st_name, s_dt, e_dt, _ in THREE_STAGES:
        X = sm.add_constant(factors.loc[s_dt:e_dt, FACTORS_FF5])
        vif_cols[st_name] = [variance_inflation_factor(X.values, i + 1) for i in range(len(FACTORS_FF5))]
    vif_df = pd.DataFrame(vif_cols, index=["Mkt-RF", "SMB", "HML", "RMW", "CMA"])
    vif_df["Stage2_to_Stage3_Delta"] = (
        vif_df["Stage 3: Post-COVID (2020-2024)"] - vif_df["Stage 2: Pre-COVID (2015-2019)"]
    )
    vif_df.to_csv("outputs/01_vif_three_stages.csv")

    ff5_sub = factors[FACTORS_FF5].rename(columns=FF5_DISPLAY_NAMES)
    corr_pre = ff5_sub.loc["2015-01":"2019-12"].corr()
    corr_post = ff5_sub.loc["2020-01":"2024-12"].corr()
    corr_pre.to_csv("outputs/02a_factor_corr_pre_2015_2019.csv")
    corr_post.to_csv("outputs/02b_factor_corr_post_2020_2024.csv")

    print("=========================================================================")
    print("STEP 3: MULTICOLLINEARITY (VIF) & FACTOR CORRELATION DIAGNOSTICS")
    print("=========================================================================")
    print("--- Variance Inflation Factors (VIF) Across All 3 Stages ---")
    print(vif_df.round(3), "\n")
    print("--- Cross-Factor Correlation Shift (Post 2020-24 minus Pre 2015-19) ---")
    print((corr_post - corr_pre).round(3), "\n")

    diag_rows = []
    for sector in SECTORS:
        for r_label, s_dt, e_dt in [
            ("Stage 2: Pre (15-19)", "2015-01", "2019-12"),
            ("Stage 3: Post (20-24)", "2020-01", "2024-12"),
        ]:
            y_s = excess_ret.loc[s_dt:e_dt, sector]
            X_s = sm.add_constant(factors.loc[s_dt:e_dt, FACTORS_FF5])
            ols_plain = sm.OLS(y_s, X_s).fit()
            bp_stat, bp_pval, _, _ = het_breuschpagan(ols_plain.resid, ols_plain.model.exog)
            lb_df = acorr_ljungbox(ols_plain.resid, lags=[3, 6], return_df=True)
            influence = ols_plain.get_influence()
            cooks_d = influence.cooks_distance[0]
            most_influential_idx = int(np.argmax(cooks_d))
            observation_dates = pd.to_datetime(y_s.index)
            qq_fig = sm.qqplot(ols_plain.resid, line="45", fit=True)
            qq_ax = qq_fig.axes[0]
            qq_ax.set_title(f"Q-Q Plot: {sector} | {r_label}")
            qq_ax.set_xlabel("Theoretical Quantiles")
            qq_ax.set_ylabel("Standardized Residual Quantiles")
            safe_regime = "stage2_pre" if "Stage 2" in r_label else "stage3_post"
            qq_fig.savefig(
                f"outputs/QQ_{sector}_{safe_regime}.png",
                dpi=200, bbox_inches="tight"
            )
            plt.close(qq_fig)
            diag_rows.append({
                "Sector": sector,
                "Regime": r_label,
                "Resid_SD": round(float(ols_plain.resid.std(ddof=6)), 4),
                "BP_Heterosk_Stat": round(float(bp_stat), 2),
                "BP_pval": round(float(bp_pval), 4),
                "LjungBox_Lag3_Stat": round(float(lb_df.loc[3, "lb_stat"]), 2),
                "LjungBox_Lag3_pval": round(float(lb_df.loc[3, "lb_pvalue"]), 4),
                "LjungBox_Lag6_Stat": round(float(lb_df.loc[6, "lb_stat"]), 2),
                "LjungBox_Lag6_pval": round(float(lb_df.loc[6, "lb_pvalue"]), 4),
                "CooksD_Count_Above_4_over_n": int(np.sum(cooks_d > 4.0 / len(cooks_d))),
                "Max_CooksD": round(float(np.max(cooks_d)), 6),
                "Most_Influential_Month": observation_dates[most_influential_idx].strftime("%Y-%m-%d"),
            })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv("outputs/03a_residual_hac_diagnostics.csv", index=False)

    print("=========================================================================")
    print("STEP 4: RESIDUAL DIAGNOSTICS (BP, LJUNG-BOX, COOKS DISTANCE, Q-Q PLOTS)")
    print("=========================================================================")
    print(diag_df.to_string(index=False), "\n")
    return vif_df, diag_df


# ==============================================================================
# 5. FULL OLS HYPOTHESIS TESTING & INTRA-REGIME WASHOUT (SECTION 2.4 & 4.2)
# ==============================================================================
def run_full_ols_hypothesis_tests(factors: pd.DataFrame, excess_ret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    regimes = [
        ("Stage 2: Pre-COVID (2015-2019)", "2015-01", "2019-12"),
        ("Stage 3: Post-COVID (2020-2024)", "2020-01", "2024-12"),
        ("Sub-Regime 3A: Crash/Stimulus (2020-2021)", "2020-01", "2021-12"),
        ("Sub-Regime 3B: Tightening/AI (2022-2024)", "2022-01", "2024-12"),
    ]
    models = [("CAPM", FACTORS_CAPM), ("FF3", FACTORS_FF3), ("FF5", FACTORS_FF5)]

    for sector in SECTORS:
        for regime_name, start, end in regimes:
            y_sub = excess_ret.loc[start:end, sector]
            for model_name, cols in models:
                X_sub = sm.add_constant(factors.loc[start:end, cols])
                fit = sm.OLS(y_sub, X_sub).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True)
                for p_name in fit.params.index:
                    pval = float(fit.pvalues[p_name])
                    clean_param = "Alpha" if p_name == "const" else FF5_DISPLAY_NAMES.get(p_name, p_name)
                    rows.append({
                        "Sector": sector,
                        "Regime": regime_name,
                        "Model": model_name,
                        "Parameter": clean_param,
                        "Coef": round(float(fit.params[p_name]), 4),
                        "HAC_SE": round(float(fit.bse[p_name]), 4),
                        "HAC_tStat": round(float(fit.tvalues[p_name]), 3),
                        "HAC_pval": pval,
                        "Sig_5pct": "Yes (*)" if pval < 0.05 else "No",
                        "In_Sample_R2": round(float(fit.rsquared), 4),
                        "Adj_R2": round(float(fit.rsquared_adj), 4),
                    })

    hyp_df = pd.DataFrame(rows)
    hyp_df.to_csv("outputs/03b_full_ols_hypothesis_tests.csv", index=False)

    print("=========================================================================")
    print("STEP 5: FULL FF5 HYPOTHESIS TESTS & INTRA-REGIME WASHOUT (SECTION 4.2)")
    print("=========================================================================")
    sub_wash = hyp_df[
        (hyp_df["Model"] == "FF5")
        & (hyp_df["Parameter"].isin(["Alpha", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]))
        & (hyp_df["Regime"].isin([
            "Stage 2: Pre-COVID (2015-2019)",
            "Stage 3: Post-COVID (2020-2024)",
            "Sub-Regime 3A: Crash/Stimulus (2020-2021)",
            "Sub-Regime 3B: Tightening/AI (2022-2024)",
        ]))
    ]
    print(sub_wash.pivot(index=["Sector", "Parameter"], columns="Regime", values="Coef").round(4), "\n")
    return hyp_df


def run_ta_followup_tests(factors: pd.DataFrame, excess_ret: pd.DataFrame, hyp_df: pd.DataFrame):
    """Additional TA-requested multiplicity, combined-exposure, and A4 tests."""
    stage3_alpha = hyp_df[
        (hyp_df["Model"] == "FF5")
        & (hyp_df["Regime"] == "Stage 3: Post-COVID (2020-2024)")
        & (hyp_df["Parameter"] == "Alpha")
    ][["Sector", "Coef", "HAC_SE", "HAC_tStat", "HAC_pval"]].copy()
    stage3_alpha["Holm_pval_6industries"] = multipletests(stage3_alpha["HAC_pval"].to_numpy(), method="holm")[1]
    stage3_alpha["Sig_Holm_5pct"] = np.where(stage3_alpha["Holm_pval_6industries"] < 0.05, "YES (*)", "No")
    stage3_alpha.to_csv("outputs/11_stage3_alpha_holm_6industries.csv", index=False)

    # Energy combined HML+CMA contrast, retaining their covariance in the Wald test.
    fit, _ = fit_interaction_model(factors, excess_ret, "Enrgy", FACTORS_FF5)
    contrast = np.zeros((1, len(fit.params)))
    contrast[0, fit.params.index.get_loc("D_x_HML5")] = 1.0
    contrast[0, fit.params.index.get_loc("D_x_CMA")] = 1.0
    test = fit.wald_test(contrast, scalar=True, use_f=False)
    combined_shift = float(fit.params["D_x_HML5"] + fit.params["D_x_CMA"])
    corr_pre = factors.loc["2015-01":"2019-12", FACTORS_FF5].corr().loc["HML5", "CMA"]
    corr_post = factors.loc["2020-01":"2024-12", FACTORS_FF5].corr().loc["HML5", "CMA"]
    pd.DataFrame([{
        "Sector": "Enrgy",
        "Combined_HML_CMA_Shift": combined_shift,
        "Wald_Chi2_1": float(test.statistic),
        "Raw_pval": float(test.pvalue),
        "HML_CMA_Correlation_Stage2": float(corr_pre),
        "HML_CMA_Correlation_Stage3": float(corr_post),
        "Interpretation": "Combined shift is not statistically distinguishable from zero; interpret HML and CMA rotations jointly."
    }]).to_csv("outputs/12_energy_combined_hml_cma_shift.csv", index=False)

    # Appendix A4: exploratory within-Stage-3 comparison (2020-21 vs. 2022-24).
    subregime_joint_rows = []
    subregime_factor_rows = []
    for sector in SECTORS:
        dates = factors.loc["2020-01":"2024-12"].index
        X = factors.loc["2020-01":"2024-12", FACTORS_FF5].copy()
        y = excess_ret.loc["2020-01":"2024-12", sector]
        post_3b = (dates >= pd.Timestamp("2022-01-01")).astype(float)
        design = pd.DataFrame(index=dates)
        design["const"] = 1.0
        for col in FACTORS_FF5:
            design[col] = X[col]
        design["D_3B"] = post_3b
        interaction_names = []
        for col in FACTORS_FF5:
            term = f"D3B_x_{col}"
            design[term] = post_3b * X[col]
            interaction_names.append(term)
        subfit = sm.OLS(y, design).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True
        )
        slope_idx = [subfit.params.index.get_loc(x) for x in interaction_names]
        slope_test = subfit.wald_test(np.eye(len(subfit.params))[slope_idx], scalar=True, use_f=False)
        all_idx = [subfit.params.index.get_loc("D_3B")] + slope_idx
        all_test = subfit.wald_test(np.eye(len(subfit.params))[all_idx], scalar=True, use_f=False)
        subregime_joint_rows.append({
            "Sector": sector,
            "n": int(len(y)),
            "Slope_Wald_Chi2_5": float(slope_test.statistic),
            "Slope_Raw_p": float(slope_test.pvalue),
            "AllParam_Wald_Chi2_6": float(all_test.statistic),
            "AllParam_Raw_p": float(all_test.pvalue),
        })
        fit_3a = sm.OLS(y.loc["2020-01":"2021-12"], sm.add_constant(X.loc["2020-01":"2021-12"])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True
        )
        fit_3b = sm.OLS(y.loc["2022-01":"2024-12"], sm.add_constant(X.loc["2022-01":"2024-12"])).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True
        )
        for col in FACTORS_FF5:
            display_name = FF5_DISPLAY_NAMES[col]
            delta = float(fit_3b.params[col] - fit_3a.params[col])
            pval = float(subfit.pvalues[f"D3B_x_{col}"])
            subregime_factor_rows.append({
                "Sector": sector,
                "Factor": display_name,
                "3A_Exposure": float(fit_3a.params[col]),
                "3B_Exposure": float(fit_3b.params[col]),
                "Change_3B_minus_3A": delta,
                "Raw_p": pval,
            })

    joint_df = pd.DataFrame(subregime_joint_rows)
    joint_df["Slope_Holm_p_6"] = multipletests(joint_df["Slope_Raw_p"], method="holm")[1]
    joint_df["AllParam_Holm_p_6"] = multipletests(joint_df["AllParam_Raw_p"], method="holm")[1]
    joint_df.to_csv("outputs/13A_appendix_A4A_subregime_joint_tests.csv", index=False)

    factor_df = pd.DataFrame(subregime_factor_rows)
    factor_df["Holm_p_30"] = multipletests(factor_df["Raw_p"], method="holm")[1]
    factor_df.to_csv("outputs/13B_appendix_A4B_subregime_factor_changes.csv", index=False)


# ==============================================================================
# 6. POOLED 120-MONTH STRUCTURAL BREAK TESTS, HOLM CORRECTION & SENSITIVITY
# ==============================================================================
def fit_interaction_model(
    factors: pd.DataFrame,
    excess_ret: pd.DataFrame,
    sector: str,
    cols: list[str],
    boundary: str = BREAK_DATE,
    lag: int = HAC_LAGS,
):
    X_120 = factors.loc["2015-01":"2024-12", cols].copy()
    y_120 = excess_ret.loc["2015-01":"2024-12", sector]
    D_t = (X_120.index >= pd.Timestamp(boundary)).astype(float)

    design = pd.DataFrame(index=X_120.index)
    design["const"] = 1.0
    for col in cols:
        design[col] = X_120[col]
    design["D_post"] = D_t
    slope_terms = []
    for col in cols:
        term = f"D_x_{col}"
        design[term] = D_t * X_120[col]
        slope_terms.append(term)

    fit = sm.OLS(y_120, design).fit(cov_type="HAC", cov_kwds={"maxlags": lag}, use_t=True)
    return fit, slope_terms


def run_detailed_chow_tests(factors: pd.DataFrame, excess_ret: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_model_rows = []
    ff5_detail_rows = []
    indiv_change_rows = []

    for sector in SECTORS:
        for m_name, cols in [("CAPM", FACTORS_CAPM), ("FF3", FACTORS_FF3), ("FF5", FACTORS_FF5)]:
            fit, slope_terms = fit_interaction_model(factors, excess_ret, sector, cols)

            # Evaluate BOTH primary 'Slopes only' (5 restrictions) and secondary 'All parameters' (6 restrictions)
            for test_type, break_cols in [
                ("Slopes only", slope_terms),
                ("All parameters", ["D_post"] + slope_terms),
            ]:
                R = np.zeros((len(break_cols), len(fit.params)))
                for r_i, c_name in enumerate(break_cols):
                    R[r_i, fit.params.index.get_loc(c_name)] = 1.0

                wald_chi2 = fit.wald_test(R, scalar=True, use_f=False)
                wald_f = fit.wald_test(R, scalar=True, use_f=True)

                all_model_rows.append({
                    "Sector": sector,
                    "Model": m_name,
                    "Test_Type": test_type,
                    "Restrictions": len(break_cols),
                    "Chow_Wald_Chi2": round(float(wald_chi2.statistic), 4),
                    "Chow_F_Stat": round(float(wald_f.statistic), 4),
                    "Chow_pval": float(wald_chi2.pvalue),
                })

            if m_name == "FF5":
                # Primary slopes-only test stats for FF5 detail table
                R_slopes = np.zeros((len(slope_terms), len(fit.params)))
                for r_i, c_name in enumerate(slope_terms):
                    R_slopes[r_i, fit.params.index.get_loc(c_name)] = 1.0
                w_slopes = fit.wald_test(R_slopes, scalar=True, use_f=False)
                wf_slopes = fit.wald_test(R_slopes, scalar=True, use_f=True)

                R_all = np.zeros((len(slope_terms) + 1, len(fit.params)))
                for r_i, c_name in enumerate(["D_post"] + slope_terms):
                    R_all[r_i, fit.params.index.get_loc(c_name)] = 1.0
                w_all = fit.wald_test(R_all, scalar=True, use_f=False)

                row = {
                    "Sector": sector,
                    "Slopes_Wald_Chi2": round(float(w_slopes.statistic), 4),
                    "Slopes_F_Stat": round(float(wf_slopes.statistic), 4),
                    "Slopes_pval": float(w_slopes.pvalue),
                    "AllParams_Wald_Chi2": round(float(w_all.statistic), 4),
                    "AllParams_pval": float(w_all.pvalue),
                    "Shift_Alpha": round(float(fit.params["D_post"]), 4),
                    "Shift_Alpha_pval": round(float(fit.pvalues["D_post"]), 4),
                }
                ci = fit.conf_int()
                for col in FACTORS_FF5:
                    clean_f = FF5_DISPLAY_NAMES[col]
                    term = f"D_x_{col}"
                    row[f"Shift_{clean_f}"] = round(float(fit.params[term]), 4)
                    row[f"Shift_{clean_f}_pval"] = round(float(fit.pvalues[term]), 4)

                    indiv_change_rows.append({
                        "Sector": sector,
                        "Factor": clean_f,
                        "Pre_Exposure": round(float(fit.params[col]), 4),
                        "Post_Exposure": round(float(fit.params[col] + fit.params[term]), 4),
                        "Change": round(float(fit.params[term]), 4),
                        "HAC_SE": round(float(fit.bse[term]), 4),
                        "CI_95_Lower": round(float(ci.loc[term, 0]), 4),
                        "CI_95_Upper": round(float(ci.loc[term, 1]), 4),
                        "Raw_pval": float(fit.pvalues[term]),
                    })
                ff5_detail_rows.append(row)

    chow_all_df = pd.DataFrame(all_model_rows)
    chow_all_df["Holm_pval"] = chow_all_df.groupby(["Model", "Test_Type"])["Chow_pval"].transform(
        lambda p: multipletests(p, method="holm")[1]
    )
    chow_all_df["Break_Holm_5pct"] = np.where(chow_all_df["Holm_pval"] < 0.05, "YES (*)", "No")

    chow_ff5_df = pd.DataFrame(ff5_detail_rows)
    chow_ff5_df["Slopes_Holm_pval"] = multipletests(chow_ff5_df["Slopes_pval"], method="holm")[1]
    chow_ff5_df["AllParams_Holm_pval"] = multipletests(chow_ff5_df["AllParams_pval"], method="holm")[1]
    chow_ff5_df["Break_Slopes_Holm_5pct"] = np.where(chow_ff5_df["Slopes_Holm_pval"] < 0.05, "YES (*)", "No")

    indiv_df = pd.DataFrame(indiv_change_rows)
    indiv_df["Holm_pval_30tests"] = multipletests(indiv_df["Raw_pval"], method="holm")[1]
    indiv_df["Sig_Holm_5pct"] = np.where(indiv_df["Holm_pval_30tests"] < 0.05, "YES (*)", "No")

    # Sensitivity checks: HAC bandwidth [3, 6, 12] and boundary ['2020-01-01', '2020-02-01', '2020-03-01']
    sens_rows = []
    for lag_val in [3, 6, 12]:
        for sector in SECTORS:
            fit, slope_terms = fit_interaction_model(factors, excess_ret, sector, FACTORS_FF5, BREAK_DATE, lag_val)
            R = np.zeros((len(slope_terms), len(fit.params)))
            for r_i, c_name in enumerate(slope_terms):
                R[r_i, fit.params.index.get_loc(c_name)] = 1.0
            w_stat = fit.wald_test(R, scalar=True, use_f=False)
            sens_rows.append({
                "Check_Type": "HAC_Lag",
                "Setting": f"lag={lag_val}",
                "Sector": sector,
                "Wald_Chi2": round(float(w_stat.statistic), 4),
                "Raw_pval": float(w_stat.pvalue),
            })
    for b_date in ["2020-01-01", "2020-02-01", "2020-03-01"]:
        for sector in SECTORS:
            fit, slope_terms = fit_interaction_model(factors, excess_ret, sector, FACTORS_FF5, b_date, HAC_LAGS)
            R = np.zeros((len(slope_terms), len(fit.params)))
            for r_i, c_name in enumerate(slope_terms):
                R[r_i, fit.params.index.get_loc(c_name)] = 1.0
            w_stat = fit.wald_test(R, scalar=True, use_f=False)
            sens_rows.append({
                "Check_Type": "Boundary",
                "Setting": b_date,
                "Sector": sector,
                "Wald_Chi2": round(float(w_stat.statistic), 4),
                "Raw_pval": float(w_stat.pvalue),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df["Holm_pval"] = sens_df.groupby(["Check_Type", "Setting"])["Raw_pval"].transform(
        lambda p: multipletests(p, method="holm")[1]
    )

    chow_all_df.to_csv("outputs/04a_chow_tests_capm_ff3_ff5.csv", index=False)
    chow_ff5_df.to_csv("outputs/04b_chow_ff5_parameter_shifts.csv", index=False)
    indiv_df.to_csv("outputs/04c_ff5_individual_factor_changes_holm.csv", index=False)
    sens_df.to_csv("outputs/04d_sensitivity_hac_and_boundary.csv", index=False)

    print("=========================================================================")
    print("STEP 6: STRUCTURAL BREAK TESTS (SLOPES-ONLY vs. ALL-PARAMS) & HOLM P-VALS")
    print("=========================================================================")
    print("--- Primary FF5 Slopes-Only vs. All-Parameters Joint Wald Tests (2015-2024) ---")
    print(
        chow_ff5_df[[
            "Sector", "Slopes_Wald_Chi2", "Slopes_pval", "Slopes_Holm_pval",
            "AllParams_Wald_Chi2", "AllParams_pval", "AllParams_Holm_pval",
        ]].round(4).to_string(index=False),
        "\n",
    )
    print("--- Individual FF5 Factor Shifts with 95% HAC CIs & 30-Test Holm Adjustment ---")
    print(indiv_df.round(4).to_string(index=False), "\n")
    print("--- Sensitivity to HAC Lag Bandwidth (Holm-Adjusted p-values) ---")
    print(
        sens_df[sens_df["Check_Type"] == "HAC_Lag"]
        .pivot(index="Sector", columns="Setting", values="Holm_pval")
        .loc[SECTORS]
        .round(4),
        "\n",
    )
    print("--- Sensitivity to Break Boundary Date (Holm-Adjusted p-values) ---")
    print(
        sens_df[sens_df["Check_Type"] == "Boundary"]
        .pivot(index="Sector", columns="Setting", values="Holm_pval")
        .loc[SECTORS]
        .round(4),
        "\n",
    )
    return chow_all_df, chow_ff5_df


# ==============================================================================
# 7. ROLLING 60M OLS, STANDARDIZED RIDGE-CV, OOS METRICS & PUBLICATION CHARTS
# ==============================================================================
def compute_oos_r2(y_true: pd.Series, y_pred: np.ndarray, y_train_mean: float) -> float:
    sse_model = np.sum((y_true.values - y_pred) ** 2)
    sse_bench = np.sum((y_true.values - y_train_mean) ** 2)
    return float(1.0 - (sse_model / sse_bench))


def rolling_60m_one_step_ahead(
    y: pd.Series, X: pd.DataFrame, window: int = 60
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    preds, params_hist, se_hist, r2_hist = {}, {}, {}, {}
    for t in range(window, len(y)):
        target_date = y.index[t]
        y_win = y.iloc[t - window : t]
        X_win = sm.add_constant(X.iloc[t - window : t], has_constant="add")
        fit_hac = sm.OLS(y_win, X_win).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True)
        params_hist[target_date] = fit_hac.params
        se_hist[target_date] = fit_hac.bse
        r2_hist[target_date] = float(fit_hac.rsquared)
        x_t = np.concatenate(([1.0], X.iloc[t].values))
        preds[target_date] = float(np.dot(x_t, fit_hac.params.values))
    return (
        pd.Series(preds),
        pd.DataFrame(params_hist).T,
        pd.DataFrame(se_hist).T,
        pd.Series(r2_hist),
    )


def run_models_and_charts(
    factors: pd.DataFrame,
    excess_ret: pd.DataFrame,
    industry_returns: pd.DataFrame,
    risk_free: pd.Series,
    stage3_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    hyp_df: pd.DataFrame,
    chow_all_df: pd.DataFrame,
    chow_ff5_df: pd.DataFrame,
):
    oos_rows = []
    sec41_rows = []
    ridge_rows = []
    disp_rows = []
    rolling_ff5_betas = {}
    rolling_ff5_ses = {}
    rolling_ff5_r2 = {}

    core_candidates = ["Static CAPM", "Static FF3", "Static FF5", "Ridge FF5 (L2)", "Rolling 60m FF5"]

    for sector in SECTORS:
        y = excess_ret[sector]
        y_pre = y.loc["2015-01":"2019-12"]
        y_post = y.loc["2020-01":"2024-12"]
        y_train_mean = float(y_pre.mean())

        preds_dict = {}
        fit_static_ff5 = None
        for m_name, cols in [("Static CAPM", FACTORS_CAPM), ("Static FF3", FACTORS_FF3), ("Static FF5", FACTORS_FF5)]:
            X_tr = sm.add_constant(factors.loc["2015-01":"2019-12", cols])
            X_te = sm.add_constant(factors.loc["2020-01":"2024-12", cols])
            fit_s = sm.OLS(y_pre, X_tr).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}, use_t=True)
            preds_dict[m_name] = fit_s.predict(X_te).values
            if m_name == "Static FF5":
                fit_static_ff5 = fit_s

        # Saba's standardized Ridge pipeline tuned with expanding TimeSeriesSplit on 2015-2019 only
        ridge_search = GridSearchCV(
            Pipeline([("scale", StandardScaler()), ("ridge", Ridge())]),
            {"ridge__alpha": RIDGE_ALPHAS},
            scoring="neg_mean_squared_error",
            cv=TimeSeriesSplit(n_splits=3),
            refit=True,
        )
        ridge_search.fit(factors.loc["2015-01":"2019-12", FACTORS_FF5], y_pre)
        preds_dict["Ridge FF5 (L2)"] = ridge_search.predict(factors.loc["2020-01":"2024-12", FACTORS_FF5])

        best_pipe = ridge_search.best_estimator_
        unscaled_ridge_coefs = best_pipe.named_steps["ridge"].coef_ / best_pipe.named_steps["scale"].scale_

        r_row = {
            "Sector": sector,
            "Ridge_Alpha": float(ridge_search.best_params_["ridge__alpha"]),
            "CV_Val_MSE": round(float(-ridge_search.best_score_), 6),
        }
        for idx_f, col in enumerate(FACTORS_FF5):
            clean_f = FF5_DISPLAY_NAMES[col]
            r_row[f"OLS_{clean_f}"] = round(float(fit_static_ff5.params[col]), 4)
            r_row[f"Ridge_{clean_f}"] = round(float(unscaled_ridge_coefs[idx_f]), 4)
        ridge_rows.append(r_row)

        for m_name, cols in [
            ("Rolling 60m CAPM", FACTORS_CAPM),
            ("Rolling 60m FF3", FACTORS_FF3),
            ("Rolling 60m FF5", FACTORS_FF5),
        ]:
            r_preds, r_params, r_ses, r_r2 = rolling_60m_one_step_ahead(y, factors[cols], window=60)
            preds_dict[m_name] = r_preds.loc["2020-01":"2024-12"].values
            if m_name == "Rolling 60m FF5":
                r_params = r_params.rename(columns=FF5_DISPLAY_NAMES)
                r_ses = r_ses.rename(columns=FF5_DISPLAY_NAMES)
                rolling_ff5_betas[sector] = r_params
                rolling_ff5_ses[sector] = r_ses
                rolling_ff5_r2[sector] = r_r2

                for p_col in ["Mkt-RF", "HML"]:
                    pre_s = r_params.loc["2015-01":"2019-12", p_col]
                    post_s = r_params.loc["2020-01":"2024-12", p_col]
                    disp_rows.append({
                        "Sector": sector,
                        "Metric": p_col,
                        "Pre_SD": round(float(pre_s.std()), 4),
                        "Post_SD": round(float(post_s.std()), 4),
                        "Pre_Range": f"[{pre_s.min():.3f}, {pre_s.max():.3f}]",
                        "Post_Range": f"[{post_s.min():.3f}, {post_s.max():.3f}]",
                    })
                r2_pre_s = r_r2.loc["2015-01":"2019-12"]
                r2_post_s = r_r2.loc["2020-01":"2024-12"]
                disp_rows.append({
                    "Sector": sector,
                    "Metric": "Rolling_R2",
                    "Pre_SD": round(float(r2_pre_s.std()), 4),
                    "Post_SD": round(float(r2_post_s.std()), 4),
                    "Pre_Range": f"[{r2_pre_s.min():.3f}, {r2_pre_s.max():.3f}]",
                    "Post_Range": f"[{r2_post_s.min():.3f}, {r2_post_s.max():.3f}]",
                })

        rmses = {}
        for m_name, y_hat in preds_dict.items():
            rmse_val = float(np.sqrt(mean_squared_error(y_post, y_hat)))
            mae_val = float(mean_absolute_error(y_post, y_hat))
            r2_val = compute_oos_r2(y_post, y_hat, y_train_mean)
            rmses[m_name] = rmse_val
            oos_rows.append({
                "Sector": sector,
                "Model": m_name,
                "OOS_RMSE_2020_2024": round(rmse_val, 4),
                "OOS_RMSE_pct_pts": round(rmse_val * 100, 3),
                "OOS_MAE_2020_2024": round(mae_val, 4),
                "OOS_MAE_pct_pts": round(mae_val * 100, 3),
                "OOS_R2_StaticMean": round(r2_val, 4),
            })

        best_core = min(core_candidates, key=lambda m: rmses[m])
        best_all7 = min(rmses, key=rmses.get)

        s_sub = stage3_df[stage3_df["Sector"] == sector].set_index("Stage")
        b_s1 = s_sub.loc["Stage 1: Buffer (2010-2014)", "Beta_Mkt"]
        b_s2 = s_sub.loc["Stage 2: Pre-COVID (2015-2019)", "Beta_Mkt"]
        b_s3 = s_sub.loc["Stage 3: Post-COVID (2020-2024)", "Beta_Mkt"]
        h_s2 = s_sub.loc["Stage 2: Pre-COVID (2015-2019)", "HML"]
        h_s3 = s_sub.loc["Stage 3: Post-COVID (2020-2024)", "HML"]

        c_row = chow_ff5_df[chow_ff5_df["Sector"] == sector].iloc[0]
        star = "*" if c_row["Slopes_Holm_pval"] < 0.05 else ""
        chow_str = (
            f"Chi2={c_row['Slopes_Wald_Chi2']:.2f} "
            f"(p={c_row['Slopes_pval']:.4f}, Holm={c_row['Slopes_Holm_pval']:.4f}{star})"
        )

        sec41_rows.append({
            "Sector": sector,
            "Beta_S1_S2_S3": f"{b_s1:.2f} -> {b_s2:.2f} -> {b_s3:.2f}",
            "FF5_Beta_Pre_Post": f"{b_s2:.3f} -> {b_s3:.3f}",
            "FF5_HML_Pre_Post": f"{h_s2:+.3f} -> {h_s3:+.3f}",
            "Slopes_Chow_Holm": chow_str,
            "Static_FF3_RMSE_pp": round(rmses["Static FF3"] * 100, 3),
            "Static_FF5_RMSE_pp": round(rmses["Static FF5"] * 100, 3),
            "Ridge_FF5_RMSE_pp": round(rmses["Ridge FF5 (L2)"] * 100, 3),
            "Rolling_60m_FF5_RMSE_pp": round(rmses["Rolling 60m FF5"] * 100, 3),
            "Best_Core_OOS_Model": best_core,
            "Best_All7_OOS_Model": best_all7,
        })

    oos_df = pd.DataFrame(oos_rows)
    sec41_df = pd.DataFrame(sec41_rows)
    ridge_df = pd.DataFrame(ridge_rows)
    disp_df = pd.DataFrame(disp_rows)

    oos_df.to_csv("outputs/05_all_models_oos_metrics.csv", index=False)
    sec41_df.to_csv("outputs/06_section_4_1_master_table.csv", index=False)
    ridge_df.to_csv("outputs/07_ridge_vs_ols_weights.csv", index=False)
    pd.concat(rolling_ff5_betas, names=["Sector", "Date"]).to_csv("outputs/08_rolling_ff5_all_betas.csv")
    pd.DataFrame(rolling_ff5_r2).to_csv("outputs/09_rolling_ff5_r2_series.csv")
    disp_df.to_csv("outputs/10_rolling_parameter_dispersion.csv", index=False)

    print("=========================================================================")
    print("STEP 7: STANDARDIZED RIDGE SHRINKAGE & ROLLING DISPERSION DIAGNOSTICS")
    print("=========================================================================")
    print("--- OLS vs. Standardized Time-Series Ridge Weights (Trained on 2015-2019) ---")
    print(ridge_df.to_string(index=False), "\n")
    print("--- Rolling 60m Parameter & R^2 Dispersion (2015-19 vs. 2020-24) ---")
    print(disp_df.to_string(index=False), "\n")

    print("=========================================================================")
    print("STEP 8: ALL-MODEL HELD-OUT CONDITIONAL FIT (STAGE 3: 2020-2024, n = 60)")
    print("=========================================================================")
    print("--- Monthly RMSE in Percentage Points Across All 7 Candidates ---")
    print(oos_df.pivot(index="Sector", columns="Model", values="OOS_RMSE_pct_pts").loc[SECTORS].round(3), "\n")
    print("--- Monthly MAE in Percentage Points Across All 7 Candidates ---")
    print(oos_df.pivot(index="Sector", columns="Model", values="OOS_MAE_pct_pts").loc[SECTORS].round(3), "\n")
    print("--- Out-of-Sample R^2 (Using Constant 2015-2019 Historical Training Mean) ---")
    print(oos_df.pivot(index="Sector", columns="Model", values="OOS_R2_StaticMean").loc[SECTORS].round(4), "\n")

    print("=========================================================================")
    print("STEP 9: SECTION 4.1 MASTER TABLE (READY TO POPULATE YOUR DRAFT)")
    print("=========================================================================")
    print(sec41_df.to_string(index=False), "\n")

    # ==========================================================================
    # STEP 10: PUBLICATION-GRADE VISUALIZATION SUITE (300 DPI)
    # ==========================================================================
    # FIGURE 1: FULL 180-MONTH THREE-STAGE TIMELINE & ROLLING BETA (2010-2024)
    fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
    for row_idx, (pair_title, sec_l, sec_r) in enumerate(CONTRAST_PAIRS):
        for col_idx, sector in enumerate([sec_l, sec_r]):
            ax = axes[row_idx, col_idx]
            s_sub = stage3_df[stage3_df["Sector"] == sector].set_index("Stage")

            ax.axvspan(pd.Timestamp("2010-01-01"), pd.Timestamp("2014-12-31"), color="#ECEFF1", alpha=0.85, zorder=0)
            ax.axvspan(pd.Timestamp("2015-01-01"), pd.Timestamp("2019-12-31"), color="#E3F2FD", alpha=0.80, zorder=0)
            ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"), color="#FFEBEE", alpha=0.75, zorder=0)

            stage_spans = [
                ("Stage 1: Buffer (2010-2014)", "2010-01-31", "2014-12-31", "#546E7A"),
                ("Stage 2: Pre-COVID (2015-2019)", "2015-01-31", "2019-12-31", "#1565C0"),
                ("Stage 3: Post-COVID (2020-2024)", "2020-01-31", "2024-12-31", "#C62828"),
            ]
            for st_key, x0, x1, c_hex in stage_spans:
                b_val = s_sub.loc[st_key, "Beta_Mkt"]
                ax.hlines(
                    b_val, pd.Timestamp(x0), pd.Timestamp(x1),
                    colors=c_hex, linestyles="--", linewidth=2.2, zorder=4,
                    label=f"{st_key.split(':')[0]} Static Beta" if (row_idx == 0 and col_idx == 0) else "",
                )

            r_beta = rolling_ff5_betas[sector]["Mkt-RF"]
            r_se = rolling_ff5_ses[sector]["Mkt-RF"]
            ax.plot(
                r_beta.index, r_beta.values, color="#111111", linewidth=2.0, zorder=5,
                label="Rolling 60m Beta (2015-24)" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.fill_between(
                r_beta.index, r_beta.values - 1.96 * r_se.values, r_beta.values + 1.96 * r_se.values,
                color="#90A4AE", alpha=0.25, zorder=3,
                label="95% HAC Band" if (row_idx == 0 and col_idx == 0) else "",
            )

            ax.axvline(pd.Timestamp("2015-01-01"), color="#455A64", linestyle=":", linewidth=1.3, zorder=5)
            ax.axvline(pd.Timestamp("2020-01-01"), color="#B22222", linestyle="--", linewidth=1.5, zorder=5)

            b1 = s_sub.loc["Stage 1: Buffer (2010-2014)", "Beta_Mkt"]
            b2 = s_sub.loc["Stage 2: Pre-COVID (2015-2019)", "Beta_Mkt"]
            b3 = s_sub.loc["Stage 3: Post-COVID (2020-2024)", "Beta_Mkt"]
            c_row = chow_ff5_df[chow_ff5_df["Sector"] == sector].iloc[0]
            h_pval = c_row["Slopes_Holm_pval"]
            star = "*" if h_pval < 0.05 else ""

            ax.text(
                0.02, 0.10,
                f"Stage Beta: {b1:.2f} -> {b2:.2f} -> {b3:.2f} | Slopes Holm p={h_pval:.4f}{star}",
                transform=ax.transAxes, fontsize=8.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), zorder=6,
            )
            ax.set_title(SECTOR_LABELS[sector], fontsize=10.5, fontweight="bold", loc="left")
            ax.set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2024-12-31"))
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.grid(True, linestyle="--", alpha=0.25)

        axes[row_idx, 0].set_ylabel(pair_title, fontsize=9.5, fontweight="bold", color="#1B365D")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=True, fontsize=8.8)
    fig.suptitle(
        "Figure 1: Full 180-Month Three-Stage Analysis - Static Stage Betas vs. Rolling 60m Trajectory (2010-2024)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.figtext(
        0.5, 0.955,
        "Stage 1 (2010-14 Buffer) | Stage 2 (2015-19 Pre-COVID Baseline) | Stage 3 (2020-24 Post-COVID Stress)",
        ha="center", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.01, 1.0, 0.925])
    plt.savefig("outputs/Fig1_Three_Stage_Timeline_2010_2024.png", dpi=300)
    plt.show()

    # ==========================================================================
    # FIGURE 2: GROUPED HORIZONTAL REGIME BARS + HAC SIGNIFICANCE STARS (*)
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), sharey=True, facecolor="white")
    y_base = np.arange(len(SECTORS))
    bar_h = 0.25

    panel_specs_f2 = [
        ("Beta_Mkt", "Beta_pval", "A. Market Beta (beta_i) Across Regimes", "FF5 Market Beta (beta_i)", 0.0, "{:+.2f}"),
        ("HML", "HML_pval", "B. Value vs. Growth Tilt (h_i)", "FF5 HML5 Loading (h_i)", 0.0, "{:+.2f}"),
        ("In_Sample_R2", None, "C. Explanatory Power (FF5 R^2)", "In-Sample R^2", None, "{:.2f}"),
    ]

    for ax, (col_name, pval_col, p_title, x_lbl, ref_val, fmt_str) in zip(axes, panel_specs_f2):
        ax.set_facecolor("white")
        for s_i in range(len(SECTORS)):
            if s_i % 2 == 0:
                ax.axhspan(s_i - 0.45, s_i + 0.45, color="#F6F8FA", zorder=0)

        for idx_st, (st_name, _, _, col_hex) in enumerate(THREE_STAGES):
            sub = stage3_df[stage3_df["Stage"] == st_name].set_index("Sector").loc[SECTORS]
            vals = sub[col_name].values
            pvals = sub[pval_col].values if pval_col else np.ones(len(SECTORS))
            y_pos = y_base + (idx_st - 1) * bar_h

            bars = ax.barh(
                y_pos,
                vals,
                height=bar_h * 0.88,
                color=col_hex,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
                label=st_name if ax == axes[0] else "",
            )
            for bar, val, pv in zip(bars, vals, pvals):
                star = "*" if (pval_col and pv < 0.05) else ""
                pad = 0.012 if val >= 0 else -0.012
                ax.text(
                    val + pad,
                    bar.get_y() + bar.get_height() / 2.0,
                    fmt_str.format(val) + star,
                    va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=7.9,
                    fontweight="bold" if (idx_st == 2 or star) else "normal",
                    color=col_hex,
                )

        if ref_val is not None:
            ax.axvline(ref_val, color="#24292F", linewidth=1.0, zorder=4)

        ax.set_title(p_title, fontsize=11.2, fontweight="bold", loc="left", pad=10)
        ax.set_xlabel(x_lbl, fontsize=9.8, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.30, zorder=1)
        xmin, xmax = ax.get_xlim()
        span = max(xmax - xmin, 0.1)
        ax.set_xlim(xmin - (0.20 * span if xmin < 0 else 0.02), xmax + 0.24 * span)

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels([SECTOR_LABELS[s] for s in SECTORS], fontsize=9.8, fontweight="bold")
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=3, frameon=True, facecolor="white", fontsize=9.2,
    )
    fig.suptitle(
        "Figure 2: Three-Stage Regime Progression - Stage 1 (2010-14) vs. Stage 2 (2015-19) vs. Stage 3 (2020-24)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    note_f2 = "Note: * denotes statistical significance at the 5% level using Newey-West HAC standard errors (maxlags = 3, t-reference)."
    plt.figtext(0.5, 0.008, note_f2, ha="center", fontsize=8.5, color="#57606A")
    plt.tight_layout(rect=[0.0, 0.025, 1.0, 0.90])
    plt.savefig("outputs/Fig2_Three_Stage_Side_by_Side_Comparison.png", dpi=300, facecolor="white")
    plt.show()

    # FIGURE 3: MACRO REGIME CONTEXT (180M CUMULATIVE RETURNS & VOLATILITY)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]}
    )
    sector_colors = {
        "BusEq": "#1565C0", "Shops": "#42A5F5", "NoDur": "#2E7D32",
        "Hlth": "#81C784", "Enrgy": "#C62828", "Money": "#EF6C00",
    }
    for sector in SECTORS:
        # Relative wealth: compound gross industry returns relative to gross RF returns.
        relative_gross_return = (1.0 + industry_returns[sector]) / (1.0 + risk_free)
        cum_wealth = relative_gross_return.cumprod()
        # Annualized standard deviation of monthly excess returns, expressed in percent.
        roll_vol_12m = excess_ret[sector].rolling(12).std() * np.sqrt(12) * 100.0
        ax_top.plot(
            cum_wealth.index, cum_wealth.values, linewidth=2.0,
            color=sector_colors[sector], label=SECTOR_LABELS[sector],
        )
        ax_bot.plot(roll_vol_12m.index, roll_vol_12m.values, linewidth=1.7, color=sector_colors[sector])

    for ax in (ax_top, ax_bot):
        ax.axvspan(pd.Timestamp("2010-01-01"), pd.Timestamp("2014-12-31"), color="#ECEFF1", alpha=0.80, zorder=0)
        ax.axvspan(pd.Timestamp("2015-01-01"), pd.Timestamp("2019-12-31"), color="#E3F2FD", alpha=0.70, zorder=0)
        ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"), color="#FFEBEE", alpha=0.65, zorder=0)
        ax.axvline(pd.Timestamp("2015-01-01"), color="#455A64", linestyle=":", linewidth=1.3)
        ax.axvline(pd.Timestamp("2020-01-01"), color="#B22222", linestyle="--", linewidth=1.5)
        ax.grid(True, linestyle="--", alpha=0.25)

    ax_top.set_ylabel("Relative Industry Wealth Index (Initial = 1.0)", fontsize=10.5, fontweight="bold")
    ax_top.set_title(
        "A. Relative Industry Wealth Index Across All Three 60-Month Stages (2010-2024)",
        fontsize=11, fontweight="bold", loc="left",
    )
    ax_top.legend(loc="upper left", ncol=3, frameon=True, fontsize=8.8)
    ax_bot.set_ylabel("Annualized Excess-Return Volatility (%)", fontsize=10.5, fontweight="bold")
    ax_bot.set_title(
        "B. Rolling 12-Month Return Volatility - Low-Volatility Stage 2 Baseline vs. Stage 3 COVID Shock",
        fontsize=11, fontweight="bold", loc="left",
    )
    ax_bot.set_xlim(pd.Timestamp("2010-01-01"), pd.Timestamp("2024-12-31"))
    ax_bot.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(
        "Figure 3: Macroeconomic Regime Context Across Stage 1 (2010-14), Stage 2 (2015-19), and Stage 3 (2020-24)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    plt.savefig("outputs/Fig3_Three_Stage_Returns_and_Volatility_2010_2024.png", dpi=300)
    plt.show()

    # FIGURE 4A: ROLLING 60M VALUE/GROWTH LOADING (HML5) BY CONTRAST PAIR (2015-2024)
    fig, axes = plt.subplots(3, 2, figsize=(16, 11.5), sharex=True)
    for row_idx, (pair_title, sec_l, sec_r) in enumerate(CONTRAST_PAIRS):
        for col_idx, sector in enumerate([sec_l, sec_r]):
            ax = axes[row_idx, col_idx]
            s_hml = rolling_ff5_betas[sector]["HML"]
            se_hml = rolling_ff5_ses[sector]["HML"]
            s_sub = stage3_df[stage3_df["Sector"] == sector].set_index("Stage")
            h_pre = s_sub.loc["Stage 2: Pre-COVID (2015-2019)", "HML"]
            h_post = s_sub.loc["Stage 3: Post-COVID (2020-2024)", "HML"]

            ax.axvspan(pd.Timestamp("2015-01-01"), pd.Timestamp("2019-12-31"), color="#F0F4F8", alpha=0.85, zorder=0)
            ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"), color="#FDF2F2", alpha=0.75, zorder=0)
            ax.plot(
                s_hml.index, s_hml.values, color="#1B7837", linewidth=2.3, zorder=4,
                label="Rolling 60m HML5 (h_i)" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.fill_between(
                s_hml.index, s_hml.values - 1.96 * se_hml.values, s_hml.values + 1.96 * se_hml.values,
                color="#5AAE61", alpha=0.20, zorder=3,
                label="95% HAC Band" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axhline(
                h_pre, color="#1F2937", linestyle="--", linewidth=1.3, zorder=3,
                label="Static Pre-COVID (15-19) HML5" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6, zorder=2)
            ax.axvline(
                pd.Timestamp("2020-01-31"), color="#B22222", linestyle="--", linewidth=1.4, zorder=5,
                label="Jan 2020 Boundary" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axvline(
                pd.Timestamp("2022-03-31"), color="#D95F02", linestyle=":", linewidth=1.4, zorder=5,
                label="Mar 2022 Fed Tightening" if (row_idx == 0 and col_idx == 0) else "",
            )

            ax.text(
                0.025, 0.12, f"Static HML5: {h_pre:+.3f} -> {h_post:+.3f}",
                transform=ax.transAxes, fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), zorder=6,
            )
            ax.set_title(SECTOR_LABELS[sector], fontsize=10.5, fontweight="bold", loc="left")
            ax.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31"))
            ax.xaxis.set_major_locator(mdates.YearLocator(1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.grid(True, linestyle="--", alpha=0.25)
        axes[row_idx, 0].set_ylabel(pair_title, fontsize=9.5, fontweight="bold", color="#1B5E20")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=True, fontsize=8.8)
    fig.suptitle(
        "Figure 4A: Value vs. Growth Rotation - Rolling 60-Month FF5 HML5 Loading (2015-2024)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.figtext(
        0.5, 0.955,
        "Positive values indicate Value tilt; negative values indicate Growth tilt | Dashed line = Pre-COVID baseline",
        ha="center", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.01, 1.0, 0.925])
    plt.savefig("outputs/Fig4a_Rolling_HML_Value_Rotation_2015_2024.png", dpi=300)
    plt.show()

    # FIGURE 4B: EXPLANATORY POWER STABILITY - ROLLING 60M FF5 R^2 (2015-2024)
    fig, axes = plt.subplots(3, 2, figsize=(16, 11.5), sharex=True)
    for row_idx, (pair_title, sec_l, sec_r) in enumerate(CONTRAST_PAIRS):
        for col_idx, sector in enumerate([sec_l, sec_r]):
            ax = axes[row_idx, col_idx]
            s_r2 = rolling_ff5_r2[sector]
            s_sub = stage3_df[stage3_df["Sector"] == sector].set_index("Stage")
            r2_pre = s_sub.loc["Stage 2: Pre-COVID (2015-2019)", "In_Sample_R2"]
            r2_post = s_sub.loc["Stage 3: Post-COVID (2020-2024)", "In_Sample_R2"]

            ax.axvspan(pd.Timestamp("2015-01-01"), pd.Timestamp("2019-12-31"), color="#F0F4F8", alpha=0.85, zorder=0)
            ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"), color="#FDF2F2", alpha=0.75, zorder=0)
            ax.plot(
                s_r2.index, s_r2.values, color="#6A1B9A", linewidth=2.3, zorder=4,
                label="Rolling 60m FF5 R^2" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axhline(
                r2_pre, color="#1F2937", linestyle="--", linewidth=1.3, zorder=3,
                label="Static Pre-COVID (15-19) R^2" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axvline(
                pd.Timestamp("2020-01-31"), color="#B22222", linestyle="--", linewidth=1.4, zorder=5,
                label="Jan 2020 Boundary" if (row_idx == 0 and col_idx == 0) else "",
            )
            ax.axvline(
                pd.Timestamp("2022-03-31"), color="#D95F02", linestyle=":", linewidth=1.4, zorder=5,
                label="Mar 2022 Fed Tightening" if (row_idx == 0 and col_idx == 0) else "",
            )

            ax.text(
                0.025, 0.12, f"Static R^2: {r2_pre:.2f} -> {r2_post:.2f} | Min Rolling R^2: {s_r2.min():.2f}",
                transform=ax.transAxes, fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92), zorder=6,
            )
            ax.set_title(SECTOR_LABELS[sector], fontsize=10.5, fontweight="bold", loc="left")
            ax.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2024-12-31"))
            ax.xaxis.set_major_locator(mdates.YearLocator(1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.grid(True, linestyle="--", alpha=0.25)
        axes[row_idx, 0].set_ylabel(pair_title, fontsize=9.5, fontweight="bold", color="#4A148C")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, fontsize=9)
    fig.suptitle(
        "Figure 4B: Explanatory Power Stability - Rolling 60-Month FF5 R^2 Trajectory (2015-2024)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.figtext(
        0.5, 0.955,
        "Evaluates whether Fama-French factors retained explanatory power or ceded variance to idiosyncratic shocks",
        ha="center", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.01, 1.0, 0.925])
    plt.savefig("outputs/Fig4b_Rolling_Explanatory_Power_R2_2015_2024.png", dpi=300)
    plt.show()

    # ==========================================================================
    # FIGURE 5: HELD-OUT CONDITIONAL FIT ERROR (RMSE pp) & EXPLANATORY POWER (R^2)
    # ==========================================================================
    fig, (ax_rmse, ax_r2) = plt.subplots(
        1,
        2,
        figsize=(17.5, 7.8),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.0]},
        facecolor="white",
    )

    core_5 = [
        ("Static CAPM", "#6C757D"),
        ("Static FF3", "#1F6FEB"),
        ("Static FF5", "#D95F02"),
        ("Ridge FF5 (L2)", "#7B1FA2"),
        ("Rolling 60m FF5", "#1B7837"),
    ]
    core_model_names = [m for m, _ in core_5]

    piv_rmse = oos_df.pivot(index="Sector", columns="Model", values="OOS_RMSE_pct_pts").loc[SECTORS]
    piv_r2 = oos_df.pivot(index="Sector", columns="Model", values="OOS_R2_StaticMean").loc[SECTORS]

    y_idx = np.arange(len(SECTORS))
    n_m = len(core_5)
    bar_h = 0.155
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_h

    for ax in (ax_rmse, ax_r2):
        ax.set_facecolor("white")
        for s_i in range(len(SECTORS)):
            if s_i % 2 == 0:
                ax.axhspan(s_i - 0.46, s_i + 0.46, color="#F6F8FA", zorder=0)

    rmse_vals_all = piv_rmse[core_model_names].values
    rmse_max = float(np.nanmax(rmse_vals_all))
    rmse_pad = rmse_max * 0.012

    best_rmse_per_sec = piv_rmse[core_model_names].min(axis=1)
    for (m_name, c_hex), y_off in zip(core_5, offsets):
        vals = piv_rmse[m_name].values
        bars = ax_rmse.barh(
            y_idx + y_off,
            vals,
            height=bar_h * 0.88,
            color=c_hex,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            label=m_name,
        )
        for s_i, (bar, v) in enumerate(zip(bars, vals)):
            is_best = np.isclose(v, best_rmse_per_sec.iloc[s_i], atol=1e-6)
            lbl = f"{v:.2f}%" + (" *" if is_best else "")
            ax_rmse.text(
                v + rmse_pad,
                bar.get_y() + bar.get_height() / 2.0,
                lbl,
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight="bold" if (is_best or m_name == "Static FF5") else "normal",
                color=c_hex,
            )

    ax_rmse.set_xlim(0.0, rmse_max * 1.18)
    ax_rmse.set_xlabel("Held-Out Monthly RMSE in Percentage Points (2020-2024, Lower = Better)", fontsize=9.6, fontweight="bold")
    ax_rmse.set_title("A. Held-Out Conditional Fit Error (RMSE pp)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax_rmse.grid(axis="x", linestyle="--", alpha=0.30, zorder=1)

    r2_vals_all = piv_r2[core_model_names].values
    r2_min = float(np.nanmin(r2_vals_all))
    r2_max = float(np.nanmax(r2_vals_all))
    r2_span = max(r2_max - min(0.0, r2_min), 0.2)
    r2_pad = r2_span * 0.014

    best_r2_per_sec = piv_r2[core_model_names].max(axis=1)
    for (m_name, c_hex), y_off in zip(core_5, offsets):
        vals = piv_r2[m_name].values
        bars = ax_r2.barh(
            y_idx + y_off,
            vals,
            height=bar_h * 0.88,
            color=c_hex,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        for s_i, (bar, v) in enumerate(zip(bars, vals)):
            is_best = np.isclose(v, best_r2_per_sec.iloc[s_i], atol=1e-6)
            lbl = f"{v:+.2f}" + (" *" if is_best else "")
            pad = r2_pad if v >= 0 else -r2_pad
            ax_r2.text(
                v + pad,
                bar.get_y() + bar.get_height() / 2.0,
                lbl,
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=7.5,
                fontweight="bold" if (is_best or m_name == "Static FF5") else "normal",
                color=c_hex,
            )

    ax_r2.axvline(0.0, color="#24292F", linewidth=1.0, zorder=4)
    x_lo = min(0.0, r2_min - 0.16 * r2_span)
    x_hi = max(0.15, r2_max + 0.16 * r2_span)
    ax_r2.set_xlim(x_lo, x_hi)
    ax_r2.set_xlabel("Held-Out R^2 vs. Historical Training Mean (2020-2024, Higher = Better)", fontsize=9.6, fontweight="bold")
    ax_r2.set_title("B. Held-Out Conditional Explanatory Power (R^2)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax_r2.grid(axis="x", linestyle="--", alpha=0.30, zorder=1)

    ax_rmse.set_yticks(y_idx)
    ax_rmse.set_yticklabels([SECTOR_LABELS[s] for s in SECTORS], fontsize=9.8, fontweight="bold")
    ax_rmse.invert_yaxis()

    handles, labels = ax_rmse.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=5, frameon=True, facecolor="white", fontsize=9.2,
    )
    fig.suptitle(
        "Figure 5: Stage 3 (2020-2024) Held-Out Conditional Fit Error (RMSE pp) & Explanatory Power (R^2)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    note_f5 = "Note: * marks the best-performing core specification in each sector (lowest RMSE / highest R^2); Ridge uses standardized TS-CV."
    plt.figtext(0.5, 0.008, note_f5, ha="center", fontsize=8.5, color="#57606A")
    plt.tight_layout(rect=[0.0, 0.025, 1.0, 0.88], w_pad=2.5)
    plt.savefig("outputs/Fig5_OOS_RMSE_and_R2_Model_Comparison.png", dpi=300, facecolor="white")
    plt.show()

    # FIGURE 6: STRUCTURAL BREAK HEATMAP & THREE-STAGE VIF DIAGNOSTICS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    clean_factors = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
    shift_cols = [f"Shift_{f}" for f in clean_factors]
    pval_cols = [f"Shift_{f}_pval" for f in clean_factors]
    shift_mat = chow_ff5_df.set_index("Sector").loc[SECTORS, shift_cols].values
    pval_mat = chow_ff5_df.set_index("Sector").loc[SECTORS, pval_cols].values

    vmax = np.max(np.abs(shift_mat))
    im = ax1.imshow(shift_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for r_i in range(len(SECTORS)):
        for c_i in range(len(clean_factors)):
            val = shift_mat[r_i, c_i]
            pv = pval_mat[r_i, c_i]
            star = "*" if pv < 0.05 else ""
            ax1.text(
                c_i, r_i, f"{val:+.3f}{star}", ha="center", va="center", fontsize=9.5,
                fontweight="bold" if star else "normal", color="white" if abs(val) > vmax * 0.58 else "#111111",
            )

    y_tick_labels = [
        f"{s} (Holm p={chow_ff5_df.set_index('Sector').loc[s, 'Slopes_Holm_pval']:.3f}"
        f"{'*' if chow_ff5_df.set_index('Sector').loc[s, 'Slopes_Holm_pval'] < 0.05 else ''})"
        for s in SECTORS
    ]
    ax1.set_xticks(np.arange(len(clean_factors)))
    ax1.set_xticklabels([f"Delta {f}" for f in clean_factors], fontsize=10, fontweight="bold")
    ax1.set_yticks(np.arange(len(SECTORS)))
    ax1.set_yticklabels(y_tick_labels, fontsize=9.2, fontweight="bold")
    title_ax1 = "\n".join([
        "A. Stage 3 minus Stage 2 Factor Loading Shifts",
        "(* raw HAC p < 0.05; y-axis shows 6-sector Holm slopes p)",
    ])
    ax1.set_title(title_ax1, fontsize=10.8, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Coefficient Shift (Delta theta)")

    y_pos = np.arange(len(clean_factors))
    bar_h = 0.25
    for idx_st, (st_name, _, _, col_hex) in enumerate(THREE_STAGES):
        vals = vif_df.loc[clean_factors, st_name].values
        offset = (idx_st - 1) * bar_h
        bars = ax2.barh(y_pos + offset, vals, height=bar_h * 0.90, color=col_hex, label=st_name)
        for bar in bars:
            w_val = bar.get_width()
            ax2.text(
                w_val + 0.03, bar.get_y() + bar.get_height() / 2.0,
                f"{w_val:.2f}", va="center", fontsize=8.0, fontweight="bold",
            )

    ax2.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(clean_factors, fontsize=10, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Variance Inflation Factor (VIF)", fontsize=10, fontweight="bold")
    ax2.set_xlim(0, vif_df.values.max() * 1.22)
    title_ax2 = "\n".join([
        "B. Factor Multicollinearity (VIF) Across All 3 Stages",
        "Changes in Factor Correlations and Multicollinearity in Stage 3",
    ])
    ax2.set_title(title_ax2, fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Figure 6: Structural Break Shifts & Three-Stage Multicollinearity Diagnostics",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig("outputs/Fig6_Structural_Breaks_and_Multicollinearity.png", dpi=300, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # FIGURE 7: PAIRED SUB-REGIME BARS + POOLED WASHOUT DIAMOND OVERLAY
    # ==========================================================================
    fig, (ax_b, ax_h) = plt.subplots(1, 2, figsize=(16.5, 6.4), sharey=True, facecolor="white")
    y_s = np.arange(len(SECTORS))
    bh_w = 0.30

    reg_3a = "Sub-Regime 3A: Crash/Stimulus (2020-2021)"
    reg_3b = "Sub-Regime 3B: Tightening/AI (2022-2024)"
    reg_full = "Stage 3: Post-COVID (2020-2024)"

    for ax, param_key, p_title, x_lbl, fmt_w in [
        (ax_b, "Mkt-RF", "A. Market Beta (beta_i): 2020-21 Stimulus vs. 2022-24 Tightening", "FF5 Market Beta (beta_i)", "{:+.2f}"),
        (ax_h, "HML", "B. Value/Growth Loading (h_i): Sign Reversal & Pooled Washout", "FF5 HML5 Loading (h_i)", "{:+.2f}"),
    ]:
        ax.set_facecolor("white")
        sub_3a = hyp_df[
            (hyp_df["Model"] == "FF5") & (hyp_df["Regime"] == reg_3a) & (hyp_df["Parameter"] == param_key)
        ].set_index("Sector").loc[SECTORS]
        sub_3b = hyp_df[
            (hyp_df["Model"] == "FF5") & (hyp_df["Regime"] == reg_3b) & (hyp_df["Parameter"] == param_key)
        ].set_index("Sector").loc[SECTORS]
        sub_fl = hyp_df[
            (hyp_df["Model"] == "FF5") & (hyp_df["Regime"] == reg_full) & (hyp_df["Parameter"] == param_key)
        ].set_index("Sector").loc[SECTORS]

        s_3a, p_3a = sub_3a["Coef"], sub_3a["HAC_pval"]
        s_3b, p_3b = sub_3b["Coef"], sub_3b["HAC_pval"]
        s_fl, p_fl = sub_fl["Coef"], sub_fl["HAC_pval"]

        for s_i in range(len(SECTORS)):
            if s_i % 2 == 0:
                ax.axhspan(s_i - 0.45, s_i + 0.45, color="#F6F8FA", zorder=0)

        bars_a = ax.barh(
            y_s - bh_w / 2.0, s_3a.values, height=bh_w * 0.90, color="#1F6FEB",
            label="Sub-Regime 3A: Crash/Stimulus (2020-21)", zorder=3,
        )
        bars_b = ax.barh(
            y_s + bh_w / 2.0, s_3b.values, height=bh_w * 0.90, color="#E36209",
            label="Sub-Regime 3B: Tightening/AI (2022-24)", zorder=3,
        )

        for bar, val, pv in zip(bars_a, s_3a.values, p_3a.values):
            star = "*" if pv < 0.05 else ""
            ax.text(
                val + (0.015 if val >= 0 else -0.015),
                bar.get_y() + bar.get_height() / 2.0,
                fmt_w.format(val) + star,
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=7.9,
                fontweight="bold",
                color="#1F6FEB",
            )
        for bar, val, pv in zip(bars_b, s_3b.values, p_3b.values):
            star = "*" if pv < 0.05 else ""
            ax.text(
                val + (0.015 if val >= 0 else -0.015),
                bar.get_y() + bar.get_height() / 2.0,
                fmt_w.format(val) + star,
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=7.9,
                fontweight="bold",
                color="#E36209",
            )

        ax.scatter(
            s_fl.values,
            y_s,
            color="#111111",
            marker="D",
            s=68,
            edgecolors="white",
            linewidths=1.1,
            zorder=6,
            label="Pooled Stage 3 Estimate (2020-24 Washout Center)",
        )
        for s_i, (vf, pf) in enumerate(zip(s_fl.values, p_fl.values)):
            star_f = "*" if pf < 0.05 else ""
            bg_c = "#F6F8FA" if s_i % 2 == 0 else "white"
            ax.text(
                vf,
                s_i - 0.34,
                f"Pool: {fmt_w.format(vf)}{star_f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color="#24292F",
                bbox=dict(boxstyle="round,pad=0.10", facecolor=bg_c, edgecolor="none", alpha=0.92),
                zorder=7,
            )

        ax.axvline(0.0, color="#24292F", linewidth=1.0, zorder=4)
        ax.set_xlabel(x_lbl, fontsize=9.8, fontweight="bold")
        ax.set_title(p_title, fontsize=11.0, fontweight="bold", loc="left", pad=10)
        xmin_w, xmax_w = ax.get_xlim()
        span_w = max(xmax_w - xmin_w, 0.2)
        ax.set_xlim(xmin_w - 0.17 * span_w, xmax_w + 0.17 * span_w)
        ax.grid(axis="x", linestyle="--", alpha=0.30, zorder=1)

    ax_b.set_yticks(y_s)
    ax_b.set_yticklabels([SECTOR_LABELS[s] for s in SECTORS], fontsize=9.8, fontweight="bold")
    ax_b.invert_yaxis()

    h_w, l_w = ax_b.get_legend_handles_labels()
    fig.legend(
        h_w, l_w, loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=3, frameon=True, facecolor="white", fontsize=9.0,
    )
    fig.suptitle(
        "Figure 7: Section 4.2 Diagnostic - Intra-Regime Washout Inside Post-COVID Window (2020-2024)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    note_f7 = "Note: Black diamond marks the full-sample 2020-2024 pooled coefficient; * denotes HAC p < 0.05 (t-reference)."
    plt.figtext(0.5, 0.008, note_f7, ha="center", fontsize=8.5, color="#57606A")
    plt.tight_layout(rect=[0.0, 0.025, 1.0, 0.90])
    plt.savefig("outputs/Fig7_Intra_Regime_Washout_2020_24.png", dpi=300, facecolor="white")
    plt.show()


if __name__ == "__main__":
    save_environment_metadata()
    factors, excess_ret, industry_returns, risk_free = load_and_verify_data()
    stage3_df = run_three_stage_analysis(factors, excess_ret)
    vif_df, diag_df = run_orthogonality_and_residual_diagnostics(factors, excess_ret)
    hyp_df = run_full_ols_hypothesis_tests(factors, excess_ret)
    chow_all_df, chow_ff5_df = run_detailed_chow_tests(factors, excess_ret)
    run_ta_followup_tests(factors, excess_ret, hyp_df)
    run_models_and_charts(factors, excess_ret, industry_returns, risk_free, stage3_df, vif_df, diag_df, hyp_df, chow_all_df, chow_ff5_df)

    # Package and download all generated CSV tables and 300 DPI PNG figures in Google Colab
    zip_path = shutil.make_archive("ff5_colab_outputs_v5r", "zip", "outputs")
    print(f"Packaged all outputs into: {zip_path}")
    try:
        from google.colab import files  # type: ignore
        files.download(zip_path)
    except ImportError:
        print("Running outside Google Colab - files are saved in ./outputs/ and ./ff5_colab_outputs_v5r.zip")