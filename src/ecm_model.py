"""
ecm_model.py
============
Error Correction Model (ECM) — Single-Equation Approach.

Setelah kointegrasi dikonfirmasi, ECM diestimasi untuk masing-masing variabel:
  Δy_t = α*(y_{t-1} - β*x_{t-1}) + Σ γ_i*Δy_{t-i} + Σ δ_j*Δx_{t-j} + ε_t

  - (y_{t-1} - β*x_{t-1}) = Error Correction Term (ECT)
  - α = speed of adjustment (harus negatif dan signifikan)
  - Semakin besar |α|, semakin cepat penyesuaian ke ekuilibrium jangka panjang
"""

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

VAR_LABELS = {
    "inflation"    : "Inflasi (CPI YoY%)",
    "gdp_growth"   : "Pertumbuhan PDB (%)",
    "interest_rate": "Suku Bunga BI Rate (%)",
}


# ─── Langkah 1: Estimasi Hubungan Jangka Panjang (Engle-Granger) ──────────────

def estimate_longrun_relationship(df: pd.DataFrame,
                                  dependent: str = "inflation",
                                  verbose: bool = True) -> dict:
    """
    Estimasi persamaan kointegrasi jangka panjang (OLS pada level).
    
    y_t = β0 + β1*x1_t + β2*x2_t + ε_t
    
    Returns
    -------
    dict: {'beta': koefisien, 'residuals': residual ECT, 'ols_result': fitted OLS}
    """
    data = df.dropna().copy()
    regressors = [c for c in df.columns if c != dependent]

    y = data[dependent]
    X = add_constant(data[regressors])

    ols_fitted = OLS(y, X).fit()
    residuals  = ols_fitted.resid   # Error Correction Term (ECT)

    # Uji stasioneritas residual (syarat kointegrasi Engle-Granger)
    adf_res = adfuller(residuals, regression="c")
    resid_stationary = adf_res[1] < 0.05

    if verbose:
        print("\n" + "="*70)
        print(f" PERSAMAAN JANGKA PANJANG — Variabel Dependen: {VAR_LABELS.get(dependent, dependent)}")
        print("="*70)
        print(ols_fitted.summary())
        print(f"\n  ADF residual ECT: stat={adf_res[0]:.4f}, p-value={adf_res[1]:.4f}")
        if resid_stationary:
            print("  ✅ Residual stasioner → Kointegrasi Engle-Granger terkonfirmasi")
        else:
            print("  ⚠️  Residual tidak stasioner → Pertimbangkan Johansen test")
        print("="*70)

    return {
        "dependent"        : dependent,
        "beta"             : ols_fitted.params,
        "residuals"        : residuals,
        "ols_result"       : ols_fitted,
        "resid_stationary" : resid_stationary,
        "adf_pval"         : round(adf_res[1], 4),
        "r_squared"        : round(ols_fitted.rsquared, 4),
    }


# ─── Langkah 2: Estimasi ECM ──────────────────────────────────────────────────

def estimate_ecm(df: pd.DataFrame,
                 dependent: str = "inflation",
                 ect: pd.Series = None,
                 lags: int = 1,
                 verbose: bool = True) -> dict:
    """
    Estimasi Error Correction Model single-equation.
    
    Δy_t = α*ECT_{t-1} + Σ γ_i*Δy_{t-i} + Σ δ_j*Δx_{t-j} + ε_t
    
    Parameters
    ----------
    df        : DataFrame level
    dependent : kolom variabel dependen
    ect       : Error Correction Term (residual dari persamaan jangka panjang)
                Jika None, akan diestimasi dahulu
    lags      : jumlah lag difference yang disertakan
    
    Returns
    -------
    dict: {'alpha': koef ECT, 'halflife': setengah umur penyesuaian, 'ols_result': OLS}
    """
    data = df.dropna().copy()

    # Jika ECT belum ada, estimasi dulu
    if ect is None:
        lr = estimate_longrun_relationship(df, dependent=dependent, verbose=False)
        ect = lr["residuals"]

    regressors = [c for c in df.columns if c != dependent]
    diff_data  = data.diff().dropna()     # First differences

    # Susun matriks regresor
    reg_dict = {}

    # ECT lagged (t-1)
    ect_lag = ect.shift(1).reindex(diff_data.index).dropna()
    diff_data = diff_data.reindex(ect_lag.index)
    reg_dict["ECT_lag1"] = ect_lag

    # Lagged differences variabel dependen
    for lag in range(1, lags + 1):
        reg_dict[f"d_{dependent}_lag{lag}"] = diff_data[dependent].shift(lag)

    # Lagged differences variabel lain
    for reg in regressors:
        for lag in range(0, lags + 1):
            key = f"d_{reg}" if lag == 0 else f"d_{reg}_lag{lag}"
            reg_dict[key] = diff_data[reg].shift(lag)

    X_df = pd.DataFrame(reg_dict).dropna()
    y    = diff_data[dependent].reindex(X_df.index)

    X = add_constant(X_df)
    ecm_fitted = OLS(y, X).fit()

    # Speed of adjustment
    alpha    = ecm_fitted.params.get("ECT_lag1", np.nan)
    alpha_t  = ecm_fitted.tvalues.get("ECT_lag1", np.nan)
    alpha_se = ecm_fitted.bse.get("ECT_lag1", np.nan)
    alpha_p  = ecm_fitted.pvalues.get("ECT_lag1", np.nan)

    # Half-life: ln(0.5) / ln(1+α)
    halflife = np.log(0.5) / np.log(1 + alpha) if -1 < alpha < 0 else np.nan

    if verbose:
        print("\n" + "="*70)
        print(f" ERROR CORRECTION MODEL — Variabel Dependen: Δ{VAR_LABELS.get(dependent, dependent)}")
        print("="*70)
        print(ecm_fitted.summary())
        print(f"\n  ── Kecepatan Penyesuaian (α) ──")
        print(f"  α (ECT_lag1) = {alpha:.4f}  |  SE = {alpha_se:.4f}  |  t = {alpha_t:.3f}  |  p = {alpha_p:.4f}")
        if alpha < 0 and alpha_p < 0.05:
            print(f"  ✅ ECT signifikan & negatif → konfirmasi konvergensi jangka panjang")
            if not np.isnan(halflife):
                print(f"  ⏱️  Half-life penyesuaian ≈ {halflife:.1f} kuartal")
        else:
            print(f"  ⚠️  ECT tidak signifikan atau positif → periksa spesifikasi model")
        print("="*70)

    return {
        "dependent"   : dependent,
        "alpha"       : round(alpha, 4) if not np.isnan(alpha) else None,
        "alpha_tstat" : round(alpha_t, 4) if not np.isnan(alpha_t) else None,
        "alpha_pval"  : round(alpha_p, 4) if not np.isnan(alpha_p) else None,
        "halflife_qtr": round(halflife, 2) if not np.isnan(halflife) else None,
        "r_squared"   : round(ecm_fitted.rsquared, 4),
        "adj_rsquared": round(ecm_fitted.rsquared_adj, 4),
        "ols_result"  : ecm_fitted,
    }


# ─── Estimasi Semua Variabel ──────────────────────────────────────────────────

def run_all_ecm(df: pd.DataFrame, lags: int = 1,
                verbose: bool = True) -> pd.DataFrame:
    """
    Estimasi ECM untuk semua variabel dalam DataFrame.
    
    Returns
    -------
    pd.DataFrame — tabel ringkasan speed of adjustment untuk semua variabel
    """
    cols = list(df.columns)
    rows = []
    all_results = {}

    # Estimasi hubungan jangka panjang per variabel dependen
    for dep in cols:
        lr   = estimate_longrun_relationship(df, dependent=dep, verbose=verbose)
        ecm  = estimate_ecm(df, dependent=dep, ect=lr["residuals"],
                            lags=lags, verbose=verbose)
        all_results[dep] = {"lr": lr, "ecm": ecm}

        rows.append({
            "Variabel Dependen": VAR_LABELS.get(dep, dep),
            "α (Speed of Adj.)": ecm["alpha"],
            "t-statistik"      : ecm["alpha_tstat"],
            "p-value"          : ecm["alpha_pval"],
            "Signifikan 5%?"   : "✓" if (ecm["alpha_pval"] is not None and
                                          ecm["alpha_pval"] < 0.05) else "✗",
            "Half-life (kuartal)": ecm["halflife_qtr"],
            "R² ECM"           : ecm["r_squared"],
        })

    summary_df = pd.DataFrame(rows)

    if verbose:
        print("\n" + "="*80)
        print(" RINGKASAN ECM — KECEPATAN PENYESUAIAN (α)")
        print("="*80)
        print(tabulate(summary_df.to_dict("records"), headers="keys",
                       tablefmt="pretty", showindex=False))
        print("\nInterpretasi:")
        print("  α negatif & signifikan → variabel kembali ke ekuilibrium jangka panjang")
        print("  Half-life: waktu (kuartal) hingga deviasi berkurang 50%")

    return summary_df, all_results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data

    df = preprocess_data(load_data(verbose=False), verbose=False)
    summary, all_res = run_all_ecm(df, lags=1, verbose=True)
