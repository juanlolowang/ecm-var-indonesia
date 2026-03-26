"""
var_model.py
============
Modul estimasi VAR (Vector Autoregression) dan VECM (Vector Error Correction Model).

Alur:
  1. Pilih lag optimal (AIC, BIC, HQIC, FPE)
  2. Estimasi VAR (jika tidak ada kointegrasi) atau VECM (jika ada)
  3. Diagnostik residual
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, select_order, select_coint_rank
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

VAR_LABELS = {
    "inflation"    : "Inflasi",
    "gdp_growth"   : "Perturb. PDB",
    "interest_rate": "Suku Bunga",
}


# ─── Lag Selection ─────────────────────────────────────────────────────────────

def select_lag_order(df: pd.DataFrame, maxlags: int = 8,
                     verbose: bool = True) -> dict:
    """
    Pilih lag optimal untuk VAR menggunakan kriteria informasi.
    
    Returns
    -------
    dict: {criterion: optimal_lag}
    """
    data = df.select_dtypes(include=[np.number]).dropna()
    model = VAR(data)
    result = model.select_order(maxlags=maxlags)

    optimal = {
        "AIC" : result.aic,
        "BIC" : result.bic,
        "HQIC": result.hqic,
        "FPE" : result.fpe,
    }
    # Pilih berdasarkan AIC sebagai default
    best_lag = optimal["AIC"]

    if verbose:
        print("\n" + "="*60)
        print(" PEMILIHAN LAG OPTIMAL VAR")
        print("="*60)
        print(tabulate(
            [{"Kriteria": k, "Lag Optimal": v} for k, v in optimal.items()],
            headers="keys", tablefmt="pretty", showindex=False
        ))
        print(f"  → Lag dipilih (AIC): {best_lag}")
        print("="*60)

    return {
        "optimal_lags": optimal,
        "best_lag"    : best_lag,
        "result_obj"  : result,
    }


# ─── VAR Estimation ───────────────────────────────────────────────────────────

def estimate_var(df: pd.DataFrame, lag: int = None,
                 verbose: bool = True):
    """
    Estimasi model VAR.

    Parameters
    ----------
    df  : DataFrame (level atau first diff tergantung kointegrasi)
    lag : int, lag yang digunakan. Jika None, auto-select AIC.
    
    Returns
    -------
    VARResultsWrapper dari statsmodels
    """
    data = df.select_dtypes(include=[np.number]).dropna()

    if lag is None:
        sel = select_lag_order(df, maxlags=8, verbose=False)
        lag = sel["best_lag"]
        if lag == 0:
            lag = 1   # minimum lag 1

    model  = VAR(data)
    fitted = model.fit(lag)

    if verbose:
        print("\n" + "="*60)
        print(f" ESTIMASI VAR({lag})")
        print("="*60)
        print(fitted.summary())

    return fitted


# ─── VECM Estimation ──────────────────────────────────────────────────────────

def estimate_vecm(df: pd.DataFrame, coint_rank: int, k_ar_diff: int = 1,
                  det_order: str = "ci", verbose: bool = True):
    """
    Estimasi model VECM (Vector Error Correction Model).

    Parameters
    ----------
    df          : DataFrame level
    coint_rank  : jumlah cointegrating vectors (dari Johansen)
    k_ar_diff   : lag difference (k = VAR lag - 1)
    det_order   : 'nc'=no constant, 'co'=const outside, 'ci'=const in coint eq,
                  'lo'=linear trend outside, 'li'=linear trend in coint eq
    
    Returns
    -------
    VECMResults
    """
    data = df.select_dtypes(include=[np.number]).dropna()

    model  = VECM(data, k_ar_diff=k_ar_diff, coint_rank=coint_rank,
                  deterministic=det_order)
    fitted = model.fit()

    if verbose:
        print("\n" + "="*60)
        print(f" ESTIMASI VECM(r={coint_rank}, k={k_ar_diff})")
        print("="*60)
        print(fitted.summary())

    return fitted


# ─── Diagnostik Residual ──────────────────────────────────────────────────────

def residual_diagnostics(fitted, model_type: str = "VAR", verbose: bool = True) -> dict:
    """
    Uji diagnostik residual: autokorelasi, normalitas, heteroskedastisitas.

    Parameters
    ----------
    fitted    : VAR atau VECM result object
    model_type: "VAR" atau "VECM"

    Returns
    -------
    dict hasil uji diagnostik
    """
    results = {}

    try:
        if model_type == "VAR":
            # Portmanteau (Ljung-Box) test
            port = fitted.test_whiteness(nlags=10)
            results["portmanteau_stat"] = round(port.test_statistic, 4)
            results["portmanteau_pval"] = round(port.pvalue, 4)
            results["portmanteau_white"] = port.pvalue > 0.05

            # Normality (Jarque-Bera)
            norm = fitted.test_normality()
            results["normality_stat"] = round(norm.test_statistic, 4)
            results["normality_pval"] = round(norm.pvalue, 4)
            results["normality_ok"]   = norm.pvalue > 0.05

        if verbose:
            print("\n" + "="*60)
            print(f" DIAGNOSTIK RESIDUAL ({model_type})")
            print("="*60)
            if "portmanteau_pval" in results:
                print(f"  Portmanteau (autokorelasi): p-value = {results['portmanteau_pval']:.4f}  "
                      f"{'✓ Tidak ada autokorel.' if results['portmanteau_white'] else '✗ Ada autokorelasi'}")
            if "normality_pval" in results:
                print(f"  Normalitas (JB):            p-value = {results['normality_pval']:.4f}  "
                      f"{'✓ Residual normal' if results['normality_ok'] else '✗ Residual tidak normal'}")
            print("="*60)

    except Exception as e:
        if verbose:
            print(f"  ⚠️ Diagnostik tidak tersedia: {e}")

    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data

    df = preprocess_data(load_data(verbose=False), verbose=False)
    lag_sel = select_lag_order(df, verbose=True)
    var_fit = estimate_var(df, lag=lag_sel["best_lag"], verbose=True)
    diagnostics = residual_diagnostics(var_fit, model_type="VAR", verbose=True)
