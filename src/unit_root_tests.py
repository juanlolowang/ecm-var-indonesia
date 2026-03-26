"""
unit_root_tests.py
==================
Modul pengujian stasioneritas deret waktu.
- ADF Test (Augmented Dickey-Fuller)
- KPSS Test (Kwiatkowski-Phillips-Schmidt-Shin)
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')


# ─── ADF Test ─────────────────────────────────────────────────────────────────

def run_adf_test(series: pd.Series, maxlag: int = None, regression: str = "ct") -> dict:
    """
    Jalankan ADF test pada satu series.

    Parameters
    ----------
    series    : pd.Series
    maxlag    : int or None (auto-select BIC)
    regression: str  — 'c'=constant, 'ct'=constant+trend, 'nc'=none
    
    Returns
    -------
    dict dengan keys: stat, pvalue, lags, nobs, critical_values, stationary
    """
    result = adfuller(series.dropna(), maxlag=maxlag, regression=regression,
                      autolag="AIC", store=False)
    stat, pvalue, lags, nobs, crit_vals = result[0], result[1], result[2], result[3], result[4]
    return {
        "statistic"      : round(stat, 4),
        "p_value"        : round(pvalue, 4),
        "lags_used"      : lags,
        "n_obs"          : nobs,
        "crit_1pct"      : round(crit_vals["1%"], 4),
        "crit_5pct"      : round(crit_vals["5%"], 4),
        "crit_10pct"     : round(crit_vals["10%"], 4),
        "stationary_5pct": pvalue < 0.05,   # H0: unit root
    }


# ─── KPSS Test ────────────────────────────────────────────────────────────────

def run_kpss_test(series: pd.Series, regression: str = "ct", nlags: str = "auto") -> dict:
    """
    Jalankan KPSS test pada satu series.

    H0 KPSS: series IS stationary (kebalikan ADF!)
    
    Returns
    -------
    dict dengan keys: stat, pvalue, lags, critical_values, stationary
    """
    stat, pvalue, lags, crit_vals = kpss(series.dropna(), regression=regression, nlags=nlags)
    return {
        "statistic"      : round(stat, 4),
        "p_value"        : round(pvalue, 4),
        "lags_used"      : lags,
        "crit_1pct"      : round(crit_vals["1%"], 4),
        "crit_5pct"      : round(crit_vals["5%"], 4),
        "crit_10pct"     : round(crit_vals["10%"], 4),
        "stationary_5pct": pvalue > 0.05,   # H0: stationary, reject if pval < 0.05
    }


# ─── Uji Lengkap per Variabel ─────────────────────────────────────────────────

def run_all_unit_root_tests(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Jalankan ADF dan KPSS pada level dan first difference untuk semua kolom.
    
    Returns
    -------
    pd.DataFrame — tabel ringkasan hasil
    """
    var_labels = {
        "inflation"    : "Inflasi (CPI YoY%)",
        "gdp_growth"   : "Pertumbuhan PDB (%)",
        "interest_rate": "Suku Bunga BI Rate (%)"
    }

    rows = []

    for col in df.columns:
        label = var_labels.get(col, col)

        for order, series in [("Level", df[col]), ("1st Diff", df[col].diff().dropna())]:
            adf  = run_adf_test(series)
            kpss_res = run_kpss_test(series)

            # Interpretasi gabungan: I(d) jika ADF menolak H0 DAN KPSS tidak menolak H0
            adf_stationary  = adf["stationary_5pct"]
            kpss_stationary = kpss_res["stationary_5pct"]
            
            if adf_stationary and kpss_stationary:
                conclusion = "Stasioner"
            elif not adf_stationary and not kpss_stationary:
                conclusion = "Unit Root (keduanya)"
            elif adf_stationary and not kpss_stationary:
                conclusion = "Stasioner (ADF) / tidak (KPSS)"
            else:
                conclusion = "Unit Root"

            rows.append({
                "Variabel"        : label,
                "Tingkat"         : order,
                "ADF Statistik"   : adf["statistic"],
                "ADF p-value"     : adf["p_value"],
                "ADF 5% Kritis"   : adf["crit_5pct"],
                "ADF Stasioner?"  : "✓" if adf_stationary else "✗",
                "KPSS Statistik"  : kpss_res["statistic"],
                "KPSS p-value"    : kpss_res["p_value"],
                "KPSS 5% Kritis"  : kpss_res["crit_5pct"],
                "KPSS Stasioner?" : "✓" if kpss_stationary else "✗",
                "Kesimpulan"      : conclusion,
            })

    results_df = pd.DataFrame(rows)

    if verbose:
        print("\n" + "="*80)
        print(" UJI STASIONERITAS (ADF & KPSS)")
        print("="*80)
        print(tabulate(results_df.to_dict("records"), headers="keys",
                       tablefmt="pretty", showindex=False))
        print("\nCatatan:")
        print("  ADF H0: Unit root (tidak stasioner) → p-value < 0.05 berarti stasioner")
        print("  KPSS H0: Stasioner → p-value > 0.05 berarti stasioner")

    return results_df


def get_integration_order(df: pd.DataFrame) -> dict:
    """
    Tentukan ordo integrasi I(d) untuk setiap variabel.
    
    Returns
    -------
    dict: {column_name: integration_order}
    """
    orders = {}
    for col in df.columns:
        adf_level = run_adf_test(df[col])
        if adf_level["stationary_5pct"]:
            orders[col] = 0   # I(0)
        else:
            adf_diff = run_adf_test(df[col].diff().dropna())
            if adf_diff["stationary_5pct"]:
                orders[col] = 1  # I(1)
            else:
                orders[col] = 2  # I(2)
    return orders


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data

    df = preprocess_data(load_data(verbose=False), verbose=False)
    results = run_all_unit_root_tests(df, verbose=True)
    orders = get_integration_order(df)
    print(f"\nOrdo integrasi: {orders}")
