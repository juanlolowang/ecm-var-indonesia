"""
causality.py
============
Modul uji kausalitas Granger antara variabel makroekonomi.

Granger Causality: X "menyebabkan" Y (dalam arti Granger) jika informasi masa lalu X
membantu memprediksi Y melebihi informasi Y sendiri.

H0: X tidak menyebabkan Y (Granger)
Jika p-value < 0.05 → tolak H0 → X Granger-causes Y
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

VAR_LABELS = {
    "inflation"    : "Inflasi",
    "gdp_growth"   : "Perturb. PDB",
    "interest_rate": "Suku Bunga",
}


# ─── Granger Causality Test ────────────────────────────────────────────────────

def run_granger_test(series_y: pd.Series, series_x: pd.Series,
                     maxlag: int = 4) -> dict:
    """
    Uji Granger causality: apakah X Granger-causes Y?

    Parameters
    ----------
    series_y : variabel yang ingin diprediksi
    series_x : variabel prediktor
    maxlag   : lag maksimum yang diuji

    Returns
    -------
    dict: {lag: {'ssr_ftest': (stat, pval, df_denom, df_num), ...}}
    """
    data = pd.concat([series_y, series_x], axis=1).dropna().values

    results = grangercausalitytests(data, maxlag=maxlag, verbose=False)

    # Ambil p-value dari F-test pada setiap lag
    pvals = {lag: round(results[lag][0]["ssr_ftest"][1], 4)
             for lag in range(1, maxlag + 1)}

    # Minimum p-value sebagai rangkuman
    min_pval = min(pvals.values())

    return {
        "pvals_per_lag"  : pvals,
        "min_pval"       : round(min_pval, 4),
        "significant_5pct": min_pval < 0.05,
        "raw_results"    : results,
    }


# ─── Matriks Kausalitas Lengkap ───────────────────────────────────────────────

def run_granger_matrix(df: pd.DataFrame, maxlag: int = 4,
                       use_diff: bool = True, verbose: bool = True) -> pd.DataFrame:
    """
    Bangun matriks kausalitas Granger untuk semua pasangan variabel.

    Parameters
    ----------
    df       : DataFrame (sebaiknya data first-difference jika I(1))
    maxlag   : lag maksimum
    use_diff : jika True, gunakan first difference

    Returns
    -------
    pd.DataFrame — matriks p-value [baris=Y, kolom=X]
    """
    data = df.select_dtypes(include=[np.number]).copy()
    if use_diff:
        data = data.diff().dropna()

    cols = list(data.columns)
    n = len(cols)

    # Matrix p-value dan hasil sign.
    pval_matrix = pd.DataFrame(np.nan, index=cols, columns=cols)
    sig_matrix  = pd.DataFrame("", index=cols, columns=cols)

    rows_verbose = []

    for y_col in cols:
        for x_col in cols:
            if x_col == y_col:
                pval_matrix.loc[y_col, x_col] = np.nan
                sig_matrix.loc[y_col, x_col] = "—"
                continue

            res = run_granger_test(data[y_col], data[x_col], maxlag=maxlag)
            pval = res["min_pval"]
            sig  = res["significant_5pct"]

            pval_matrix.loc[y_col, x_col] = pval
            sig_matrix.loc[y_col, x_col]  = "✓" if sig else "✗"

            rows_verbose.append({
                "X (penyebab)"  : VAR_LABELS.get(x_col, x_col),
                "Y (akibat)"    : VAR_LABELS.get(y_col, y_col),
                "Min p-value"   : pval,
                "Signifikan 5%?": "✓ Ya" if sig else "✗ Tidak",
                "Arah Kausalitas": f"{VAR_LABELS.get(x_col, x_col)} → {VAR_LABELS.get(y_col, y_col)}" if sig else "—",
            })

    if verbose:
        print("\n" + "="*80)
        print(" UJI KAUSALITAS GRANGER")
        print("="*80)
        print(f"  Lag Maks: {maxlag}  |  Data: {'First Difference' if use_diff else 'Level'}")
        print()
        print(tabulate(rows_verbose, headers="keys", tablefmt="pretty", showindex=False))
        print()

        # Matrix ringkasan
        print("  ── Matriks Kausalitas (min p-value; baris=Y, kolom=X) ──")
        # Use object dtype so we can mix floats and strings
        pval_str = pd.DataFrame("", index=pval_matrix.index,
                                columns=pval_matrix.columns, dtype=object)
        for r in pval_str.index:
            for c in pval_str.columns:
                v = pval_matrix.loc[r, c]
                if pd.isna(v):
                    pval_str.loc[r, c] = "—"
                else:
                    sig = "(*)" if float(v) < 0.05 else ""
                    pval_str.loc[r, c] = f"{float(v):.4f}{sig}"
        pval_str.index   = [VAR_LABELS.get(i, i) for i in pval_str.index]
        pval_str.columns = [VAR_LABELS.get(c, c) for c in pval_str.columns]
        print(tabulate(pval_str, headers="keys", tablefmt="pretty", showindex=True))
        print("  (*) Signifikan pada 5%")
        print("="*80)

    return pval_matrix, rows_verbose


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data

    df = preprocess_data(load_data(verbose=False), verbose=False)
    pmat, _ = run_granger_matrix(df, maxlag=4, verbose=True)
