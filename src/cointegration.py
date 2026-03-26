"""
cointegration.py
================
Modul uji kointegrasi Johansen.
Jika ada kointegrasi → gunakan VECM (Vector Error Correction Model)
Jika tidak → gunakan VAR in levels atau VAR in differences.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')


# ─── Johansen Cointegration Test ──────────────────────────────────────────────

def run_johansen_test(df: pd.DataFrame, det_order: int = 1,
                      k_ar_diff: int = 1, verbose: bool = True) -> dict:
    """
    Lakukan Johansen Cointegration Test.

    Parameters
    ----------
    df         : pd.DataFrame, data level (bukan difference)
    det_order  : -1=no constant, 0=constant (restricted), 1=constant (unrestricted)
    k_ar_diff  : jumlah lag difference dalam VECM (p-1 dari VAR lag p)
    verbose    : cetak hasil

    Returns
    -------
    dict dengan keys:
        - trace_stat, trace_crit, trace_pval, trace_rank
        - maxeig_stat, maxeig_crit, maxeig_pval, maxeig_rank
        - cointegration_rank  (min dari trace & max-eigen)
        - cointegrated        (bool)
        - eigenvectors        (beta matrix)
        - alpha               (adjustment matrix)
    """
    data = df.select_dtypes(include=[np.number]).dropna()
    n_vars = data.shape[1]

    result = coint_johansen(data.values, det_order=det_order, k_ar_diff=k_ar_diff)

    # ── Trace Statistic ────────────────────────────────────────────────────
    trace_stat  = result.lr1          # shape: (n_vars,)
    trace_crit  = result.cvt          # shape: (n_vars, 3) → cols: 90%, 95%, 99%
    # Rank = jumlah H0 yang ditolak (stat > crit 95%)
    trace_rank = int(np.sum(trace_stat > trace_crit[:, 1]))

    # ── Max-Eigenvalue Statistic ───────────────────────────────────────────
    maxeig_stat = result.lr2
    maxeig_crit = result.cvm
    maxeig_rank = int(np.sum(maxeig_stat > maxeig_crit[:, 1]))

    cointegration_rank = min(trace_rank, maxeig_rank)
    cointegrated = cointegration_rank > 0

    # ── Eigenvectors & Adjustment ──────────────────────────────────────────
    eigenvectors = result.evec          # beta (cointegrating vectors), shape: (n_vars, n_vars)
    alpha        = None                 # adjustment coefficients (akan diestimasi VECM)

    output = {
        "n_vars"            : n_vars,
        "det_order"         : det_order,
        "k_ar_diff"         : k_ar_diff,
        "trace_stat"        : trace_stat,
        "trace_crit_90"     : trace_crit[:, 0],
        "trace_crit_95"     : trace_crit[:, 1],
        "trace_crit_99"     : trace_crit[:, 2],
        "trace_rank"        : trace_rank,
        "maxeig_stat"       : maxeig_stat,
        "maxeig_crit_90"    : maxeig_crit[:, 0],
        "maxeig_crit_95"    : maxeig_crit[:, 1],
        "maxeig_crit_99"    : maxeig_crit[:, 2],
        "maxeig_rank"       : maxeig_rank,
        "cointegration_rank": cointegration_rank,
        "cointegrated"      : cointegrated,
        "eigenvectors"      : eigenvectors,
        "columns"           : list(data.columns),
    }

    if verbose:
        _print_johansen_results(output)

    return output


def _print_johansen_results(res: dict) -> None:
    """Cetak ringkasan hasil Johansen test."""
    cols  = res["columns"]
    n     = res["n_vars"]

    print("\n" + "="*80)
    print(" UJI KOINTEGRASI JOHANSEN")
    print("="*80)
    print(f"  Variabel  : {', '.join(cols)}")
    print(f"  Det. Order: {res['det_order']}  |  Lag Difference: {res['k_ar_diff']}")
    print()

    # ── Trace ──────────────────────────────────────────────────────────────
    rows_trace = []
    for h in range(n):
        stat = res["trace_stat"][h]
        c95  = res["trace_crit_95"][h]
        rows_trace.append({
            "H0: Rank ≤"   : h,
            "Trace Stat"   : round(stat, 4),
            "Kritis 95%"   : round(c95, 4),
            "Kritis 99%"   : round(res["trace_crit_99"][h], 4),
            "Tolak H0?"    : "✓ Ya" if stat > c95 else "✗ Tidak",
        })
    print("  ── Trace Statistic ──")
    print(tabulate(rows_trace, headers="keys", tablefmt="pretty", showindex=False))
    print(f"  → Trace Rank: {res['trace_rank']}")
    print()

    # ── Max-Eigenvalue ─────────────────────────────────────────────────────
    rows_maxeig = []
    for h in range(n):
        stat = res["maxeig_stat"][h]
        c95  = res["maxeig_crit_95"][h]
        rows_maxeig.append({
            "H0: Rank ≤"       : h,
            "Max-Eigen Stat"   : round(stat, 4),
            "Kritis 95%"       : round(c95, 4),
            "Kritis 99%"       : round(res["maxeig_crit_99"][h], 4),
            "Tolak H0?"        : "✓ Ya" if stat > c95 else "✗ Tidak",
        })
    print("  ── Max-Eigenvalue Statistic ──")
    print(tabulate(rows_maxeig, headers="keys", tablefmt="pretty", showindex=False))
    print(f"  → Max-Eigen Rank: {res['maxeig_rank']}")
    print()

    # ── Kesimpulan ─────────────────────────────────────────────────────────
    r = res["cointegration_rank"]
    print("  ── Kesimpulan ──")
    if res["cointegrated"]:
        print(f"  ✅ Terdapat {r} hubungan kointegrasi pada tingkat signifikansi 5%.")
        print("     → Gunakan VECM (Vector Error Correction Model)")
    else:
        print("  ❌ Tidak ada kointegrasi yang signifikan.")
        print("     → Gunakan VAR pada first difference")

    # ── Cointegrating Vectors ──────────────────────────────────────────────
    if res["cointegrated"] and r > 0:
        beta = res["eigenvectors"][:, :r]
        print(f"\n  ── Cointegrating Vector(s) [β, {r} vektor] ──")
        beta_df = pd.DataFrame(beta, index=cols,
                               columns=[f"CV{i+1}" for i in range(r)])
        print(tabulate(beta_df.round(4), headers="keys", tablefmt="pretty"))
    print("="*80)


def johansen_to_dataframe(res: dict) -> pd.DataFrame:
    """Konversi hasil Johansen ke DataFrame untuk disimpan ke CSV."""
    n = res["n_vars"]
    rows = []
    for h in range(n):
        rows.append({
            "H0_rank_leq"    : h,
            "trace_stat"     : round(res["trace_stat"][h], 4),
            "trace_crit_95"  : round(res["trace_crit_95"][h], 4),
            "trace_tolak_H0" : res["trace_stat"][h] > res["trace_crit_95"][h],
            "maxeig_stat"    : round(res["maxeig_stat"][h], 4),
            "maxeig_crit_95" : round(res["maxeig_crit_95"][h], 4),
            "maxeig_tolak_H0": res["maxeig_stat"][h] > res["maxeig_crit_95"][h],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data

    df = preprocess_data(load_data(verbose=False), verbose=False)
    res = run_johansen_test(df, det_order=1, k_ar_diff=1, verbose=True)
