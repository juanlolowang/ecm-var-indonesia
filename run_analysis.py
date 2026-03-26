#!/usr/bin/env python3
"""
run_analysis.py
===============
Script runner utama untuk analisis ECM-VAR Makroekonomi Indonesia.

Jalankan dengan:
    python run_analysis.py [--no-api] [--no-plots]

Output akan disimpan di:
    output/figures/  — plot PNG
    output/tables/   — tabel CSV
"""

import sys
import os
import argparse
import time
import warnings
warnings.filterwarnings('ignore')

# Pastikan src/ ada di path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend untuk batch mode

from src.data_loader      import load_data, preprocess_data, save_data
from src.unit_root_tests  import run_all_unit_root_tests, get_integration_order
from src.cointegration    import run_johansen_test, johansen_to_dataframe
from src.var_model        import select_lag_order, estimate_var, residual_diagnostics
from src.ecm_model        import run_all_ecm
from src.causality        import run_granger_matrix
from src.irf_fevd         import compute_irf, plot_irf, compute_fevd, plot_fevd, fevd_to_dataframe
from src.visualization    import (plot_time_series, plot_correlation,
                                   plot_stationarity, plot_ecm_summary,
                                   plot_granger_matrix)


# ─── Direktori Output ──────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR  = os.path.join(BASE_DIR, "output", "figures")
TBL_DIR  = os.path.join(BASE_DIR, "output", "tables")
DAT_DIR  = os.path.join(BASE_DIR, "data", "processed")

for d in [FIG_DIR, TBL_DIR, DAT_DIR]:
    os.makedirs(d, exist_ok=True)


# ─── Banner ────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════════════════════════╗
║          ANALISIS MAKROEKONOMI INDONESIA — ECM & VAR                        ║
║      Cointegration, Error Correction Model, Granger Causality               ║
║           Inflasi · Pertumbuhan PDB · Suku Bunga (2000–2023)                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

def section(title: str) -> None:
    print(f"\n{'▓'*80}")
    print(f"  ▶  {title}")
    print(f"{'▓'*80}")


# ─── Main Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(use_api: bool = True, save_plots: bool = True) -> None:
    t0 = time.time()
    print(BANNER)

    # ── 1. Muat & Preprocessing Data ──────────────────────────────────────
    section("LANGKAH 1: MEMUAT DAN PREPROCESSING DATA")
    df = load_data(use_api=use_api, verbose=True)
    df = preprocess_data(df, verbose=True)
    save_data(df, os.path.join(DAT_DIR, "macro_data.csv"))

    if save_plots:
        section("VISUALISASI: TIME SERIES")
        plot_time_series(df,
                         save_path=os.path.join(FIG_DIR, "1_timeseries.png"),
                         verbose=True)
        plot_correlation(df,
                         save_path=os.path.join(FIG_DIR, "2_correlation.png"),
                         verbose=True)

    # ── 2. Uji Stasioneritas ───────────────────────────────────────────────
    section("LANGKAH 2: UJI STASIONERITAS (ADF & KPSS)")
    adf_results = run_all_unit_root_tests(df, verbose=True)
    adf_results.to_csv(os.path.join(TBL_DIR, "adf_kpss_results.csv"), index=False)
    print(f"\n  💾 Tabel ADF/KPSS disimpan.")

    int_orders = get_integration_order(df)
    print(f"\n  Ordo Integrasi: {int_orders}")

    if save_plots:
        plot_stationarity(df, adf_results,
                          save_path=os.path.join(FIG_DIR, "3_stationarity.png"),
                          verbose=True)

    # ── 3. Pemilihan Lag Optimal VAR ───────────────────────────────────────
    section("LANGKAH 3: PEMILIHAN LAG OPTIMAL VAR")
    lag_sel = select_lag_order(df, maxlags=8, verbose=True)
    best_lag = max(lag_sel["best_lag"], 1)
    print(f"\n  → Lag optimal terpilih: {best_lag}")

    # ── 4. Uji Kointegrasi Johansen ────────────────────────────────────────
    section("LANGKAH 4: UJI KOINTEGRASI JOHANSEN")
    k_ar_diff = max(best_lag - 1, 1)
    johansen_res = run_johansen_test(df, det_order=1, k_ar_diff=k_ar_diff, verbose=True)
    johansen_df  = johansen_to_dataframe(johansen_res)
    johansen_df.to_csv(os.path.join(TBL_DIR, "johansen_results.csv"), index=False)
    print(f"\n  💾 Tabel Johansen disimpan.")

    # ── 5. Estimasi VAR ────────────────────────────────────────────────────
    section("LANGKAH 5: ESTIMASI MODEL VAR")
    var_fitted = estimate_var(df, lag=best_lag, verbose=True)
    diagnostics = residual_diagnostics(var_fitted, model_type="VAR", verbose=True)

    # ── 6. Error Correction Model (ECM) ───────────────────────────────────
    section("LANGKAH 6: ERROR CORRECTION MODEL (ECM)")
    ecm_summary, ecm_all = run_all_ecm(df, lags=1, verbose=True)
    ecm_summary.to_csv(os.path.join(TBL_DIR, "ecm_results.csv"), index=False)
    print(f"\n  💾 Tabel ECM disimpan.")

    if save_plots:
        plot_ecm_summary(ecm_summary,
                         save_path=os.path.join(FIG_DIR, "4_ecm_summary.png"),
                         verbose=True)

    # ── 7. Granger Causality ───────────────────────────────────────────────
    section("LANGKAH 7: UJI KAUSALITAS GRANGER")
    pval_matrix, granger_rows = run_granger_matrix(df, maxlag=4,
                                                   use_diff=True, verbose=True)
    granger_df = pd.DataFrame(granger_rows)
    granger_df.to_csv(os.path.join(TBL_DIR, "granger_results.csv"), index=False)
    print(f"\n  💾 Tabel Granger disimpan.")

    if save_plots:
        plot_granger_matrix(pval_matrix,
                            save_path=os.path.join(FIG_DIR, "5_granger_matrix.png"),
                            verbose=True)

    # ── 8. IRF & FEVD ──────────────────────────────────────────────────────
    section("LANGKAH 8: IMPULSE RESPONSE FUNCTION (IRF)")
    irf_obj = compute_irf(var_fitted, periods=20)

    if save_plots:
        plot_irf(irf_obj, var_fitted, periods=20,
                 save_path=os.path.join(FIG_DIR, "6_irf.png"),
                 verbose=True)

    section("LANGKAH 9: VARIANCE DECOMPOSITION (FEVD)")
    fevd_dict = compute_fevd(var_fitted, periods=20)
    fevd_df   = fevd_to_dataframe(fevd_dict)
    fevd_df.to_csv(os.path.join(TBL_DIR, "fevd_results.csv"), index=False)
    print(f"  💾 Tabel FEVD disimpan.")

    if save_plots:
        plot_fevd(fevd_dict, periods=20,
                  save_path=os.path.join(FIG_DIR, "7_fevd.png"),
                  verbose=True)

    # ── Selesai ────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'═'*80}")
    print(f"  ✅ Analisis selesai dalam {elapsed:.1f} detik.")
    print(f"  📁 Gambar : {FIG_DIR}")
    print(f"  📁 Tabel  : {TBL_DIR}")
    print(f"{'═'*80}\n")


# ─── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ECM-VAR Makroekonomi Indonesia – Pipeline Runner"
    )
    parser.add_argument("--no-api", action="store_true",
                        help="Gunakan data simulasi (skip World Bank API)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Jangan simpan plot (hanya cetak output teks)")
    args = parser.parse_args()

    run_pipeline(
        use_api   = not args.no_api,
        save_plots= not args.no_plots,
    )
