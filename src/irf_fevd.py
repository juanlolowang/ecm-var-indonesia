"""
irf_fevd.py
===========
Modul Impulse Response Function (IRF) dan Forecast Error Variance Decomposition (FEVD).

- IRF: mengukur respons satu variabel terhadap shock (guncangan) pada variabel lain
- FEVD: mengukur proporsi variasi pada variabel Y yang disebabkan oleh shock X
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from statsmodels.tsa.vector_ar.var_model import VAR
import warnings
warnings.filterwarnings('ignore')

VAR_LABELS = {
    "inflation"    : "Inflasi",
    "gdp_growth"   : "Perturb. PDB",
    "interest_rate": "Suku Bunga",
}

PALETTE = ["#4C72B0", "#DD8452", "#55A868"]


# ─── IRF Computation ──────────────────────────────────────────────────────────

def compute_irf(var_fitted, periods: int = 20, orth: bool = True):
    """
    Hitung Impulse Response Function.
    
    Parameters
    ----------
    var_fitted : VARResults object
    periods    : jumlah periode ke depan
    orth       : gunakan orthogonalized IRF (Cholesky decomposition)
    
    Returns
    -------
    irf object dari statsmodels
    """
    irf = var_fitted.irf(periods=periods)
    return irf


def plot_irf(irf_obj, var_fitted, periods: int = 20,
             save_path: str = None, verbose: bool = True) -> None:
    """
    Plot IRF dalam grid (impulse × response).
    
    Parameters
    ----------
    irf_obj   : IRF object dari statsmodels
    var_fitted: VAR hasil fit (untuk mendapat nama kolom)
    periods   : horizon
    save_path : path simpan gambar
    """
    names = list(var_fitted.model.endog_names)
    n     = len(names)
    labels = [VAR_LABELS.get(n_, n_) for n_ in names]

    # Ambil IRF values
    irf_vals = irf_obj.orth_irfs    # shape: (periods+1, n_vars, n_vars)
    # Confidence intervals
    try:
        ci_lower = irf_obj.cum_effect_stderr   # fallback
    except:
        ci_lower = None

    fig, axes = plt.subplots(n, n, figsize=(5*n, 3.5*n),
                              constrained_layout=True)
    fig.suptitle("Impulse Response Function — Orthogonalized\n"
                 "Makroekonomi Indonesia (Inflasi, PDB, Suku Bunga)",
                 fontsize=14, fontweight="bold", y=1.01)

    periods_arr = np.arange(periods + 1)

    for i, resp in enumerate(names):   # baris = response variable
        for j, imp in enumerate(names): # kolom = impulse variable
            ax = axes[i][j] if n > 1 else axes

            irf_line = irf_vals[:, i, j]

            # Confidence interval via bootstrap-like approximation (1.96 * std)
            try:
                stderr = irf_obj.stderr()
                ci_low = irf_line - 1.96 * stderr[:, i, j]
                ci_hi  = irf_line + 1.96 * stderr[:, i, j]
                ax.fill_between(periods_arr, ci_low, ci_hi,
                                alpha=0.2, color=PALETTE[j % len(PALETTE)])
            except Exception:
                pass

            ax.plot(periods_arr, irf_line,
                    color=PALETTE[j % len(PALETTE)], linewidth=2.0)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
            ax.set_xlim(0, periods)
            ax.set_xlabel("Kuartal", fontsize=9)
            ax.set_ylabel("Respons", fontsize=9)
            ax.set_title(f"Shock: {labels[j]} → {labels[i]}", fontsize=9, fontweight="bold")
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 IRF plot disimpan: {save_path}")
    plt.show()


# ─── FEVD Computation & Plot ──────────────────────────────────────────────────

def compute_fevd(var_fitted, periods: int = 20) -> dict:
    """
    Hitung Forecast Error Variance Decomposition.
    
    Returns
    -------
    dict: {variable_name: DataFrame (periods x variables)}
    """
    fevd_obj = var_fitted.fevd(periods=periods)
    names    = list(var_fitted.model.endog_names)

    result = {}
    for i, name in enumerate(names):
        df_fevd = pd.DataFrame(
            fevd_obj.decomp[i],
            columns=names
        )
        df_fevd.index = range(1, periods + 1)
        result[name] = df_fevd

    return result


def plot_fevd(fevd_dict: dict, periods: int = 20,
              save_path: str = None, verbose: bool = True) -> None:
    """
    Plot FEVD sebagai stacked bar chart untuk setiap variabel.
    """
    names  = list(fevd_dict.keys())
    n      = len(names)
    labels = [VAR_LABELS.get(n_, n_) for n_ in names]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

    fig, axes = plt.subplots(1, n, figsize=(6*n, 5), constrained_layout=True)
    if n == 1:
        axes = [axes]

    fig.suptitle("Forecast Error Variance Decomposition (FEVD)\n"
                 "Makroekonomi Indonesia — 20 Kuartal ke Depan",
                 fontsize=13, fontweight="bold")

    for ax_idx, (var_name, df) in enumerate(fevd_dict.items()):
        ax = axes[ax_idx]
        period_sel = [1, 2, 4, 8, 12, 16, 20]
        period_sel = [p for p in period_sel if p <= periods]
        df_sel = df.loc[period_sel] * 100  # persen

        bottom = np.zeros(len(period_sel))
        for v_idx, v_name in enumerate(names):
            ax.bar(
                range(len(period_sel)),
                df_sel[v_name].values,
                bottom=bottom,
                label=VAR_LABELS.get(v_name, v_name),
                color=colors[v_idx % len(colors)],
                edgecolor="white",
                linewidth=0.8,
                alpha=0.85,
            )
            bottom += df_sel[v_name].values

        ax.set_xticks(range(len(period_sel)))
        ax.set_xticklabels([f"Q{p}" for p in period_sel], fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Kontribusi (%)", fontsize=10)
        ax.set_title(f"Variabel: {VAR_LABELS.get(var_name, var_name)}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Horizon (Kuartal)", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 FEVD plot disimpan: {save_path}")
    plt.show()


def fevd_to_dataframe(fevd_dict: dict) -> pd.DataFrame:
    """Konversi semua FEVD ke satu DataFrame gabungan untuk disimpan ke CSV."""
    dfs = []
    for var_name, df in fevd_dict.items():
        df_pct = (df * 100).round(4)
        df_pct["response_var"] = var_name
        df_pct["period"]       = df_pct.index
        dfs.append(df_pct)
    return pd.concat(dfs, ignore_index=True)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.data_loader import load_data, preprocess_data
    from src.var_model import estimate_var, select_lag_order

    df = preprocess_data(load_data(verbose=False), verbose=False)
    lag_sel = select_lag_order(df, verbose=False)
    var_fit = estimate_var(df, lag=lag_sel["best_lag"], verbose=False)
    irf = compute_irf(var_fit, periods=20)
    plot_irf(irf, var_fit, save_path="output/figures/3_irf.png")
    fevd = compute_fevd(var_fit, periods=20)
    plot_fevd(fevd, save_path="output/figures/4_fevd.png")
