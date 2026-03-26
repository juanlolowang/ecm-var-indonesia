"""
visualization.py
================
Modul visualisasi untuk analisis ECM-VAR makroekonomi Indonesia.
Menghasilkan plot berkualitas tinggi untuk publikasi/laporan akademik.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─── Style Global ─────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("deep")
FONT_TITLE  = {"fontsize": 13, "fontweight": "bold"}
FONT_LABEL  = {"fontsize": 11}
FONT_TICK   = {"fontsize": 9}

COLORS = {
    "inflation"    : "#E74C3C",   # merah
    "gdp_growth"   : "#2ECC71",   # hijau
    "interest_rate": "#3498DB",   # biru
}
VAR_LABELS = {
    "inflation"    : "Inflasi (CPI YoY%)",
    "gdp_growth"   : "Pertumbuhan PDB (%)",
    "interest_rate": "Suku Bunga BI Rate (%)",
}
PERIOD_LABELS = {
    2008 : ("GFC\n2008", "#FF6B6B"),
    2015 : ("Perlambatan\n2015", "#FFA500"),
    2020 : ("COVID-19\n2020", "#A855F7"),
    2022 : ("Post-COVID\n2022", "#22D3EE"),
}


def _format_period_axis(ax, index):
    """Format sumbu-x dengan label kuartal yang lebih rapi."""
    try:
        years = [p.year for p in index]
        ticks = [i for i, y in enumerate(years)
                 if y % 4 == 0 and (i == 0 or years[i-1] != y)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(y) for y in [years[i] for i in ticks]],
                           rotation=45, ha="right", **FONT_TICK)
    except Exception:
        pass


# ─── 1. Time Series Plot ──────────────────────────────────────────────────────

def plot_time_series(df: pd.DataFrame, save_path: str = None,
                     verbose: bool = True) -> None:
    """
    Plot time series ketiga variabel dengan anotasi event ekonomi.
    """
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                              constrained_layout=True)
    fig.suptitle("Data Makroekonomi Indonesia (2000Q1 – 2023Q4)\n"
                 "Inflasi, Pertumbuhan PDB, dan Suku Bunga",
                 **FONT_TITLE)

    for ax, col in zip(axes, df.columns):
        color = COLORS.get(col, "#555555")
        label = VAR_LABELS.get(col, col)
        vals  = df[col].values
        x_arr = range(len(df))

        ax.plot(x_arr, vals, color=color, linewidth=1.8, label=label)
        ax.fill_between(x_arr, vals, alpha=0.1, color=color)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)

        # Anotasi event ekonomi
        years = [p.year for p in df.index]
        for target_year, (label_text, ev_color) in PERIOD_LABELS.items():
            matches = [i for i, y in enumerate(years) if y == target_year]
            if matches:
                x_pos = matches[0]
                ax.axvline(x_pos, color=ev_color, linewidth=1.2,
                           linestyle=":", alpha=0.7)
                if col == df.columns[0]:   # hanya label di subplot teratas
                    ax.text(x_pos + 0.5, ax.get_ylim()[1] * 0.9,
                            label_text, fontsize=7.5,
                            color=ev_color, ha="left", va="top")

        ax.set_ylabel(label, **FONT_LABEL)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        _format_period_axis(ax, df.index)

    axes[-1].set_xlabel("Tahun", **FONT_LABEL)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 Time series plot disimpan: {save_path}")
    plt.show()


# ─── 2. Correlation & Scatter Matrix ─────────────────────────────────────────

def plot_correlation(df: pd.DataFrame, save_path: str = None,
                     verbose: bool = True) -> None:
    """Heatmap korelasi + scatter plot antar variabel."""
    fig = plt.figure(figsize=(14, 6), constrained_layout=True)
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    # ── Heatmap ────────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    corr = df.rename(columns=VAR_LABELS).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt=".3f", cmap="RdYlGn",
        center=0, vmin=-1, vmax=1, linewidths=0.5,
        ax=ax1, annot_kws={"size": 11, "weight": "bold"},
        mask=False
    )
    ax1.set_title("Matriks Korelasi", **FONT_TITLE)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha="right")
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

    # ── Scatter: Inflasi vs Suku Bunga (warna = PDB) ───────────────────────
    ax2 = fig.add_subplot(gs[1])
    sc = ax2.scatter(
        df["interest_rate"], df["inflation"],
        c=df["gdp_growth"], cmap="RdYlGn", s=40, alpha=0.7, edgecolors="w", linewidths=0.5
    )
    plt.colorbar(sc, ax=ax2, label="Pertumbuhan PDB (%)")
    ax2.set_xlabel("Suku Bunga BI Rate (%)", **FONT_LABEL)
    ax2.set_ylabel("Inflasi (CPI YoY%)", **FONT_LABEL)
    ax2.set_title("Inflasi vs Suku Bunga\n(warna = Pertumbuhan PDB)", **FONT_TITLE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Analisis Korelasi — Makroekonomi Indonesia", **FONT_TITLE)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 Correlation plot disimpan: {save_path}")
    plt.show()


# ─── 3. Unit Root Visualization ───────────────────────────────────────────────

def plot_stationarity(df: pd.DataFrame, adf_results: pd.DataFrame,
                      save_path: str = None, verbose: bool = True) -> None:
    """
    Plot level vs first difference untuk setiap variabel
    disertai annotasi hasil ADF test.
    """
    cols = list(df.columns)
    n    = len(cols)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4*n), constrained_layout=True)
    fig.suptitle("Uji Stasioneritas (ADF) — Level vs First Difference\nMakroekonomi Indonesia",
                 **FONT_TITLE)

    for i, col in enumerate(cols):
        color = COLORS.get(col, "#555555")
        label = VAR_LABELS.get(col, col)

        # Level
        ax_l = axes[i][0]
        ax_l.plot(df[col].values, color=color, linewidth=1.6)
        ax_l.set_title(f"{label} — Level", fontsize=10, fontweight="bold")
        ax_l.set_ylabel("Nilai", **FONT_LABEL)
        ax_l.grid(True, alpha=0.3, linestyle="--")
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)

        # Ambil ADF p-value untuk level
        mask = (adf_results["Variabel"] == label) & (adf_results["Tingkat"] == "Level")
        if mask.any():
            pval = float(adf_results.loc[mask, "ADF p-value"].values[0])
            stat = "Stasioner" if pval < 0.05 else "Tidak Stasioner"
            ax_l.annotate(f"ADF p={pval:.4f}\n({stat})",
                          xy=(0.02, 0.05), xycoords="axes fraction",
                          fontsize=9,
                          color="green" if pval < 0.05 else "red",
                          bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        # First Difference
        ax_d = axes[i][1]
        diff_vals = df[col].diff().dropna().values
        ax_d.plot(diff_vals, color=color, linewidth=1.4, alpha=0.85)
        ax_d.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax_d.set_title(f"{label} — First Difference", fontsize=10, fontweight="bold")
        ax_d.set_ylabel("Δ Nilai", **FONT_LABEL)
        ax_d.grid(True, alpha=0.3, linestyle="--")
        ax_d.spines["top"].set_visible(False)
        ax_d.spines["right"].set_visible(False)

        mask_d = (adf_results["Variabel"] == label) & (adf_results["Tingkat"] == "1st Diff")
        if mask_d.any():
            pval_d = float(adf_results.loc[mask_d, "ADF p-value"].values[0])
            stat_d = "Stasioner" if pval_d < 0.05 else "Tidak Stasioner"
            ax_d.annotate(f"ADF p={pval_d:.4f}\n({stat_d})",
                          xy=(0.02, 0.05), xycoords="axes fraction",
                          fontsize=9,
                          color="green" if pval_d < 0.05 else "red",
                          bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 Stationarity plot disimpan: {save_path}")
    plt.show()


# ─── 4. ECM Speed of Adjustment ───────────────────────────────────────────────

def plot_ecm_summary(ecm_summary_df: pd.DataFrame,
                     save_path: str = None, verbose: bool = True) -> None:
    """
    Plot bar chart kecepatan penyesuaian (α) dari ECM.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    fig.suptitle("Error Correction Model — Hasil Estimasi\nKecepatan Penyesuaian (Speed of Adjustment)",
                 **FONT_TITLE)

    df = ecm_summary_df.copy().dropna(subset=["α (Speed of Adj.)"])
    vars_  = df["Variabel Dependen"].tolist()
    alphas = df["α (Speed of Adj.)"].astype(float).tolist()
    colors = ["#E74C3C" if a < 0 else "#3498DB" for a in alphas]

    # ── Alpha bar ──────────────────────────────────────────────────────────
    ax1 = axes[0]
    bars = ax1.barh(vars_, alphas, color=colors, edgecolor="white", height=0.55)
    ax1.axvline(0, color="black", linewidth=1.0)
    ax1.set_xlabel("α (Koefisien ECT)", **FONT_LABEL)
    ax1.set_title("Speed of Adjustment (α)", fontsize=11, fontweight="bold")
    for bar, val in zip(bars, alphas):
        ax1.text(val + 0.01 if val < 0 else val - 0.01,
                 bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}", va="center", ha="left" if val > 0 else "right",
                 fontsize=10, fontweight="bold",
                 color="white" if abs(val) > 0.15 else "black")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="x", alpha=0.3, linestyle="--")

    # ── Half-life bar ──────────────────────────────────────────────────────
    ax2 = axes[1]
    hl_col = "Half-life (kuartal)"
    df_hl = df[df[hl_col].notna()]
    if not df_hl.empty:
        hl_vals = df_hl[hl_col].astype(float).tolist()
        hl_vars = df_hl["Variabel Dependen"].tolist()
        bars2 = ax2.barh(hl_vars, hl_vals, color="#9B59B6",
                         edgecolor="white", height=0.55)
        for bar, val in zip(bars2, hl_vals):
            ax2.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f} qtr", va="center", fontsize=10)
    ax2.set_xlabel("Kuartal", **FONT_LABEL)
    ax2.set_title("Half-Life Penyesuaian (Kuartal)", fontsize=11, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", alpha=0.3, linestyle="--")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 ECM summary plot disimpan: {save_path}")
    plt.show()


# ─── 5. Granger Causality Network ─────────────────────────────────────────────

def plot_granger_matrix(pval_matrix: pd.DataFrame,
                        save_path: str = None, verbose: bool = True) -> None:
    """
    Heatmap matriks p-value Granger causality.
    """
    labels = [VAR_LABELS.get(c, c) for c in pval_matrix.columns]
    data   = pval_matrix.copy().astype(float)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    fig.suptitle("Matriks Kausalitas Granger\n(p-value; merah = signifikan 5%)",
                 **FONT_TITLE)

    # Custom colormap: hijau=signifikan, putih=tidak signifikan
    cmap = sns.diverging_palette(145, 10, as_cmap=True).reversed()
    sns.heatmap(
        data, annot=True, fmt=".4f", cmap="RdYlGn_r",
        vmin=0, vmax=0.2, linewidths=1, ax=ax,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_xlabel("X (Penyebab / Impulse)", **FONT_LABEL)
    ax.set_ylabel("Y (Akibat / Response)", **FONT_LABEL)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, rotation=0, fontsize=9)

    # Annotation: semakin merah semakin signifikan
    ax.text(0.5, -0.12, "Hijau < 0.05 → kausalitas signifikan",
            transform=ax.transAxes, ha="center", fontsize=9, color="green")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"  💾 Granger matrix plot disimpan: {save_path}")
    plt.show()
