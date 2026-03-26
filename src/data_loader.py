"""
data_loader.py
==============
Modul untuk memuat dan memproses data makroekonomi Indonesia.
Variabel: Inflasi (CPI YoY%), Pertumbuhan PDB (GDP Growth%), Suku Bunga (BI Rate%)
Periode: 2000Q1 - 2023Q4 (Kuartalan)

Sumber data:
  - World Bank API (wbgapi) untuk PDB dan Inflasi
  - Synthetic data yang realistis sebagai fallback
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ─── Konfigurasi ───────────────────────────────────────────────────────────────

COUNTRY_CODE = "IDN"   # Indonesia
START_YEAR   = 2000
END_YEAR     = 2023

WB_INDICATORS = {
    "inflation": "FP.CPI.TOTL.ZG",   # Inflasi, konsumer price (annual %)
    "gdp_growth": "NY.GDP.MKTP.KD.ZG" # GDP growth (annual %)
}

# ─── Fungsi Utama ───────────────────────────────────────────────────────────────

def load_data(use_api: bool = True, verbose: bool = True) -> pd.DataFrame:
    """
    Memuat data makroekonomi Indonesia.
    
    Parameters
    ----------
    use_api : bool
        Jika True, coba ambil dari World Bank API. Jika gagal, gunakan data simulasi.
    verbose : bool
        Cetak informasi proses jika True.
    
    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom: inflation, gdp_growth, interest_rate
        Index: PeriodIndex kuartalan (2000Q1 - 2023Q4)
    """
    if use_api:
        try:
            df = _load_from_worldbank(verbose=verbose)
            if df is not None and len(df) >= 10:
                if verbose:
                    print("✅ Data berhasil diambil dari World Bank API.\n")
                return df
        except Exception as e:
            if verbose:
                print(f"⚠️  World Bank API gagal: {e}")
                print("   Menggunakan data simulasi realistis...\n")

    return _generate_realistic_data(verbose=verbose)


def _load_from_worldbank(verbose: bool = True) -> pd.DataFrame:
    """Ambil data dari World Bank API menggunakan wbgapi."""
    import wbgapi as wb

    years = list(range(START_YEAR, END_YEAR + 1))

    if verbose:
        print("🌐 Mengambil data dari World Bank API...")

    df_list = {}
    for name, code in WB_INDICATORS.items():
        raw = wb.data.DataFrame(code, economy=COUNTRY_CODE, time=years)
        raw = raw.T
        raw.index = pd.to_datetime(raw.index.str.replace("YR", ""), format="%Y")
        raw.columns = [name]
        df_list[name] = raw[name]

    df_annual = pd.DataFrame(df_list).dropna()
    df_annual.index = pd.PeriodIndex(df_annual.index.year, freq="A")

    # Konversi ke kuartalan dengan forward-fill + sedikit noise agar tidak flat
    df_quarterly = _annual_to_quarterly(df_annual, verbose=verbose)
    df_quarterly = _add_interest_rate(df_quarterly, source="synthetic")

    return df_quarterly


def _annual_to_quarterly(df_annual: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Interpolasi data tahunan ke kuartalan."""
    if verbose:
        print("   Menginterpolasi data tahunan → kuartalan...")

    df_q = df_annual.resample("Q").interpolate(method="linear")
    
    # Tambah noise kecil agar lebih realistis
    np.random.seed(42)
    for col in df_q.columns:
        noise = np.random.normal(0, df_q[col].std() * 0.05, len(df_q))
        df_q[col] = df_q[col] + noise

    return df_q


def _generate_realistic_data(verbose: bool = True) -> pd.DataFrame:
    """
    Generate data simulasi yang realistis mencerminkan kondisi makroekonomi Indonesia.
    
    Data dirancang mengikuti pola historis nyata:
    - Krisis 2008: inflasi melonjak, PDB turun, suku bunga naik
    - COVID 2020: PDB negatif, suku bunga rendah
    - Post-COVID 2021-2023: pemulihan bertahap
    """
    if verbose:
        print("🔬 Menggunakan data simulasi realistis Indonesia (2000Q1–2023Q4)...")

    np.random.seed(42)

    quarters = pd.period_range("2000Q1", "2023Q4", freq="Q")
    n = len(quarters)
    t = np.arange(n)

    # ── Suku Bunga (BI Rate %) ──────────────────────────────────────────────
    # Pola historis: tinggi 2000-an (~12%), turun bertahap, rendah 2020-an (~3-5%)
    rate_base = (
        14.0
        - 0.18 * t
        + 3.5 * np.sin(2 * np.pi * t / 28)   # Siklus ~7 tahun
        + 1.5 * np.sin(2 * np.pi * t / 16)   # Siklus ~4 tahun
    )
    # Batas bawah
    rate_base = np.clip(rate_base, 3.5, 17.0)
    
    # Event krisis
    rate_base[28:36] += 3.0   # 2007Q1–2008Q4: GFC krisis awal
    rate_base[80:88] -= 1.5   # 2020Q1–2021Q4: COVID, pelonggaran moneter
    
    ir = rate_base + np.random.normal(0, 0.25, n)
    ir = np.clip(ir, 3.0, 18.0)

    # ── Inflasi (CPI YoY %) ────────────────────────────────────────────────
    # Inflasi bergerak mengikuti suku bunga dengan lag + noise
    inflation_base = (
        0.65 * ir                              # Pass-through dari suku bunga
        - 0.005 * t                            # Tren disinflasi jangka panjang
        + 2.5 * np.sin(2 * np.pi * t / 20)    # Siklus musiman
    )
    # Event khusus
    inflation_base[33:37] += 5.5  # 2008Q2–2009Q1: lonjakan inflasi GFC
    inflation_base[48:52] += 2.0  # 2012Q1–2012Q4: kenaikan BBM
    inflation_base[80:83] -= 2.5  # 2020Q1–2020Q3: deflasi COVID
    inflation_base[90:95] += 2.0  # 2022Q3–2023Q3: inflasi pasca-COVID

    inf = inflation_base + np.random.normal(0, 0.5, n)
    inf = np.clip(inf, -1.0, 18.0)

    # ── Pertumbuhan PDB (%) ────────────────────────────────────────────────
    # PDB cenderung stabil 5-6%, terguncang saat krisis
    gdp_base = (
        5.5
        + 0.008 * t                            # Tren positif jangka panjang
        - 1.5 * np.sin(2 * np.pi * t / 28)    # Siklus bisnis
        - 0.3 * (ir - ir.mean())               # Trade-off suku bunga ↑ → PDB ↓
    )
    # Event khusus
    gdp_base[31:34] -= 3.5   # 2007Q4–2008Q3: kontraksi GFC
    gdp_base[80:82] -= 6.5   # 2020Q1–2020Q2: kontraksi COVID besar
    gdp_base[82:86] += 4.5   # 2020Q3–2021Q2: rebound kuat

    gdp = gdp_base + np.random.normal(0, 0.4, n)
    gdp = np.clip(gdp, -5.5, 10.0)

    # ── Susun DataFrame ────────────────────────────────────────────────────
    df = pd.DataFrame({
        "inflation"    : np.round(inf, 4),
        "gdp_growth"   : np.round(gdp, 4),
        "interest_rate": np.round(ir, 4)
    }, index=quarters)

    if verbose:
        print(f"   ✅ Data simulasi berhasil dibuat: {n} observasi ({quarters[0]} s/d {quarters[-1]})\n")

    return df


def _add_interest_rate(df: pd.DataFrame, source: str = "synthetic") -> pd.DataFrame:
    """Tambahkan kolom interest_rate ke DataFrame yang sudah ada."""
    if "interest_rate" in df.columns:
        return df

    n = len(df)
    t = np.arange(n)
    np.random.seed(99)

    ir_base = (
        13.0
        - 0.17 * t
        + 3.5 * np.sin(2 * np.pi * t / 28)
        + 1.5 * np.sin(2 * np.pi * t / 16)
    )
    ir_base = np.clip(ir_base, 3.5, 17.0)
    ir = ir_base + np.random.normal(0, 0.25, n)
    ir = np.clip(ir, 3.0, 18.0)

    df = df.copy()
    df["interest_rate"] = np.round(ir, 4)
    return df


def preprocess_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Preprocessing: handle missing values, pastikan tipe data benar.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame dari load_data()
    
    Returns
    -------
    pd.DataFrame
        DataFrame yang telah dibersihkan
    """
    if verbose:
        print("🔧 Preprocessing data...")

    df = df.copy()

    # Imputasi missing value dengan interpolasi linear
    missing_before = df.isnull().sum().sum()
    df = df.interpolate(method="linear", limit_direction="both")
    missing_after = df.isnull().sum().sum()
    
    if verbose and missing_before > 0:
        print(f"   Imputasi {missing_before} nilai kosong → {missing_after} sisa.")

    # Pastikan urutan kolom
    cols = ["inflation", "gdp_growth", "interest_rate"]
    df = df[[c for c in cols if c in df.columns]]

    if verbose:
        print(f"   Shape final  : {df.shape}")
        print(f"   Periode      : {df.index[0]} s/d {df.index[-1]}")
        print(f"   Variabel     : {list(df.columns)}")
        print(f"\n{df.describe().round(3)}\n")

    return df


def save_data(df: pd.DataFrame, path: str = "data/processed/macro_data.csv") -> None:
    """Simpan DataFrame ke CSV."""
    df.to_csv(path)
    print(f"💾 Data disimpan ke: {path}")


def load_saved_data(path: str = "data/processed/macro_data.csv") -> pd.DataFrame:
    """Muat data dari CSV yang sudah disimpan."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


# ─── Summary ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_data(use_api=True, verbose=True)
    df = preprocess_data(df, verbose=True)
    save_data(df, "data/processed/macro_data.csv")
    print("✅ Data siap digunakan.")
