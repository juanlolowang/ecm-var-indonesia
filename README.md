# 📊 ECM-VAR Makroekonomi Indonesia

**Implementasi Metode Cointegration dan Error Correction Model (ECM) dengan VAR untuk Menganalisis Hubungan Dinamis Antara Inflasi, Pertumbuhan PDB, dan Suku Bunga di Indonesia**

---

## 📁 Struktur Proyek

```
ecm-var-indonesia/
├── data/
│   ├── raw/                    # Data mentah
│   └── processed/
│       └── macro_data.csv      # Data siap analisis
├── notebooks/
│   └── main_analysis.ipynb     # Notebook Jupyter komprehensif
├── src/
│   ├── data_loader.py          # Load & preprocessing data
│   ├── unit_root_tests.py      # ADF & KPSS tests
│   ├── cointegration.py        # Johansen cointegration test
│   ├── var_model.py            # VAR / VECM estimation
│   ├── ecm_model.py            # Error Correction Model
│   ├── causality.py            # Granger causality
│   ├── irf_fevd.py             # IRF & FEVD
│   └── visualization.py        # Plot & chart functions
├── output/
│   ├── figures/                # Plot output (.png)
│   └── tables/                 # Tabel hasil (.csv)
├── run_analysis.py             # 🚀 Runner utama
├── requirements.txt
└── README.md
```

---

## 🚀 Cara Menjalankan

### 1. Setup Environment

```bash
cd ecm-var-indonesia

# Buat virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Jalankan Full Pipeline

```bash
# Dengan data World Bank API (butuh internet)
python run_analysis.py

# Tanpa API (gunakan data simulasi realistis)
python run_analysis.py --no-api

# Tanpa simpan plot (hanya output teks)
python run_analysis.py --no-api --no-plots
```

### 3. Jupyter Notebook (Interaktif)

```bash
jupyter notebook notebooks/main_analysis.ipynb
```

---

## 📐 Metodologi

| Langkah | Metode | Tujuan |
|---------|--------|--------|
| 1 | **EDA** | Eksplorasi data, tren, dan pola |
| 2 | **ADF & KPSS Test** | Uji stasioneritas (I(0) vs I(1)) |
| 3 | **Lag Selection** | AIC/BIC untuk VAR optimal |
| 4 | **Johansen Test** | Uji kointegrasi jangka panjang |
| 5 | **VAR / VECM** | Estimasi model dinamis sistem |
| 6 | **ECM** | Hubungan jangka pendek & kecepatan penyesuaian |
| 7 | **Granger Causality** | Arah kausalitas antar variabel |
| 8 | **IRF** | Respons terhadap guncangan (shock) |
| 9 | **FEVD** | Dekomposisi variasi prediksi |

---

## 📊 Variabel

| Variabel | Simbol | Sumber | Frekuensi |
|----------|--------|--------|-----------|
| Inflasi (CPI YoY%) | INF | World Bank / BPS | Kuartalan |
| Pertumbuhan PDB (%) | GDP | World Bank / BPS | Kuartalan |
| Suku Bunga BI Rate (%) | INT | Bank Indonesia | Kuartalan |

**Periode**: 2000Q1 – 2023Q4 (96 observasi kuartalan)

---

## 📦 Dependencies

```
statsmodels >= 0.14.0   # Ekonometrika inti (VAR, VECM, ADF, Johansen)
pandas >= 2.0.0         # Manipulasi data
numpy >= 1.24.0         # Komputasi numerik
matplotlib >= 3.7.0     # Visualisasi
seaborn >= 0.12.0       # Visualisasi statistik
wbgapi >= 1.0.12        # World Bank API
scipy >= 1.10.0         # Statistik
tabulate >= 0.9.0       # Format tabel
jupyter >= 1.0.0        # Notebook interaktif
```

---

## 📄 Output

Setelah menjalankan `python run_analysis.py`, hasil tersimpan di:

**`output/figures/`**
- `1_timeseries.png` — Plot deret waktu 3 variabel
- `2_correlation.png` — Heatmap korelasi
- `3_stationarity.png` — Level vs First Difference
- `4_ecm_summary.png` — Speed of adjustment (α)
- `5_granger_matrix.png` — Matriks kausalitas Granger
- `6_irf.png` — Impulse Response Function
- `7_fevd.png` — Variance Decomposition

**`output/tables/`**
- `adf_kpss_results.csv` — Hasil uji stasioneritas
- `johansen_results.csv` — Hasil uji kointegrasi
- `ecm_results.csv` — Ringkasan hasil ECM
- `granger_results.csv` — Hasil Granger causality
- `fevd_results.csv` — Tabel FEVD numerik

---

## 📚 Referensi

- Engle, R.F., & Granger, C.W.J. (1987). *Co-integration and Error Correction*. Econometrica, 55(2), 251–276.
- Johansen, S. (1991). *Estimation and Hypothesis Testing of Cointegration Vectors*. Econometrica, 59(6), 1551–1580.
- Sims, C.A. (1980). *Macroeconomics and Reality*. Econometrica, 48(1), 1–48.
- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
