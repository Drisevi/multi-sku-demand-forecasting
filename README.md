# Evaluasi Model Machine Learning dan Ensemble untuk Prediksi Permintaan Multi-SKU dengan Validasi Deret Waktu

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://forecastingdev.streamlit.app/)

Repositori Tugas Akhir Program Studi Informatika, Fakultas Teknologi dan Desain, Universitas Pembangunan Jaya.

> **Judul Artikel:** Evaluasi Model Machine Learning dan Ensemble untuk Prediksi Permintaan Multi-SKU dengan Validasi Deret Waktu (*Evaluation of Machine Learning and Ensemble Models for Multi-SKU Demand Forecasting with Time-Series Validation*)
>
> **Penulis:** Sri Devi & Ida Nurhaida  
> **Publikasi:** *SISTEMASI: Jurnal Sistem Informasi*, Vol. 15, No. 11, 2026, hlm. 4878–4892 (ISSN: 2302-8149, e-ISSN: 2540-9719)  
> **Live Demo Dasbor:** [https://forecastingdev.streamlit.app/](https://forecastingdev.streamlit.app/)

---

## Ringkasan Penelitian

Penelitian ini mengevaluasi 10 metode peramalan permintaan—meliputi *baseline* statistik (**Naïve, MA-4, ETS, Croston-SBA**), *Machine Learning* (**Random Forest, SVR**), *Deep Learning* (**LSTM**), **Hybrid (LSTM + Out-of-Fold Residual RF)**, serta **Ensemble (Voting, Weighted Average)**—pada data transaksi riil gudang distribusi sarana pertanian (**PT Agro Sarana Utama**, nama disamarkan sesuai kesepakatan kerahasiaan data komersial).

* **Audit Pembersihan Data:** 20.051 baris transaksi awal (3 Jan 2024 – 28 Agu 2026) → pemisahan 195 retur/koreksi (`Quantity <= 0`) dan 204 duplikasi identik → **19.652 transaksi bersih** mencakup **145 SKU** selama **137 minggu efektif** (**109 minggu latih** dan **28 minggu uji holdout**).
* **Klasifikasi Pola Permintaan (Syntetos-Boylan pada 109 minggu latih):** 7 *Smooth* (4,83%), 26 *Erratic* (17,93%), 18 *Intermittent* (12,41%), 85 *Lumpy* (58,62%), dan 9 *Cold-Start / Inactive* (6,21%).
* **Protokol Bebas *Data Leakage*:** Klasifikasi ADI–CV², rekayasa fitur (`shift(1)`), penskalaan (`MinMaxScaler`), pembobotan *Weighted Ensemble* (invers MAE validasi), pelatihan residual RF, serta estimasi ketidakpastian persediaan ($\sigma_{e,val}$) dilakukan murni di dalam **5-Fold Rolling-Origin Cross-Validation** pada periode pelatihan.

> **Catatan Kerahasiaan Data:** Dataset transaksi asli perusahaan **tidak disertakan** di repositori publik ini demi menjaga kerahasiaan data komersial. Untuk pengujian fungsionalitas aplikasi Streamlit, tersedia data sampel sintetis pada `data/sample/sample_dummy.xlsx`.

---

## Struktur Repositori

```text
multi-sku-demand-forecasting/
├── forecasting.py               # Aplikasi dasbor interaktif Streamlit (klasifikasi SKU & simulasi SS/ROP/CSL)
├── requirements.txt             # Daftar dependensi Python
├── README.md                    # Dokumentasi utama proyek TA
├── .gitignore                   # Pengecualian data asli (.xls/.xlsx), .venv, dan dokumen manuskrip
├── configs/
│   └── experiment_config.json   # Parameter eksperimen (split 109/28, 5-fold CV, ADI/CV², Z=1.65, L=2)
├── data/
│   ├── README.md                # Dokumentasi skema kolom input & kebijakan privasi data
│   └── sample/
│       └── sample_dummy.xlsx    # Dataset sintetis anonim (sheet 'Rekap') untuk uji coba penguji
├── notebooks/                   # (Opsional) Notebook eksperimen 10 model & presentasi sidang
└── outputs/                     # (Opsional) Artefak tabel (CSV) & gambar (PNG) hasil eksperimen
```

---

## Aplikasi Dasbor Interaktif (Streamlit)

### Akses Online (Live Demo)
Dasbor dapat langsung dicoba melalui tautan berikut tanpa instalasi lokal:
* **URL:** [https://forecastingdev.streamlit.app/](https://forecastingdev.streamlit.app/)
* Unduh file sampel `data/sample/sample_dummy.xlsx` dari repositori ini, unggah ke dasbor, pilih salah satu SKU pada menu dropdown, lalu klik **Jalankan Evaluasi Model** untuk melihat hasil *Std. Error Validasi*, rekomendasi **Safety Stock**, **Reorder Point (ROP)**, dan estimasi **Cycle Service Level (CSL)**.

### Menjalankan Secara Lokal

**Environment:**
* **OS:** Windows 11 (64-bit)
* **Python:** 3.11 (disarankan menggunakan virtual environment `.venv`)
* **Dependensi utama (`forecasting.py`):** `streamlit`, `pandas`, `numpy`, `scikit-learn`, `tensorflow`, `openpyxl`, `xlrd` (tercantum pada `requirements.txt`).
* **Reproduktifitas:** Seed dikunci (`np.random.seed(42)` dan `tf.random.set_seed(42)`) agar hasil pada dasbor konsisten di setiap pemuatan ulang.

**Instalasi & Eksekusi:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run forecasting.py
```

Aplikasi akan terbuka secara default pada `http://localhost:8501`.

---

## Ringkasan Hasil Evaluasi (136 SKU Aktif, 28 Minggu Holdout)

| Strategi / Model | Median MASE | Mean MASE | Catatan |
| :--- | :---: | :---: | :--- |
| **MA-4 (Baseline)** | **0,778** | 1,010 | Median terendah pada data uji |
| **ETS (Baseline)** | 0,780 | 0,985 | Terbaik pada kategori *Smooth* (0,808) & *Lumpy* (0,804) |
| **LSTM** | 0,793 | **0,976** | Mean terendah; terpilih validasi untuk *Erratic* & *Intermittent* |
| **Pattern-Aware (Seleksi Validasi)** | 0,804 | 0,992 | Mengungguli 7 dari 10 model tunggal |
| **Weighted Average Ensemble** | 0,820 | 1,012 | Terpilih validasi untuk *Smooth* (0,799) & *Lumpy* (0,878) |

* **Simulasi Persediaan (4 SKU Representatif, L = 2 minggu, Target SL = 95%):** Menghasilkan estimasi **Cycle Service Level (CSL)** sebesar **100,00%** pada *NARAXONE 1L* (0/28 minggu *stockout*) dan **96,43%** pada *NARATOP 1L*, *NARALLY 5 GRAM*, serta *NARAPON 500 ML* (masing-masing 1/28 minggu *stockout*).

## Batasan Penelitian

* Target prediksi merupakan *realized gross outbound demand* (pengeluaran barang terealisasi), bukan *uncensored true demand* karena belum tersedia pencatatan *backorders* atau *lost sales*.
* Simulasi *Safety Stock*, *ROP*, dan *CSL* menggunakan asumsi *lead time* statis (L = 2 minggu) tanpa data aktual stok fisik (*on-hand inventory*), sehingga berfungsi sebagai alat bantu keputusan indikatif bagi perencanaan pengadaan gudang.

## Sitasi

```bibtex
@article{devi2026evaluasi,
  title   = {Evaluasi Model Machine Learning dan Ensemble untuk Prediksi Permintaan Multi-SKU dengan Validasi Deret Waktu},
  author  = {Devi, Sri and Nurhaida, Ida},
  journal = {SISTEMASI: Jurnal Sistem Informasi},
  volume  = {15},
  number  = {11},
  pages   = {4878--4892},
  year    = {2026}
}
```
