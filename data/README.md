# Dokumentasi Dataset

Data faktur pengeluaran barang asli milik perusahaan mitra (disamarkan sebagai **PT Agro Sarana Utama**) disimpan secara lokal dan **tidak diunggah** ke repositori ini sesuai kesepakatan kerahasiaan data komersial.

## Skema Kolom yang Dibaca oleh `forecasting.py`

Aplikasi membaca file Excel (`.xls` / `.xlsx`) pada *sheet* bernama **`Rekap`** dengan empat atribut utama berikut:

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `Invoice No.` | string | Nomor faktur transaksi (digunakan bersama 3 kolom lain untuk eliminasi duplikasi persis) |
| `Invoice Date` | date (`YYYY-MM-DD`) | Tanggal transaksi faktur |
| `Item Description` | string | Nama/identitas SKU produk |
| `Quantity` | numeric | Jumlah unit kemasan keluar (nilai `<= 0` dipisahkan otomatis sebagai retur/koreksi) |

## Pengujian dengan Data Sampel Sintetis

Untuk mencoba dasbor Streamlit tanpa data asli perusahaan, gunakan file sintetis anonim yang tersedia di:
* `data/sample/sample_dummy.xlsx` (mencakup 8 SKU sintetis mewakili pola *Smooth*, *Erratic*, *Lumpy*, dan *Intermittent* beserta beberapa baris retur/duplikasi uji coba).
