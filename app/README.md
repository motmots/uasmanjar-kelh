# Website demo Kelompok H

Website lokal untuk mencoba model klasifikasi serangan (XGBoost TPE), melihat alasan prediksinya, dan membaca hasil penelitian. Rancangannya ada di [RANCANGAN.md](RANCANGAN.md).

Semua perintah dijalankan dari folder `FP` (folder yang berisi `app`).

## Memasang (sekali saja)

Butuh Python 3.11 dan koneksi internet saat memasang.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install -r app\backend\requirements.txt
```

## Menjalankan

```powershell
.\.venv\Scripts\python app\backend\main.py
```

Buka http://127.0.0.1:8000 di browser. Tunggu beberapa detik sampai model selesai dimuat. Setelah terpasang, website tidak butuh internet. Hentikan dengan Ctrl+C.

Kalau muncul pesan port 8000 sudah dipakai, tutup server lain yang masih jalan.

## Isi

| Halaman | Isi |
|---|---|
| Demo | Ambil sampel per kelas, acak, yang salah diprediksi, atau upload CSV. Tampil prediksi, probabilitas, SHAP, 10 tetangga terdekat, dan catatan kalau model ragu atau labelnya ambigu |
| Hasil penelitian | Model terbaik, tabel 11 metode, tuning, cross-validation, confusion matrix |
| Analisis model | F1 per kelas, kelas yang tertukar, label ambigu, TTL dan IP, SHAP global |

CSV untuk upload: wajib memuat 47 kolom fitur dengan nama seperti di dataset, dipisah koma, maksimal 5 MB dan 1.000 baris. Kolom `Attack` opsional. Kolom lain diabaikan.

## File yang ikut repo

- `app/frontend/dist/` adalah hasil build tampilan, jadi untuk menjalankan website tidak perlu Node.js.
- `app/backend/data/ambigu.npz` adalah tanda baris berlabel ambigu. Dibuat ulang dengan `.\.venv\Scripts\python app\backend\siapkan_data.py`, yang butuh CSV mentah `data\NF-UNSW-NB15-v3.csv` (tidak ikut repo).

Website hanya membaca `models/`, `data/`, `results/`, dan `paper/script/data/`. File upload diproses di memori dan tidak disimpan. Server hanya bisa diakses dari komputer sendiri.

## Mengubah tampilan

Butuh Node.js 22.12 atau lebih baru.

```powershell
cd app\frontend
```

```powershell
npm install
```

```powershell
npm run build
```

Untuk melihat perubahan langsung, jalankan server Python seperti di atas, lalu `npm run dev` di `app\frontend`.

## Tes

```powershell
.\.venv\Scripts\python -m pytest app\backend\tests
```

```powershell
cd app\frontend; npm test
```

Kalimat kesimpulan di halaman Hasil dan Analisis ditulis tangan dari paper (`paper/script/content.py`). Kalau hasil eksperimen berubah, kalimat itu harus diperbarui juga.
