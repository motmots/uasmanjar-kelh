# Rancangan website demo Kelompok H

Tanggal: 7 Desember 2026. Status: disetujui 7 Desember 2026.

## 1. Tujuan

Website demo untuk final project klasifikasi serangan jaringan 10 kelas (NF-UNSW-NB15-v3). Pengunjung bisa mencoba model, melihat alasan di balik satu prediksi, dan membaca hasil penelitian. Dipakai di laptop saat demo.

**Berhasil kalau:** dengan satu perintah website terbuka tanpa internet, sampel bisa diprediksi dan dijelaskan, dan semua angka sama dengan hasil penelitian.

**Tidak termasuk:** deploy, melatih ulang model, menangkap paket jaringan secara langsung, login, ganti-ganti model, tampilan ponsel.

**Harus dihindari:**
- Akurasi 98% ditonjolkan tanpa macro-F1 (metrik utama), karena menyesatkan pada data yang sebagian besar Benign.
- Angka dari dua model berbeda tampil tanpa keterangan model.
- Angka karangan atau angka contoh dari mockup ikut tampil.

## 2. Pilihan cara membangun

| Pilihan | Kelebihan | Kekurangan |
|---|---|---|
| Streamlit | Paling sedikit kode | Tampilan sulit dibuat seperti referensi |
| **React + FastAPI (dipilih)** | Tampilan bebas | Kode lebih banyak, dua bahasa |
| Website statis | Paling sederhana dijalankan | Prediksi dan upload CSV sulit |

Dipilih React karena tampilan yang bagus diutamakan.

## 3. Tampilan

Mengacu pada gambar referensi (halaman depan "PitchBot"), disesuaikan:

- Latar abu muda `#F7F7F7`, kartu putih, sudut membulat 12 sampai 18 px.
- Gradasi lembut kuning muda, peach, dan biru muda di bagian atas halaman demo.
- Tombol utama hitam. Biru `#1668E3` untuk pilihan aktif. Merah untuk hasil salah, hijau untuk benar, kuning untuk peringatan.
- Font **Geist**, disimpan di dalam proyek supaya jalan tanpa internet.
- Bilah ikon di samping panel demo, navigasi tiga halaman di atas.
- Logo, nama, dan foto dari referensi tidak ditiru.
- Gerak seperlunya, dan dimatikan kalau sistem meminta *reduced motion*.

## 4. Isi halaman

### 4.1 Demo prediksi

Judul "Kenali serangan jaringan, pahami alasannya.", lalu panel dengan empat cara mengambil sampel:

| Cara | Perilaku |
|---|---|
| Per kelas | Satu baris acak dari kelas yang dipilih |
| Acak | Satu baris acak dari seluruh data uji (210.765 baris, 93% Benign) |
| Salah diprediksi | Satu baris acak yang ditebak salah oleh model demo |
| Upload CSV | Wajib memuat 47 kolom fitur. Kolom lain diabaikan. `Attack` opsional |

Hasil yang tampil:
1. Label asli, prediksi, dan tanda benar atau salah. Tanpa `Attack`, hanya prediksi.
2. Probabilitas 10 kelas.
3. "Kenapa model memprediksi ini?"
   - SHAP untuk kelas yang diprediksi, dihitung XGBoost sendiri (`pred_contribs`). Kolom one-hot dijumlahkan menjadi 47 fitur asli. Tampil 8 teratas beserta nilai mentahnya.
   - Label 10 tetangga terdekat dari 268.424 data latih (jarak Euclidean pada data hasil preprocessing). Diberi catatan bahwa Benign di data latih sudah dikurangi.
   - Catatan otomatis: **model ragu** kalau probabilitas teratas di bawah 60%. **Label ambigu** kalau ada baris dengan 47 fitur yang sama persis tetapi labelnya berbeda, disertai daftar labelnya.

Upload CSV: maksimal 5 MB dan 1.000 baris. Hasilnya tabel, klik satu baris untuk melihat penjelasannya. Kalau kolom kurang, tampilkan nama kolom yang hilang.

Model: XGBoost TPE (macro-F1 uji 0,6366). Keterangannya selalu terlihat, beserta penjelasan bahwa kelas serangan memang lebih sering salah.

### 4.2 Hasil penelitian

| Bagian | Sumber (`results/`) |
|---|---|
| Ringkasan model terbaik: Extra Trees GridSearch | `06_hasil_uji.csv` |
| Tabel 11 metode (validasi dan uji), bisa diurutkan | `03_hasil_tahap3_validasi.csv`, `03b_hasil_gcn.csv`, `06_hasil_uji.csv` |
| Bawaan vs GridSearch vs TPE | `05_ringkasan_tuning.csv`, `06_hasil_uji.csv` |
| CV vs tanpa CV | `05c_ringkasan_cv_vs_tanpa_cv.csv` |
| Confusion matrix model terbaik | dihitung dari `06_prediksi_uji.npz` |

Catatan: `06_confusion_matrix_5_model.npz` tidak memuat Extra Trees GridSearch, jadi matriksnya dihitung dari file prediksi.

### 4.3 Analisis model

| Bagian | Sumber |
|---|---|
| F1 per kelas | `results/06_per_kelas_uji.csv` |
| Kelas yang sering tertukar | `results/07_pasangan_tertukar.csv` |
| Label ambigu | `results/00_pasangan_ambigu.csv`, `results/07_kesalahan_label_ambigu.csv` |
| Jalan pintas TTL dan IP | `paper/script/data/min_ttl_per_kelas.csv`, `subnet_asal_per_kelas.csv` |
| SHAP global | `results/08_shap_kepentingan_per_kelas.csv` |

SHAP global berasal dari **Random Forest GridSearch**, bukan model demo. Harus tertulis jelas di judul grafiknya.

Setiap bagian punya dua atau tiga kalimat kesimpulan yang mengikuti isi paper.

## 5. Susunan sistem

```
React (Vite)  ──►  FastAPI  ──►  models/, data/split/uji.parquet, results/
```

```
app/
  backend/
    main.py            endpoint dan penyaji hasil build
    inti.py            muat model, prediksi, SHAP, tetangga
    siapkan_data.py    dijalankan sekali: tanda label ambigu
    data/              hasil siapkan_data.py (kecil, ikut repo)
    requirements.txt
  frontend/
    src/               tiga halaman dan komponennya
    dist/              hasil build, ikut repo
```

- Website hanya membaca `models/`, `data/`, `results/`, dan `paper/`. Tidak ada yang diubah.
- Server hanya menerima akses dari laptop sendiri (`127.0.0.1`).
- File upload diproses di memori, tidak disimpan.
- `.venv/` dan `node_modules/` ditambahkan ke `.gitignore`.
- Teman yang menjalankan hasil build cukup memasang Python, tanpa Node.

## 6. Batasan teknis

- Versi library mengikuti `requirements.txt` proyek (scikit-learn 1.8.0, XGBoost 3.0.0). Di laptop saat ini terpasang XGBoost 2.1.3 dengan Python 3.11, jadi dipakai environment terpisah. Kecocokan versi di 3.11 belum diuji.
- File model `.joblib` hanya dimuat dari folder proyek, tidak pernah dari upload.
- Tanda label ambigu dihitung dari CSV mentah (551 MB). Baris `uji.parquet` mengikuti urutan nomor baris CSV pada `indeks_split.npz`.
- Pencarian tetangga dengan NumPy (sekitar 0,1 detik). Fungsi bawaan scikit-learn butuh sekitar 5 detik pada percobaan pertama.

## 7. Cara memastikan benar

- 100 sampel uji (10 per kelas, seed 42) harus benar 68, sama dengan Tahap 9.
- Prediksi seluruh data uji sama dengan kolom XGBoost TPE di `06_prediksi_uji.npz`.
- Jumlah kontribusi SHAP ditambah bias sama dengan skor mentah model.
- Angka di halaman hasil dan analisis dicocokkan dengan file CSV dan paper.
- Ketiga halaman dicek di browser, termasuk upload CSV yang salah format, dengan internet dimatikan.

## 8. Diserahkan ke pembuat

Pustaka grafik, bentuk endpoint, susunan komponen, dan detail animasi. Bahasa frontend JavaScript biasa supaya lebih mudah dijelaskan anggota kelompok.

## 9. Usulan saya yang perlu kamu cek

- Tombol "Salah diprediksi".
- Ambang "model ragu" (60%).
- Batas upload 5 MB dan 1.000 baris.
- JavaScript, bukan TypeScript.
- Hanya untuk layar laptop dan proyektor.
