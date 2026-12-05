# Paper UAS Kelompok H: alur editing

Paper: *Klasifikasi Multikelas Serangan Jaringan pada NF-UNSW-NB15-v3: Perbandingan Metode Ensemble, Hybrid, dan Graph-Based dengan Tuning GridSearch dan TPE*.

## Aturan utama

**Jangan pernah mengedit file di `output/`.** Keduanya hasil generate. Semua perubahan dilakukan di `script/`, lalu jalankan:

```
cd paper/script
python build.py
```

Opsi: `--tanpa-gambar` (pakai PNG yang sudah ada, lebih cepat) dan `--tanpa-pdf` (hanya DOCX).

## Cara regenerate

1. `pip install -r script/requirements.txt`
2. Microsoft Word harus terpasang. PDF dibuat dari DOCX oleh Word lewat `docx2pdf`, jadi isi dan tata letak PDF sama persis dengan DOCX. Alternatif kalau tidak ada Word: `soffice --headless --convert-to pdf output/<nama>.docx` (LibreOffice), tetapi font Calibri harus terpasang supaya layout tidak bergeser.
3. `build.py` menjalankan: `figures.py` (13 gambar + cek tumpang tindih teks) → `checks.py` → isi template DOCX → konversi ke PDF → render tiap halaman PDF ke PNG di `%TEMP%/great_paper_render/` untuk dicek visual.
4. `prep_data.py` hanya perlu dijalankan ulang kalau hasil eksperimen di `results/` berubah. Script ini merangkum `results/` dan CSV mentah (`data/NF-UNSW-NB15-v3.csv`) ke `script/data/`. Build biasa tidak butuh CSV mentah.

## Peta file

| Mau mengubah | File | Bagian |
|---|---|---|
| Judul, penulis, abstrak, kata kunci | `script/content.py` | `JUDUL`, `PENULIS`, `ABSTRAK`, `KATA_KUNCI` |
| Teks bab | `script/content.py` | daftar `ISI`, berurutan per bab (`("h1", "Introduction")`, dst.) |
| Isi tabel | `script/content.py` | `tabel_komposisi`, `tabel_perbandingan`, `tabel_cv` (dibaca dari CSV); tabel metode, ruang tuning, dan literatur ditulis langsung di blok `("tab", ...)` |
| Gambar | `script/figures.py` | satu fungsi per gambar, nama = nama file PNG (`fig01_alur_penelitian`, dst.) |
| Daftar pustaka | `script/references.py` + `script/data/referensi_meta.json` | `KUNCI` memetakan kunci sitasi ke DOI. Metadata diambil dari Crossref/DataCite |
| Cek otomatis | `script/checks.py` | em dash, sitasi tanpa referensi, referensi tidak dikutip, jumlah referensi, gambar/tabel tidak dirujuk |
| Template dosen | `script/template/template.docx` | salinan `Format UAS FP Paper (2).docx` |

Konvensi di `content.py`: `**tebal**`, `*miring*`, `` `kode` ``, `[@kunci]` untuk sitasi APA (`[@a; @b]` untuk banyak, `[-@kunci]` untuk tahun saja setelah nama penulis disebut di kalimat), dan `{fig:nama}` / `{tab:id}` untuk nomor gambar/tabel otomatis.

## Keputusan yang sudah diambil

- Bahasa Indonesia, formal akademik, sudah di-humanize (skill `ai-paraphrase`, tingkat Sedang), **tanpa em dash** (build gagal kalau ada).
- Alur mengikuti template dosen (gaya JISEBI): Abstract terstruktur, Introduction, Related Works, Methods (1. Material, 2. Methodology), Result, Discussion, Conclusion, References. Judul bab dan label abstrak tetap berbahasa Inggris sesuai template; isinya berbahasa Indonesia.
- Visual banyak: 13 gambar, semuanya digambar ulang dari data eksperimen dengan gaya yang sama dengan notebook EDA (Benign abu kebiruan, serangan/sorotan merah).
- Sitasi **APA 7** sesuai instruksi template: 58 referensi, 53 di antaranya terbit 2021 ke atas, dan hanya 5 yang lebih tua (sumber UNSW-NB15, XGBoost, Optuna, SHAP, dan metode paired bootstrap), sesuai batas maksimal 5 di template.
- Tabel "Comparison method" yang diwajibkan template adalah Tabel 5 (kolom No, Method, P, R, F1-Score, ditambah akurasi).

## Catatan teknis

- Template diisi langsung (`Document(template)`), jadi margin, ukuran kertas (Letter), font Calibri, garis abstrak, dan gaya abstrak JISEBI ikut persis. Paragraf template dipakai sebagai prototipe: paragraf 20 untuk judul bab, 28 untuk subbab (numbering otomatisnya dicabut dan diganti nomor manual supaya numbering di tiap bab mulai dari 1), 35 untuk caption, 22 untuk paragraf isi.
- Teks tabel memakai gaya "Table Grid" bawaan template (Times New Roman); ukuran 9 pt diset di `build.py`. Header tabel diulang di halaman berikutnya dan baris tidak dipecah.
- Gambar di dokumen selebar 12,5 sampai 16 cm (area teks 16,5 cm). Fig 1, 8, dan 9 sengaja diperkecil (15, 15, 12,5 cm) supaya tidak menyisakan ruang kosong besar di bawah halaman. Kalau teks di sekitarnya ditambah, cek lagi halaman 4, 12, dan 13.
- `figures.tumpang_tindih` memeriksa bounding box semua teks. Label miring yang sudutnya sama tidak dibandingkan karena kotak tegaknya selalu bertumpuk walaupun teksnya tidak.
- Precision dan recall GCN tidak tersimpan saat eksperimen (Tahap 3b), jadi di Tabel 5 diisi "-". Kalau notebook Tahap 3b dijalankan ulang dan menyimpan prediksi, kolom ini bisa dilengkapi.
- Macro-F1 pembanding Dai et al. (≈0,35) dan Sarhan et al. (≈0,65) dihitung sendiri dari tabel F1 per kelas di paper mereka; ini disebutkan di catatan Tabel 6.
- Akhiran APA a/b (Apruzzese et al., 2023a/b) diberikan otomatis oleh `references.siapkan_sufiks`.

## Checklist sebelum menyerahkan

- [ ] Ganti `PENULIS` di `content.py` dengan nama anggota asli (dosen tetap paling akhir).
- [ ] `python build.py` selesai tanpa "GAGAL".
- [ ] Lihat setiap PNG di `script/figures/`: tidak ada teks menimpa data atau terpotong.
- [ ] Lihat setiap halaman render di `%TEMP%/great_paper_render/`: tidak ada halaman kosong, caption tidak terpisah dari gambar/tabel, tidak ada judul bab di dasar halaman.
- [ ] Buka DOCX di Word: jumlah halaman sama dengan PDF (PDF dibuat oleh Word dari DOCX yang sama).
- [ ] Cek em dash (otomatis di `checks.py`).

## Sumber data

Semua angka berasal dari notebook eksperimen di `notebook/` dan hasilnya di `results/` (Tahap 0 sampai 9). Daftar pustaka lengkap ada di `script/references.py`; daftar anotasi per topik ada di `../referensi.md`.
