# Kelompok H – Klasifikasi Serangan Jaringan 10 Kelas pada NF-UNSW-NB15-v3

Final project mata kuliah Manajemen Jaringan (kelas SD-A1), dosen pengampu Dr. Maryamah.

Anggota:
1. ...
2. ...
3. ...

## Ringkasan

Klasifikasi 10 kelas (Benign + 9 jenis serangan) pada dataset NF-UNSW-NB15-v3 dengan 11 metode, termasuk metode hybrid (Autoencoder + XGBoost, CNN-LSTM) dan metode graph-based (GCN pada graf kNN). Tiga model terbaik (Random Forest, Extra Trees, XGBoost) di-tuning dengan GridSearch dan TPE (Optuna). GridSearch dengan 5-fold CV juga dibandingkan dengan GridSearch tanpa CV. Metrik utamanya macro-F1.

## Dataset

NF-UNSW-NB15-v3 diunduh dari situs dataset NIDS University of Queensland: https://staff.itee.uq.edu.au/marius/NIDS_datasets/

> Luay, M., Layeghy, S., Noorbin, N., Sarhan, M., Kulatilleke, G., Moustafa, N., & Portmann, M. (2026). Time Matters: Temporal NetFlow Features for ML-Based Network Intrusion Detection. *IEEE Access, 14*, 66899–66913. https://doi.org/10.1109/ACCESS.2026.3688204

File CSV mentah (551 MB) tidak disertakan karena ukurannya besar. Untuk menjalankan ulang dari awal, simpan file itu sebagai `data/NF-UNSW-NB15-v3.csv`.

## Isi folder

| Folder | Isi |
|---|---|
| `notebook/` | 8 notebook eksperimen, sudah dijalankan beserta outputnya |
| `results/` | Semua tabel (CSV) dan grafik (PNG) hasil eksperimen. Nomor di depan nama file menunjukkan tahapnya |
| `src/` | Script pembuat notebook (`build_notebook_*.py`), script Tahap 1 (`01_kenali_data.py`), dan `run_notebook.py` untuk menjalankan notebook |
| `models/` | Model yang ukurannya di bawah 50 MB, termasuk preprocessor |
| `data/split/` | `uji.parquet` (data uji mentah) dan `indeks_split.npz` (indeks pembagian data) |

## Urutan notebook

| Notebook | Isi |
|---|---|
| Tahap 0 | EDA: kualitas data, duplikat dan label ambigu, sebaran fitur, profil per kelas, TTL, protokol, IP dan waktu, korelasi, fitur IAT, pemisahan kelas (t-SNE, tetangga terdekat) |
| Tahap 1-3 | Kenali data, bersihkan dan bagi data (latih/validasi/uji), latih 10 metode dengan pengaturan bawaan |
| Tahap 3b | Metode graph-based: GCN pada graf kNN |
| Tahap 4-5 | Pilih 3 model terbaik, analisis hyperparameter dengan 5-fold CV, tuning GridSearch dan TPE |
| Tahap 5c | Perbandingan GridSearch dengan 5-fold CV dan tanpa CV |
| Tahap 6 | Evaluasi akhir 16 model di data uji, uji berpasangan bootstrap |
| Tahap 7 | Analisis kesalahan (pasangan kelas tertukar, label ambigu, kelas kecil, model hybrid) |
| Tahap 8 | Analisis hyperparameter dan fitur (ablation, SHAP, permutation importance) |
| Tahap 9 | Ukuran model dan waktu prediksi |

## Model untuk inferensi

Model yang disarankan untuk prototipe: `models/tahap5/06_xgboost_tpe.joblib` (XGBoost hasil tuning TPE). Skornya statistik seri dengan model terbaik di data uji, dan paling ringan di antara 6 model hasil tuning (13,68 MB). Data mentah harus diolah dulu dengan `models/tahap3/preprocessor.joblib`. Contoh pemakaiannya ada di notebook Tahap 9.

## Menjalankan

Semua notebook sudah berisi output, jadi bisa dibaca tanpa dijalankan ulang. Untuk menjalankan ulang (Python 3.13):

```
pip install -r requirements.txt
python src/run_notebook.py "notebook/Kelompok H - Tahap 1-3 NF-UNSW-NB15-v3.ipynb"
```

Jalankan notebook sesuai urutan di atas. Tahap 1-3 membutuhkan CSV mentah dan membuat ulang `data/split/` serta model Tahap 3. Tahap berikutnya memakai model yang dibuat tahap sebelumnya. Model Random Forest, Extra Trees, dan GCN yang lebih dari 50 MB tidak disertakan, tetapi akan terbentuk lagi saat notebook dijalankan ulang.
