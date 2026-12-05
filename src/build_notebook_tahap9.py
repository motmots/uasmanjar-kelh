from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 9 NF-UNSW-NB15-v3.ipynb"

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
**KELOMPOK** : H
**KELAS** : Manajemen Jaringan SD-A1
""")

md("""
**1. Import library dan spesifikasi mesin**

Tahap 9 mengukur waktu prediksi 100 data uji untuk 16 model yang sudah disimpan: 10 model Tahap 3 dan 6 model hasil tuning Tahap 5. Tidak ada model yang dilatih ulang. Semua diukur di satu laptop yang sama dengan CPU, dan spesifikasi mesin serta versi library dicatat supaya hasilnya bisa dibandingkan.
""")

code(r'''
import gc
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import joblib
import lightgbm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
import xgboost
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")

nama_cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
mesin = pd.Series({"CPU": nama_cpu, "core logis": os.cpu_count(), "core fisik": psutil.cpu_count(logical=False),
                   "RAM total (GB)": round(psutil.virtual_memory().total / 1e9, 1), "RAM bebas saat mulai (GB)": round(psutil.virtual_memory().available / 1e9, 1),
                   "sistem operasi": platform.platform(), "Python": platform.python_version(), "scikit-learn": sklearn.__version__,
                   "XGBoost": xgboost.__version__, "LightGBM": lightgbm.__version__, "PyTorch": torch.__version__, "GPU dipakai": "tidak"})
mesin.to_csv(RESULT_DIR / "09_info_mesin.csv", header=["nilai"], index_label="item")
display(mesin.to_frame("nilai"))
''')

md("""
**2. Seratus data uji**

Diambil 10 baris per kelas dari data uji (`random_state = 42`). Kalau diambil acak biasa, sekitar 93 baris akan berisi Benign karena 94% data uji adalah Benign. Pengukuran dimulai dari data mentah, jadi waktunya mencakup langkah yang sama seperti Tahap 2: mengganti nilai tak hingga menjadi kosong, preprocessing (pengisian nilai kosong, one-hot, log, dan standardisasi), lalu prediksi. Skor dari 100 data ini tidak dipakai sebagai skor model karena terlalu sedikit; skor model diambil dari Tahap 6.
""")

code(r'''
info = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")
PRE, FITUR, KELAS = info["preprocessor"], info["fitur_input"], info["kelas"]
uji = pd.read_parquet(DATA_DIR / "uji.parquet")
rng = np.random.default_rng(SEED)
idx = np.concatenate([rng.choice(np.where(uji["Attack"].values == k)[0], size=10, replace=False) for k in KELAS])
mentah = uji.iloc[idx][FITUR].reset_index(drop=True)
y100 = uji.iloc[idx]["Attack"].map({k: i for i, k in enumerate(KELAS)}).values
del uji
gc.collect()
print("Data mentah:", mentah.shape)
display(pd.Series(y100).map(dict(enumerate(KELAS))).value_counts().to_frame("jumlah").T)


def siapkan(df):
    return PRE.transform(df.replace([np.inf, -np.inf], np.nan)).astype("float32")


print("Hasil preprocessing:", siapkan(mentah).shape)
''')

md("""
**3. Cara mengukur**

- Setiap model dimuat dari file, dan lama memuat serta ukuran filenya dicatat terpisah.
- Prediksi dijalankan sekali sebagai pemanasan, lalu diulang 100 kali. Waktu tiap ulangan diukur dengan `time.perf_counter`.
- Angka utama adalah waktu tercepat (min). Dokumentasi Python untuk `timeit.Timer.repeat` menyebut nilai terendah sebagai batas bawah kecepatan mesin, sedangkan nilai yang lebih tinggi biasanya disebabkan proses lain yang mengganggu. Median dan persentil 95 tetap dilaporkan sebagai gambaran sebaran, karena dokumentasi yang sama menyarankan melihat seluruh hasil.
- Diukur dua kali. Versi utama memakai **1 thread** untuk semua model (`n_jobs = 1`, `torch.set_num_threads(1)`, dan `threadpool_limits(1)` untuk pustaka aljabar linear), supaya perbandingannya adil. Versi kedua memakai **semua core** seperti saat model disimpan. Uji awal di laptop ini menunjukkan pengaturan thread mengubah urutan kecepatan: Random Forest lebih cepat dengan 1 thread, sedangkan XGBoost lebih cepat dengan semua core.
""")

code(r'''
DAFTAR = [
    ("Logistic Regression", "Tahap 3 (bawaan)", ["tahap3/01_logistic_regression.joblib"]),
    ("kNN", "Tahap 3 (bawaan)", ["tahap3/02_knn.joblib"]),
    ("Decision Tree", "Tahap 3 (bawaan)", ["tahap3/03_decision_tree.joblib"]),
    ("Random Forest", "Tahap 3 (bawaan)", ["tahap3/04_random_forest.joblib"]),
    ("Extra Trees", "Tahap 3 (bawaan)", ["tahap3/05_extra_trees.joblib"]),
    ("XGBoost", "Tahap 3 (bawaan)", ["tahap3/06_xgboost.joblib"]),
    ("LightGBM", "Tahap 3 (bawaan)", ["tahap3/07_lightgbm.joblib"]),
    ("MLP", "Tahap 3 (bawaan)", ["tahap3/08_mlp_torchscript.pt"]),
    ("CNN-LSTM", "Tahap 3 (bawaan)", ["tahap3/09_cnn_lstm_torchscript.pt"]),
    ("Autoencoder + XGBoost", "Tahap 3 (bawaan)", ["tahap3/10_autoencoder_xgboost_encoder_torchscript.pt", "tahap3/10_autoencoder_xgboost_xgb.joblib"]),
    ("Random Forest", "GridSearch", ["tahap5/01_random_forest_gridsearch.joblib"]),
    ("Random Forest", "TPE", ["tahap5/02_random_forest_tpe.joblib"]),
    ("Extra Trees", "GridSearch", ["tahap5/03_extra_trees_gridsearch.joblib"]),
    ("Extra Trees", "TPE", ["tahap5/04_extra_trees_tpe.joblib"]),
    ("XGBoost", "GridSearch", ["tahap5/05_xgboost_gridsearch.joblib"]),
    ("XGBoost", "TPE", ["tahap5/06_xgboost_tpe.joblib"]),
]


def muat(berkas):
    if berkas[0].endswith("_torchscript.pt") and len(berkas) == 1:
        return {"jenis": "torch", "model": torch.jit.load(str(MODEL_DIR / berkas[0])).eval()}
    if len(berkas) == 2:
        return {"jenis": "ae", "encoder": torch.jit.load(str(MODEL_DIR / berkas[0])).eval(), "model": joblib.load(MODEL_DIR / berkas[1])["xgboost"]}
    isi = joblib.load(MODEL_DIR / berkas[0])
    return {"jenis": "sklearn", "model": isi["model"] if isinstance(isi, dict) else isi}


def atur_thread(m, n):
    torch.set_num_threads(n)
    if hasattr(m["model"], "get_params") and "n_jobs" in m["model"].get_params():
        m["model"].set_params(n_jobs=n if n == 1 else -1)


def prediksi(m, df):
    X = siapkan(df)
    if m["jenis"] == "torch":
        with torch.no_grad():
            return m["model"](torch.from_numpy(X)).numpy().argmax(1)
    if m["jenis"] == "ae":
        with torch.no_grad():
            z = m["encoder"](torch.from_numpy(X)).numpy()
        return m["model"].predict(z)
    return np.asarray(m["model"].predict(X)).ravel()


def ukur(m, ulang=100):
    prediksi(m, mentah)
    waktu = np.empty(ulang)
    for i in range(ulang):
        t = time.perf_counter()
        prediksi(m, mentah)
        waktu[i] = time.perf_counter() - t
    return 1000 * waktu
''')

md("""
**4. Pengukuran**

Hasil tiap model dicetak begitu selesai. Kolom `benar_dari_100` hanya untuk memastikan alur preprocessing dan prediksi berjalan benar, bukan skor model.
""")

code(r'''
baris = []
for model, versi, berkas in DAFTAR:
    gc.collect()
    t = time.perf_counter()
    m = muat(berkas)
    detik_muat = time.perf_counter() - t
    ukuran = sum((MODEL_DIR / b).stat().st_size for b in berkas) / 1e6
    hasil = {"model": model, "versi": versi, "ukuran_file_MB": round(ukuran, 2), "detik_muat": round(detik_muat, 2)}
    for label, n in [("1_thread", 1), ("semua_core", os.cpu_count())]:
        atur_thread(m, n)
        if n == 1:
            with threadpool_limits(limits=1):
                w = ukur(m)
                benar = int((prediksi(m, mentah) == y100).sum())
        else:
            w = ukur(m)
        hasil.update({f"min_ms_{label}": w.min(), f"median_ms_{label}": np.median(w), f"p95_ms_{label}": np.percentile(w, 95)})
    hasil["benar_dari_100"] = benar
    baris.append(hasil)
    print(f"{model:22s} {versi:17s} | 1 thread min {hasil['min_ms_1_thread']:8.1f} ms | semua core min {hasil['min_ms_semua_core']:8.1f} ms | muat {detik_muat:5.1f} dtk | benar {benar}/100", flush=True)
    del m
torch.set_num_threads(os.cpu_count())
waktu = pd.DataFrame(baris)
''')

md("""
**5. Tabel dan grafik**

Waktu prediksi disandingkan dengan macro-F1 data uji dari Tahap 6. Karena enam model hasil tuning tidak bisa dibedakan skornya di Tahap 6, grafik ini menunjukkan biaya masing-masing model untuk skor yang setara.
""")

code(r'''
uji6 = pd.read_csv(RESULT_DIR / "06_hasil_uji.csv")[["model", "versi", "macro_F1"]].rename(columns={"macro_F1": "macro_F1_uji"})
waktu = waktu.merge(uji6, on=["model", "versi"], how="left")
waktu = waktu.sort_values("min_ms_1_thread").reset_index(drop=True)
waktu.to_csv(RESULT_DIR / "09_waktu_prediksi.csv", index=False)
display(waktu[["model", "versi", "macro_F1_uji", "min_ms_1_thread", "median_ms_1_thread", "p95_ms_1_thread",
               "min_ms_semua_core", "median_ms_semua_core", "ukuran_file_MB", "detik_muat", "benar_dari_100"]].round(3))

fig, ax = plt.subplots(figsize=(11, 6.5))
for _, r in waktu.iterrows():
    tuning = r["versi"] != "Tahap 3 (bawaan)"
    ax.scatter(r["min_ms_1_thread"], 100 * r["macro_F1_uji"], s=40 + 2 * np.sqrt(r["ukuran_file_MB"]) * 10,
               color=(0.757, 0.016, 0.016) if tuning else (0.357, 0.420, 0.498), alpha=0.8, edgecolor="white")
    ax.annotate(f"{r['model']} | {r['versi'].replace('Tahap 3 (bawaan)', 'bawaan')}\n{r['min_ms_1_thread']:.1f} ms; {100 * r['macro_F1_uji']:.2f}".replace(".", ","),
                (r["min_ms_1_thread"], 100 * r["macro_F1_uji"]), xytext=(6, 2), textcoords="offset points", fontsize=7)
ax.set_xscale("log")
ax.set_xlabel("Waktu prediksi 100 data, termasuk preprocessing (ms, min dari 100 ulangan, 1 thread, skala log)")
ax.set_ylabel("Macro-F1 data uji (%)")
ax.set_title("Macro-F1 uji vs waktu prediksi (merah = hasil tuning, ukuran titik = ukuran file)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "09_macro_f1_vs_waktu.png", dpi=150)
plt.show()
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
