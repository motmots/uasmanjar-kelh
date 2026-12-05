from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 6 NF-UNSW-NB15-v3.ipynb"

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
**1. Import library dan data uji**

Data uji dipakai pertama kali di tahap ini. Semua keputusan (pemilihan 3 model terbaik, nilai hyperparameter, konfigurasi terbaik) sudah diambil dari data validasi di Tahap 3 sampai 5, jadi skor di sini tidak ikut memilih apa pun.
""")

code(r'''
import gc
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
torch.set_num_threads(4)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")

data = np.load(DATA_DIR / "siap_model.npz")
X_uji, y_uji = data["X_uji"].astype(np.float32), data["y_uji"]
del data
KELAS = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")["kelas"]
K = len(KELAS)
I_BENIGN = KELAS.index("Benign")
print("Data uji:", X_uji.shape)
display(pd.Series(np.bincount(y_uji, minlength=K), index=KELAS, name="jumlah baris uji").to_frame().T)
''')

md("""
**2. Prediksi 16 model di data uji**

Model dimuat satu per satu dari `models/`, dipakai untuk memprediksi seluruh data uji, lalu dibuang dari memori. Yang dinilai adalah 10 model awal dari Tahap 3 dan 6 model hasil tuning dari Tahap 5 (GridSearch dan TPE untuk RF, ET, dan XGBoost). Neural network dimuat dari berkas TorchScript, dan kelas prediksinya adalah keluaran terbesar. Lama prediksi di sini hanya gambaran kasar untuk seluruh data uji; pengukuran waktu yang rapi ada di Tahap 9.
""")

code(r'''
def keluaran_torch(model, X, batch=8192):
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch]))) for i in range(0, len(X), batch)]).numpy()


def muat_dan_prediksi(berkas):
    t = time.perf_counter()
    if berkas.endswith("_torchscript.pt"):
        m = torch.jit.load(str(MODEL_DIR / berkas)).eval()
        pred = keluaran_torch(m, X_uji).argmax(1)
    elif berkas == "tahap3/10_autoencoder_xgboost_xgb.joblib":
        enc = torch.jit.load(str(MODEL_DIR / "tahap3" / "10_autoencoder_xgboost_encoder_torchscript.pt")).eval()
        m = joblib.load(MODEL_DIR / berkas)["xgboost"]
        pred = m.predict(keluaran_torch(enc, X_uji))
    else:
        isi = joblib.load(MODEL_DIR / berkas)
        m = isi["model"] if isinstance(isi, dict) else isi
        pred = m.predict(X_uji)
    detik = time.perf_counter() - t
    del m
    gc.collect()
    return np.asarray(pred).ravel().astype(np.int64), detik


DAFTAR = [
    ("Logistic Regression", "Tahap 3 (bawaan)", "Dasar", "tahap3/01_logistic_regression.joblib"),
    ("kNN", "Tahap 3 (bawaan)", "Dasar", "tahap3/02_knn.joblib"),
    ("Decision Tree", "Tahap 3 (bawaan)", "Dasar", "tahap3/03_decision_tree.joblib"),
    ("Random Forest", "Tahap 3 (bawaan)", "Ensemble", "tahap3/04_random_forest.joblib"),
    ("Extra Trees", "Tahap 3 (bawaan)", "Ensemble", "tahap3/05_extra_trees.joblib"),
    ("XGBoost", "Tahap 3 (bawaan)", "Ensemble", "tahap3/06_xgboost.joblib"),
    ("LightGBM", "Tahap 3 (bawaan)", "Ensemble", "tahap3/07_lightgbm.joblib"),
    ("MLP", "Tahap 3 (bawaan)", "Neural network", "tahap3/08_mlp_torchscript.pt"),
    ("CNN-LSTM", "Tahap 3 (bawaan)", "Hybrid", "tahap3/09_cnn_lstm_torchscript.pt"),
    ("Autoencoder + XGBoost", "Tahap 3 (bawaan)", "Hybrid", "tahap3/10_autoencoder_xgboost_xgb.joblib"),
    ("Random Forest", "GridSearch", "Ensemble", "tahap5/01_random_forest_gridsearch.joblib"),
    ("Random Forest", "TPE", "Ensemble", "tahap5/02_random_forest_tpe.joblib"),
    ("Extra Trees", "GridSearch", "Ensemble", "tahap5/03_extra_trees_gridsearch.joblib"),
    ("Extra Trees", "TPE", "Ensemble", "tahap5/04_extra_trees_tpe.joblib"),
    ("XGBoost", "GridSearch", "Ensemble", "tahap5/05_xgboost_gridsearch.joblib"),
    ("XGBoost", "TPE", "Ensemble", "tahap5/06_xgboost_tpe.joblib"),
]

prediksi = {}
detik_prediksi = {}
for model, versi, kelompok, berkas in DAFTAR:
    nama = f"{model} | {versi}"
    prediksi[nama], detik_prediksi[nama] = muat_dan_prediksi(berkas)
    print(f"{nama:42s} macro-F1 uji {f1_score(y_uji, prediksi[nama], average='macro', labels=range(K)):.4f} | prediksi {detik_prediksi[nama]:.1f} dtk", flush=True)

np.savez_compressed(RESULT_DIR / "06_prediksi_uji.npz", y_uji=y_uji, nama=np.array(list(prediksi)), **{f"p{i:02d}": p for i, p in enumerate(prediksi.values())})
''')

md("""
**3. Tabel hasil di data uji**

Metrik utama adalah macro-F1. Akurasi dan weighted-F1 ditampilkan sebagai pembanding dengan penelitian lain, dan false alarm rate (FAR) adalah porsi trafik Benign yang dianggap serangan. Skor validasi ditaruh di sebelahnya. Selisih uji dikurangi validasi menunjukkan apakah skor validasi terbaik terlalu optimis, karena konfigurasi yang dipilih dengan data validasi cenderung punya skor validasi yang bias ke atas (Cawley & Talbot, 2010).
""")

code(r'''
val_t3 = pd.read_csv(RESULT_DIR / "03_hasil_tahap3_validasi.csv").set_index("model")["macro_F1"]
val_t5 = pd.read_csv(RESULT_DIR / "05_model_tersimpan.csv").set_index("berkas")["macro_F1_tercatat"]

baris = []
per_kelas = []
for (model, versi, kelompok, berkas), (nama, pred) in zip(DAFTAR, prediksi.items()):
    p, r, f, n = precision_recall_fscore_support(y_uji, pred, labels=range(K), zero_division=0)
    benign = y_uji == I_BENIGN
    skor_val = val_t3[model] if versi.startswith("Tahap 3") else val_t5[berkas.split("/")[1]]
    baris.append({"model": model, "versi": versi, "kelompok": kelompok,
                  "macro_F1": f.mean(), "macro_precision": p.mean(), "macro_recall": r.mean(),
                  "akurasi": accuracy_score(y_uji, pred), "weighted_F1": f1_score(y_uji, pred, average="weighted"),
                  "FAR": float((pred[benign] != I_BENIGN).mean()),
                  "macro_F1_validasi": skor_val, "selisih_uji_min_validasi": f.mean() - skor_val,
                  "detik_prediksi_uji": round(detik_prediksi[nama], 1)})
    for i, k in enumerate(KELAS):
        per_kelas.append({"model": model, "versi": versi, "kelas": k, "precision": p[i], "recall": r[i], "F1": f[i],
                          "jumlah_baris": int(n[i]), "benar": int(((pred == i) & (y_uji == i)).sum()), "salah": int(((pred != i) & (y_uji == i)).sum())})

hasil_uji = pd.DataFrame(baris).sort_values("macro_F1", ascending=False).reset_index(drop=True)
hasil_uji.index = hasil_uji.index + 1
hasil_uji.to_csv(RESULT_DIR / "06_hasil_uji.csv", index_label="peringkat")
per_kelas = pd.DataFrame(per_kelas)
per_kelas.to_csv(RESULT_DIR / "06_per_kelas_uji.csv", index=False)
display(hasil_uji.round(4))
''')

code(r'''
tabel_f1 = per_kelas.assign(nama=per_kelas["model"] + " | " + per_kelas["versi"]).pivot(index="nama", columns="kelas", values="F1")[KELAS]
tabel_f1 = tabel_f1.loc[(hasil_uji["model"] + " | " + hasil_uji["versi"]).tolist()]
display(tabel_f1.round(3))

fig, ax = plt.subplots(figsize=(12, 7))
im = ax.imshow(tabel_f1.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(K), KELAS, rotation=35, ha="right")
ax.set_yticks(range(len(tabel_f1)), tabel_f1.index)
for i in range(tabel_f1.shape[0]):
    for j in range(K):
        v = tabel_f1.values[i, j]
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
ax.set_title("F1 per kelas di data uji (urut dari macro-F1 tertinggi)")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()
fig.savefig(RESULT_DIR / "06_f1_per_kelas_uji.png", dpi=150)
plt.show()
''')

code(r'''
fig, ax = plt.subplots(figsize=(10, 7))
urut = hasil_uji.iloc[::-1]
label = urut["model"] + " | " + urut["versi"]
y = np.arange(len(urut))
warna = [(0.757, 0.016, 0.016) if v != "Tahap 3 (bawaan)" else (0.357, 0.420, 0.498) for v in urut["versi"]]
ax.barh(y + 0.2, 100 * urut["macro_F1"], height=0.4, color=warna, label="uji")
ax.barh(y - 0.2, 100 * urut["macro_F1_validasi"], height=0.4, color=(0.8, 0.8, 0.8), label="validasi")
for yi, (u, v) in enumerate(zip(100 * urut["macro_F1"], 100 * urut["macro_F1_validasi"])):
    ax.text(u + 0.3, yi + 0.2, f"{u:.2f}".replace(".", ","), va="center", fontsize=7)
    ax.text(v + 0.3, yi - 0.2, f"{v:.2f}".replace(".", ","), va="center", fontsize=7, color=(0.4, 0.4, 0.4))
ax.set_yticks(y, label)
ax.set_xlabel("Macro-F1 (%)")
ax.set_xlim(0, 75)
ax.set_title("Macro-F1 di data uji dan validasi (merah = hasil tuning)")
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "06_macro_f1_uji.png", dpi=150)
plt.show()
''')

md("""
**4. Seberapa yakin perbedaan antar model**

Selisih macro-F1 antar model di data uji bisa saja hanya kebetulan dari baris yang terambil, terutama karena kelas kecil seperti Worms hanya punya sekitar 22 baris. Karena semua model menebak baris uji yang sama, dipakai paired bootstrap (Berg-Kirkpatrick et al., 2012, Bagian 2.2): baris uji diambil ulang dengan pengembalian sebanyak 10.000 kali, dan setiap kali macro-F1 semua model dihitung dari baris yang sama. Metode ini bisa dipakai untuk metrik yang bukan rata-rata per baris seperti F1, dan cukup mencatat jumlah benar, jumlah tebakan, dan jumlah sebenarnya per kelas di tiap sampel.

- Selisih terhadap model dengan macro-F1 uji tertinggi diringkas menjadi interval 95% (persentil 2,5 dan 97,5).
- p-value mengikuti Gambar 1 di Berg-Kirkpatrick et al. (2012): porsi sampel bootstrap dengan keunggulan model terbaik lebih dari 2 kali keunggulannya di data uji asli. Karena ada 15 perbandingan, p-value dikoreksi dengan Holm.
- Bootstrap ini hanya menangkap variasi data uji, bukan variasi dari data latih atau seed.
""")

code(r'''
B = 10000
rng = np.random.default_rng(SEED)
nama_model = (hasil_uji["model"] + " | " + hasil_uji["versi"]).tolist()
kode = {n: y_uji * K + prediksi[n] for n in nama_model}


def macro_f1_dari_bobot(c, w):
    cm = np.bincount(c, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    penyebut = cm.sum(0) + cm.sum(1)
    return np.mean(np.divide(2 * tp, penyebut, out=np.zeros(K), where=penyebut > 0))


boot = np.zeros((B, len(nama_model)))
for b in range(B):
    w = np.bincount(rng.integers(0, len(y_uji), len(y_uji)), minlength=len(y_uji)).astype(float)
    boot[b] = [macro_f1_dari_bobot(kode[n], w) for n in nama_model]

terbaik = nama_model[0]
selisih = boot - boot[:, [0]]
banding = pd.DataFrame({"model": nama_model,
                        "macro_F1_uji": hasil_uji["macro_F1"].to_numpy(),
                        "selisih_dari_terbaik": hasil_uji["macro_F1"].to_numpy() - hasil_uji["macro_F1"].iloc[0],
                        "ci95_bawah": np.percentile(selisih, 2.5, axis=0),
                        "ci95_atas": np.percentile(selisih, 97.5, axis=0),
                        "persen_resample_lebih_baik_dari_terbaik": 100 * (selisih > 0).mean(0),
                        "sd_bootstrap_macro_F1": boot.std(0)})
unggul_asli = hasil_uji["macro_F1"].iloc[0] - hasil_uji["macro_F1"].to_numpy()
unggul_boot = boot[:, [0]] - boot
banding["p_value"] = np.where(unggul_asli > 0, (unggul_boot > 2 * unggul_asli).mean(0), np.nan)
urut = banding["p_value"].iloc[1:].sort_values().index
holm = np.maximum.accumulate([(len(urut) - i) * banding.loc[j, "p_value"] for i, j in enumerate(urut)])
banding.loc[urut, "p_holm"] = np.minimum(holm, 1)
banding["bisa_dibedakan"] = np.where(banding["p_holm"] < 0.05, "ya, lebih rendah", "belum")
banding.loc[0, "bisa_dibedakan"] = "model terbaik"
banding.to_csv(RESULT_DIR / "06_bootstrap_selisih.csv", index=False)
print("Model dengan macro-F1 uji tertinggi:", terbaik)
display(banding.round(4))
''')

md("""
**5. Confusion matrix lima model untuk Tahap 7**

Lima model yang dianalisis di Tahap 7 ditetapkan sebelum melihat data uji: konfigurasi dengan macro-F1 validasi tertinggi untuk RF, ET, dan XGBoost, ditambah dua model hybrid versi Tahap 3. Setiap baris dinormalkan menjadi persen dari kelas sebenarnya, dan angka di dalam kotak adalah jumlah baris supaya kesalahan di kelas kecil tetap terlihat.
""")

code(r'''
ringkas = pd.read_csv(RESULT_DIR / "05_ringkasan_tuning.csv")
ringkas = ringkas[ringkas["versi"] != "Sebelum tuning (nilai bawaan)"]
pilih = [f"{m} | {ringkas[ringkas['model'] == m].sort_values('macro_F1').iloc[-1]['metode']}" for m in ["Random Forest", "Extra Trees", "XGBoost"]]
pilih += ["CNN-LSTM | Tahap 3 (bawaan)", "Autoencoder + XGBoost | Tahap 3 (bawaan)"]
print("Lima model Tahap 7:", pilih)

cm_semua = {}
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, nama in zip(axes.ravel(), pilih):
    cm = confusion_matrix(y_uji, prediksi[nama], labels=range(K))
    cm_semua[nama] = cm
    persen = cm / cm.sum(1, keepdims=True)
    ax.imshow(persen, cmap="Reds", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6, color="white" if persen[i, j] > 0.6 else "black")
    ax.set_xticks(range(K), KELAS, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(K), KELAS, fontsize=7)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(f"{nama}\nmacro-F1 uji {f1_score(y_uji, prediksi[nama], average='macro', labels=range(K)):.2f}".replace(".", ","), fontsize=9)
axes.ravel()[-1].axis("off")
fig.tight_layout()
fig.savefig(RESULT_DIR / "06_confusion_matrix_5_model.png", dpi=150)
plt.show()

np.savez_compressed(RESULT_DIR / "06_confusion_matrix_5_model.npz", nama=np.array(pilih), kelas=np.array(KELAS), **{f"cm{i}": cm_semua[n] for i, n in enumerate(pilih)})
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
