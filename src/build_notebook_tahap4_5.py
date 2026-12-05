from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 4-5 NF-UNSW-NB15-v3.ipynb"

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
**KELOMPOK** : H
**KELAS** : Manajemen Jaringan SD-A1
""")

md("**1. Import library dan konfigurasi**")

code(r'''
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")

data = np.load(DATA_DIR / "siap_model.npz")
X_latih, y_latih = data["X_latih"], data["y_latih"]
info = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")
KELAS = info["kelas"]
N_FITUR = X_latih.shape[1]
print("Data latih:", X_latih.shape, "| jumlah kelas:", len(KELAS))
''')

md("""
**2. Tahap 4: Pilih 3 terbaik**

Model diurutkan berdasarkan macro-F1 di data validasi dari Tahap 3. Tiga teratas diambil. Kalau selisih peringkat 3 dan 4 kurang dari 0,005, dipilih yang lebih cepat dilatih.
""")

code(r'''
tahap3 = pd.read_csv(RESULT_DIR / "03_hasil_tahap3_validasi.csv")
display(tahap3[["peringkat", "model", "kelompok", "macro_F1", "akurasi", "detik_latih"]].round(4))

terpilih = tahap3.nsmallest(3, "peringkat")["model"].tolist()
selisih = float(tahap3.loc[tahap3["peringkat"] == 3, "macro_F1"].iloc[0] - tahap3.loc[tahap3["peringkat"] == 4, "macro_F1"].iloc[0])
print("Tiga terbaik:", terpilih)
print(f"Selisih peringkat 3 dan 4: {selisih:.4f} -> aturan selisih 0,005 {'berlaku' if selisih < 0.005 else 'tidak berlaku'}")
''')

md("""
**3. Analisis awal untuk menentukan calon nilai hyperparameter**

Sebelum tuning, setiap hyperparameter diubah satu per satu sementara yang lain tetap di nilai bawaan. Hasilnya menjadi dasar memilih calon nilai yang tidak punya angka langsung dari literatur.

Supaya data validasi tetap hanya dipakai untuk tuning dan data uji tetap bersih, analisis ini memakai potongan dari data latih: 90% untuk melatih dan 10% untuk menilai (stratified, `random_state = 42`). Skor setiap percobaan ditampilkan dan disimpan.

Random Forest dan Extra Trees dilatih bertahap per 25 pohon dengan seed berbeda. Probabilitas tiap batch dijumlahkan, lalu modelnya dibuang. Hasilnya setara satu hutan besar, tetapi hemat memori.
""")

code(r'''
i_fit, i_cek = train_test_split(np.arange(len(y_latih)), test_size=0.10, stratify=y_latih, random_state=SEED)
X_fit, y_fit, X_cek, y_cek = X_latih[i_fit], y_latih[i_fit], X_latih[i_cek], y_latih[i_cek]
print("Bagian latih analisis:", X_fit.shape, "| bagian penilaian:", X_cek.shape)

semua_percobaan = []


def catat(analisis, model, parameter, nilai, skor, detik):
    semua_percobaan.append({"analisis": analisis, "model": model, "parameter": parameter, "nilai": nilai, "macro_F1": skor, "detik": round(detik, 1)})


def hutan_bertahap(kelas_model, params, titik, batch=25):
    jumlah = np.zeros((len(y_cek), len(KELAS)))
    skor = {}
    dibuat = 0
    t = time.perf_counter()
    while dibuat < max(titik):
        m = kelas_model(n_estimators=batch, n_jobs=-1, random_state=SEED + dibuat, **params).fit(X_fit, y_fit)
        p = np.zeros((len(y_cek), len(KELAS)))
        p[:, m.classes_] = m.predict_proba(X_cek)
        jumlah += p * batch
        dibuat += batch
        del m
        if dibuat in titik:
            skor[dibuat] = (f1_score(y_cek, jumlah.argmax(1), average="macro"), time.perf_counter() - t)
    return skor


HUTAN = {"Random Forest": RandomForestClassifier, "Extra Trees": ExtraTreesClassifier}
''')

md("""
**3a. Jumlah pohon (`n_estimators`) di Random Forest dan Extra Trees**

Jumlah pohon dinaikkan dari 25 sampai 500 dengan pengaturan lain di nilai bawaan. Breiman (2001) dan Geurts et al. (2006) menyatakan galat ensemble ini turun lalu mendatar seiring jumlah pohon, jadi yang dicari adalah titik ketika kurvanya mulai datar.
""")

code(r'''
TITIK_POHON = [25, 50, 75, 100, 150, 200, 300, 400, 500]
for nama, kelas_model in HUTAN.items():
    for n, (skor, detik) in hutan_bertahap(kelas_model, {}, TITIK_POHON).items():
        catat("jumlah pohon", nama, "n_estimators", n, skor, detik)

tabel_pohon = pd.DataFrame([p for p in semua_percobaan if p["analisis"] == "jumlah pohon"])
display(tabel_pohon.pivot(index="nilai", columns="model", values="macro_F1").round(4))
''')

md("""
**3b. Jumlah ronde dan `learning_rate` di XGBoost**

XGBoost dilatih sampai 500 ronde dengan tiga nilai `learning_rate`: 0,3 (bawaan), 0,1, dan 0,05. Skor dihitung di beberapa titik jumlah ronde. Dokumentasi XGBoost menyatakan learning rate yang lebih kecil membutuhkan ronde lebih banyak, jadi analisis ini menunjukkan pasangan nilai yang masuk akal.
""")

code(r'''
TITIK_RONDE = [25, 50, 100, 150, 200, 300, 400, 500]
for lr in [0.3, 0.1, 0.05]:
    t = time.perf_counter()
    m = XGBClassifier(n_estimators=max(TITIK_RONDE), learning_rate=lr, tree_method="hist", n_jobs=-1, random_state=SEED).fit(X_fit, y_fit)
    detik = time.perf_counter() - t
    for r in TITIK_RONDE:
        pred = m.predict(X_cek, iteration_range=(0, r))
        catat("ronde x learning_rate", "XGBoost", f"n_estimators (learning_rate={lr})", r, f1_score(y_cek, pred, average="macro"), detik * r / max(TITIK_RONDE))
    del m

tabel_ronde = pd.DataFrame([p for p in semua_percobaan if p["analisis"] == "ronde x learning_rate"])
display(tabel_ronde.pivot(index="nilai", columns="parameter", values="macro_F1").round(4))
''')

md("""
**3c. `max_features` di Random Forest dan Extra Trees**

Porsi fitur yang dipertimbangkan di setiap split dicoba dari 0,05 sampai 1,0 dengan 100 pohon. Nilai 0,11 setara dengan `sqrt` (8 dari 77 fitur). Rentang 0,1–0,9 dipakai van Rijn & Hutter (2018).
""")

code(r'''
PORSI_FITUR = [0.05, 0.11, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0]
for nama, kelas_model in HUTAN.items():
    for f in PORSI_FITUR:
        skor, detik = hutan_bertahap(kelas_model, {"max_features": f}, [100])[100]
        catat("max_features", nama, "max_features", f, skor, detik)

tabel_fitur = pd.DataFrame([p for p in semua_percobaan if p["analisis"] == "max_features"])
tabel_fitur["jumlah_fitur"] = (tabel_fitur["nilai"] * N_FITUR).astype(int)
display(tabel_fitur.pivot(index=["nilai", "jumlah_fitur"], columns="model", values="macro_F1").round(4))
''')

md("""
**3d. `min_samples_leaf` di Random Forest dan Extra Trees**

Jumlah minimal data per daun dicoba dari 1 sampai 50 dengan 100 pohon. Rentang 1–20 dipakai van Rijn & Hutter (2018), dan nilai yang lebih besar menghasilkan pohon yang lebih kecil (Probst et al., 2019b).
""")

code(r'''
DAUN = [1, 2, 5, 10, 20, 50]
for nama, kelas_model in HUTAN.items():
    for d in DAUN:
        skor, detik = hutan_bertahap(kelas_model, {"min_samples_leaf": d}, [100])[100]
        catat("min_samples_leaf", nama, "min_samples_leaf", d, skor, detik)

tabel_daun = pd.DataFrame([p for p in semua_percobaan if p["analisis"] == "min_samples_leaf"])
display(tabel_daun.pivot(index="nilai", columns="model", values="macro_F1").round(4))
''')

md("""
**3e. `max_depth` di XGBoost**

Kedalaman pohon dicoba dari 2 sampai 15 dengan 100 ronde dan `learning_rate` bawaan.
""")

code(r'''
KEDALAMAN = [2, 3, 4, 6, 8, 10, 12, 15]
for d in KEDALAMAN:
    t = time.perf_counter()
    m = XGBClassifier(max_depth=d, tree_method="hist", n_jobs=-1, random_state=SEED).fit(X_fit, y_fit)
    catat("max_depth", "XGBoost", "max_depth", d, f1_score(y_cek, m.predict(X_cek), average="macro"), time.perf_counter() - t)
    del m

tabel_kedalaman = pd.DataFrame([p for p in semua_percobaan if p["analisis"] == "max_depth"])
display(tabel_kedalaman[["nilai", "macro_F1", "detik"]].round(4))
''')

md("**3f. Ringkasan semua percobaan analisis awal**")

code(r'''
hasil_awal = pd.DataFrame(semua_percobaan)
hasil_awal.to_csv(RESULT_DIR / "04_analisis_awal_hyperparameter.csv", index=False)
print("Jumlah percobaan analisis awal:", len(hasil_awal))

fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
merah, abu, biru = (0.757, 0.016, 0.016), (0.357, 0.420, 0.498), (0.18, 0.45, 0.70)


def gambar(ax, tabel, x, judul, xlabel, logx=False):
    for (nama, g), w in zip(tabel.groupby("model" if tabel["model"].nunique() > 1 else "parameter"), [merah, abu, biru]):
        g = g.sort_values(x)
        ax.plot(g[x], 100 * g["macro_F1"], marker="o", color=w, label=nama)
        for xv, yv in zip(g[x], 100 * g["macro_F1"]):
            ax.annotate(f"{yv:.2f}".replace(".", ","), (xv, yv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=w)
    if logx:
        ax.set_xscale("log")
    ax.set_title(judul)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Macro-F1 (%)")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


gambar(axes[0, 0], tabel_pohon, "nilai", "3a. Jumlah pohon (RF, ET)", "n_estimators")
gambar(axes[0, 1], tabel_ronde, "nilai", "3b. Ronde x learning_rate (XGBoost)", "n_estimators")
gambar(axes[0, 2], tabel_fitur, "nilai", "3c. max_features (RF, ET)", "porsi fitur per split")
gambar(axes[1, 0], tabel_daun, "nilai", "3d. min_samples_leaf (RF, ET)", "min_samples_leaf (skala log)", logx=True)
gambar(axes[1, 1], tabel_kedalaman, "nilai", "3e. max_depth (XGBoost)", "max_depth")
axes[1, 2].axis("off")
fig.tight_layout()
fig.savefig(RESULT_DIR / "04_analisis_awal_hyperparameter.png", dpi=150)
plt.show()
''')

md("""
**4. Analisis ulang dengan 5-fold stratified cross-validation**

Potongan penilaian 10% di bagian 3 hanya berisi 10 baris Worms, 86 Analysis, dan 162 Shellcode, sehingga macro-F1 sangat berisik untuk selisih kecil. Titik-titik yang selisihnya kecil diulang dengan 5-fold stratified cross-validation di data latih. Raschka (2018) menyebut k = 5 sebagai pilihan umum yang lebih hemat komputasi, dan stratifikasi umumnya bermanfaat (Kohavi, 1995; Raschka, 2018). Data validasi dan data uji tetap tidak dipakai.

Setiap baris data latih diprediksi tepat satu kali oleh model yang tidak melihatnya. Skor utama adalah macro-F1 gabungan dari semua prediksi itu, sehingga setiap kelas dinilai dengan seluruh barisnya (misalnya 102 baris Worms). Simpangan baku macro-F1 antar fold ditampilkan sebagai gambaran noise.
""")

code(r'''
import itertools

from sklearn.model_selection import StratifiedKFold

lipatan = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_latih, y_latih))
prediksi_cv = {}
skor_fold = {}
waktu_fold = {}


def simpan(kunci, idx_uji, pred, detik):
    prediksi_cv.setdefault(kunci, np.full(len(y_latih), -1))
    prediksi_cv[kunci][idx_uji] = pred
    skor_fold.setdefault(kunci, []).append(f1_score(y_latih[idx_uji], pred, average="macro"))
    waktu_fold.setdefault(kunci, []).append(detik)


def hutan_cv(kelas_model, params, titik, Xa, ya, Xb, batch=25):
    jumlah = np.zeros((len(Xb), len(KELAS)))
    hasil = {}
    dibuat = 0
    t = time.perf_counter()
    while dibuat < max(titik):
        m = kelas_model(n_estimators=batch, n_jobs=-1, random_state=SEED + dibuat, **params).fit(Xa, ya)
        p = np.zeros((len(Xb), len(KELAS)))
        p[:, m.classes_] = m.predict_proba(Xb)
        jumlah += p * batch
        dibuat += batch
        del m
        if dibuat in titik:
            hasil[dibuat] = (jumlah.argmax(1), time.perf_counter() - t)
    return hasil


t_awal = time.perf_counter()
for k, (i_a, i_b) in enumerate(lipatan, 1):
    Xa, ya, Xb = X_latih[i_a], y_latih[i_a], X_latih[i_b]
    for nama, kelas_model in HUTAN.items():
        for n, (pred, detik) in hutan_cv(kelas_model, {}, [100, 200, 300], Xa, ya, Xb).items():
            simpan((nama, "n_estimators", n), i_b, pred, detik)
        for f in [0.5, 1.0]:
            simpan((nama, "max_features", f), i_b, *hutan_cv(kelas_model, {"max_features": f}, [100], Xa, ya, Xb)[100])
        for d in [2, 5]:
            simpan((nama, "min_samples_leaf", d), i_b, *hutan_cv(kelas_model, {"min_samples_leaf": d}, [100], Xa, ya, Xb)[100])
    for d in [10, 12, 15]:
        t = time.perf_counter()
        m = XGBClassifier(max_depth=d, tree_method="hist", n_jobs=-1, random_state=SEED).fit(Xa, ya)
        pred = m.predict(Xb)
        simpan(("XGBoost", "max_depth", d), i_b, pred, time.perf_counter() - t)
        del m
    for lr in [0.3, 0.1]:
        t = time.perf_counter()
        m = XGBClassifier(n_estimators=300, learning_rate=lr, tree_method="hist", n_jobs=-1, random_state=SEED).fit(Xa, ya)
        detik = time.perf_counter() - t
        for r in [100, 200, 300]:
            simpan(("XGBoost", f"n_estimators (learning_rate={lr})", r), i_b, m.predict(Xb, iteration_range=(0, r)), detik * r / 300)
        del m
    print(f"fold {k} selesai, total {(time.perf_counter() - t_awal) / 60:.1f} menit", flush=True)

for nama in HUTAN:
    for p in ["max_features", "min_samples_leaf"]:
        prediksi_cv[(nama, p, 0.11 if p == "max_features" else 1)] = prediksi_cv[(nama, "n_estimators", 100)]
        skor_fold[(nama, p, 0.11 if p == "max_features" else 1)] = skor_fold[(nama, "n_estimators", 100)]
        waktu_fold[(nama, p, 0.11 if p == "max_features" else 1)] = waktu_fold[(nama, "n_estimators", 100)]
prediksi_cv[("XGBoost", "max_depth", 6)] = prediksi_cv[("XGBoost", "n_estimators (learning_rate=0.3)", 100)]
skor_fold[("XGBoost", "max_depth", 6)] = skor_fold[("XGBoost", "n_estimators (learning_rate=0.3)", 100)]
waktu_fold[("XGBoost", "max_depth", 6)] = waktu_fold[("XGBoost", "n_estimators (learning_rate=0.3)", 100)]
''')

code(r'''
baris_cv = []
for (model, parameter, nilai), pred in prediksi_cv.items():
    f1k = f1_score(y_latih, pred, average=None, labels=range(len(KELAS)))
    baris_cv.append({"model": model, "parameter": parameter, "nilai": nilai,
                     "macro_F1_gabungan": f1_score(y_latih, pred, average="macro"),
                     "rata2_fold": np.mean(skor_fold[(model, parameter, nilai)]),
                     "sd_fold": np.std(skor_fold[(model, parameter, nilai)]),
                     **{f"F1_{k}": v for k, v in zip(KELAS, f1k)}})
hasil_cv = pd.DataFrame(baris_cv).sort_values(["model", "parameter", "nilai"]).reset_index(drop=True)
hasil_cv.to_csv(RESULT_DIR / "04_analisis_cv5_hyperparameter.csv", index=False)
display(hasil_cv[["model", "parameter", "nilai", "macro_F1_gabungan", "rata2_fold", "sd_fold"]].round(4))

per_fold = pd.DataFrame([{"model": m, "parameter": p, "nilai": v, "fold": k + 1, "macro_F1": skor_fold[(m, p, v)][k], "detik_latih": waktu_fold[(m, p, v)][k]}
                         for (m, p, v) in skor_fold for k in range(len(lipatan))]).sort_values(["model", "parameter", "nilai", "fold"])
per_fold.to_csv(RESULT_DIR / "04_cv5_per_fold.csv", index=False)
display(per_fold.pivot_table(index=["model", "parameter", "nilai"], columns="fold", values="macro_F1").round(4))
''')

md("""
**4b. Uji berpasangan antar nilai hyperparameter**

Simpangan baku antar fold tidak bisa dipakai sebagai ukuran noise, karena data latih antar fold saling tumpang tindih sehingga tidak ada penaksir varians k-fold yang tak bias (Bengio & Grandvalet, 2004). Karena semua konfigurasi diuji di fold yang sama, yang dibandingkan adalah selisih skor per fold. Selisih itu diuji dengan corrected resampled t-test (Nadeau & Bengio, 2003): varians selisih dikalikan (1/k + n_uji/n_latih), yaitu 1/5 + 1/4 untuk 5-fold, dengan derajat bebas k - 1 = 4. Karena banyak pasangan diuji sekaligus, p-value juga dikoreksi dengan metode Holm (1979).
""")

code(r'''
from scipy import stats

K_FOLD = len(lipatan)
FAKTOR = 1 / K_FOLD + 1 / (K_FOLD - 1)
uji = []
for (m, p), g in per_fold.groupby(["model", "parameter"]):
    nilai = sorted(g["nilai"].unique())
    for a, b in itertools.combinations(nilai, 2):
        d = np.array(skor_fold[(m, p, b)]) - np.array(skor_fold[(m, p, a)])
        se = np.sqrt(FAKTOR * d.var(ddof=1))
        t_hit = d.mean() / se if se > 0 else 0.0
        batas = stats.t.ppf(0.975, K_FOLD - 1) * se
        uji.append({"model": m, "parameter": p, "nilai_a": a, "nilai_b": b, "selisih_b_min_a": d.mean(),
                    "ci95_bawah": d.mean() - batas, "ci95_atas": d.mean() + batas, "t": t_hit,
                    "p_value": 2 * stats.t.sf(abs(t_hit), K_FOLD - 1), "fold_b_menang": int((d > 0).sum())})
for r in [100, 200, 300]:
    d = np.array(skor_fold[("XGBoost", "n_estimators (learning_rate=0.1)", r)]) - np.array(skor_fold[("XGBoost", "n_estimators (learning_rate=0.3)", r)])
    se = np.sqrt(FAKTOR * d.var(ddof=1))
    t_hit = d.mean() / se
    batas = stats.t.ppf(0.975, K_FOLD - 1) * se
    uji.append({"model": "XGBoost", "parameter": f"learning_rate (n_estimators={r})", "nilai_a": 0.3, "nilai_b": 0.1, "selisih_b_min_a": d.mean(),
                "ci95_bawah": d.mean() - batas, "ci95_atas": d.mean() + batas, "t": t_hit,
                "p_value": 2 * stats.t.sf(abs(t_hit), K_FOLD - 1), "fold_b_menang": int((d > 0).sum())})
uji = pd.DataFrame(uji)
urut = uji["p_value"].sort_values().index
holm = np.maximum.accumulate([(len(uji) - i) * uji.loc[j, "p_value"] for i, j in enumerate(urut)])
uji.loc[urut, "p_holm"] = np.minimum(holm, 1)
uji.to_csv(RESULT_DIR / "04_uji_berpasangan.csv", index=False)
display(uji.round(4))
''')

md("""
**5. Bukti tambahan untuk pasangan yang hasilnya berlawanan dengan dugaan**

Untuk `min_samples_leaf` dan `max_features` di Random Forest, dihitung F1 per kelas, rata-rata macro-F1 tiap pohon (akurasi tiap pohon), dan kemiripan prediksi antar pohon pada baris serangan. Breiman (2001, Bagian 2.2 dan 6) menyatakan galat Random Forest ditentukan oleh tarik-ulur antara akurasi tiap pohon dan kemiripan antar pohon. Bukti ini memakai potongan penilaian yang sama dengan bagian 3 dan prediksi gabungan dari 5-fold di bagian 4.
""")

code(r'''
def kemiripan_pohon(params):
    m = RandomForestClassifier(n_estimators=25, n_jobs=-1, random_state=SEED, **params).fit(X_fit, y_fit)
    pohon = [m.classes_[t.predict(X_cek).astype(int)] for t in m.estimators_]
    del m
    serangan = y_cek != KELAS.index("Benign")
    akurasi = np.mean([f1_score(y_cek, t, average="macro") for t in pohon])
    mirip = np.mean([(pohon[a] == pohon[b])[serangan].mean() for a, b in itertools.combinations(range(len(pohon)), 2)])
    return akurasi, mirip


bukti = {}
for label, params, kunci in [
    ("min_samples_leaf=1", {"min_samples_leaf": 1}, ("Random Forest", "min_samples_leaf", 1)),
    ("min_samples_leaf=5", {"min_samples_leaf": 5}, ("Random Forest", "min_samples_leaf", 5)),
    ("max_features=sqrt", {}, ("Random Forest", "max_features", 0.11)),
    ("max_features=0.5", {"max_features": 0.5}, ("Random Forest", "max_features", 0.5)),
    ("max_features=1.0", {"max_features": 1.0}, ("Random Forest", "max_features", 1.0)),
]:
    akurasi, mirip = kemiripan_pohon(params)
    f1k = f1_score(y_latih, prediksi_cv[kunci], average=None, labels=range(len(KELAS)))
    bukti[label] = list(f1k) + [f1_score(y_latih, prediksi_cv[kunci], average="macro"), akurasi, mirip]

tabel_bukti = pd.DataFrame(bukti, index=[f"F1 {k} (5-fold)" for k in KELAS] + ["macro-F1 hutan (5-fold)", "rata-rata macro-F1 per pohon", "kemiripan antar pohon di baris serangan"])
tabel_bukti.to_csv(RESULT_DIR / "04_bukti_pasangan.csv")
display(tabel_bukti.round(4))
''')

md("""
**6. Tahap 5: Tuning hyperparameter**

Tiga model terbaik (Random Forest, Extra Trees, XGBoost) di-tuning dengan dua metode: GridSearch dan Bayesian optimization dengan TPE (Optuna). Setiap metode mendapat 24 percobaan per model, dan setiap percobaan dilatih di data latih lalu dinilai dengan macro-F1 di data validasi. Data uji tidak dipakai.

Calon nilai mengikuti rancangan (bagian Calon nilai final). Rentang TPE sama dengan rentang GridSearch supaya kedua metode mencari di ruang yang sama. Jumlah pohon di TPE berupa kelipatan 25 karena Random Forest dan Extra Trees dilatih bertahap per 25 pohon.

Bagian ini berdiri sendiri: data dimuat ulang, sehingga bisa dijalankan tanpa mengulang bagian 3 sampai 5. Setiap percobaan langsung ditulis ke `results/05_tuning_semua_percobaan.csv`. Kalau proses terhenti, percobaan yang sudah tercatat dilewati saat dijalankan ulang.
""")

code(r'''
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")
LOG = RESULT_DIR / "05_tuning_semua_percobaan.csv"
STORAGE = "sqlite:///" + (RESULT_DIR / "05_optuna_tpe.db").resolve().as_posix()

data = np.load(DATA_DIR / "siap_model.npz")
X_latih, y_latih = data["X_latih"].astype(np.float32), data["y_latih"]
X_val, y_val = data["X_val"].astype(np.float32), data["y_val"]
KELAS = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")["kelas"]
I_BENIGN = KELAS.index("Benign")
N_FITUR = X_latih.shape[1]
BOBOT_SEIMBANG = compute_sample_weight("balanced", y_latih)
HUTAN = {"Random Forest": RandomForestClassifier, "Extra Trees": ExtraTreesClassifier}
PARAM = ["n_estimators", "class_weight", "max_features", "min_samples_leaf", "learning_rate", "max_depth"]
N_PERCOBAAN = 24
print("Data latih:", X_latih.shape, "| data validasi:", X_val.shape)


def nilai(pred):
    f1k = f1_score(y_val, pred, average=None, labels=range(len(KELAS)))
    benign = y_val == I_BENIGN
    return {"macro_F1": f1_score(y_val, pred, average="macro", labels=range(len(KELAS))),
            "akurasi": accuracy_score(y_val, pred),
            "weighted_F1": f1_score(y_val, pred, average="weighted"),
            "FAR": float((pred[benign] != I_BENIGN).mean()),
            **{f"F1_{k}": v for k, v in zip(KELAS, f1k)}}


def kunci(metode, model, params):
    return json.dumps([metode, model, {k: params.get(k) for k in PARAM}], sort_keys=True, default=str)


def sudah_tercatat():
    if not LOG.exists():
        return set()
    lama = pd.read_csv(LOG)
    return set(lama["kunci"])


def catat(metode, model, params, pred, detik_latih, detik_prediksi):
    baris = {"metode": metode, "model": model, **{k: params.get(k) for k in PARAM},
             "jumlah_fitur_per_split": None, **nilai(pred),
             "detik_latih": round(detik_latih, 1), "detik_prediksi_val": round(detik_prediksi, 1),
             "kunci": kunci(metode, model, params)}
    if "max_features" in params:
        mf = params["max_features"]
        baris["jumlah_fitur_per_split"] = int(np.sqrt(N_FITUR)) if mf == "sqrt" else max(1, int(mf * N_FITUR))
    pd.DataFrame([baris]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"{metode:9s} | {model:13s} | {json.dumps({k: params[k] for k in params})} | macro-F1 {baris['macro_F1']:.4f} | latih {detik_latih:.0f} dtk", flush=True)
    return baris["macro_F1"]


def parameter_hutan(params):
    return {"max_features": params["max_features"], "min_samples_leaf": params["min_samples_leaf"],
            "class_weight": None if params["class_weight"] == "tanpa" else "balanced"}


def hutan_val(kelas_model, params, titik, batch=25):
    jumlah = np.zeros((len(y_val), len(KELAS)))
    hasil, dibuat, t_latih, t_pred = {}, 0, 0.0, 0.0
    while dibuat < max(titik):
        t = time.perf_counter()
        m = kelas_model(n_estimators=batch, n_jobs=-1, random_state=SEED + dibuat, **parameter_hutan(params)).fit(X_latih, y_latih)
        t_latih += time.perf_counter() - t
        t = time.perf_counter()
        p = np.zeros_like(jumlah)
        p[:, m.classes_] = m.predict_proba(X_val)
        jumlah += p
        t_pred += time.perf_counter() - t
        dibuat += batch
        del m
        if dibuat in titik:
            hasil[dibuat] = (jumlah.argmax(1), t_latih, t_pred)
    return hasil


def latih_xgb(params):
    return XGBClassifier(n_estimators=params["n_estimators"], learning_rate=params["learning_rate"], max_depth=params["max_depth"],
                         tree_method="hist", n_jobs=-1, random_state=SEED).fit(
        X_latih, y_latih, sample_weight=BOBOT_SEIMBANG if params["class_weight"] == "balanced" else None)


def xgb_val(params):
    t = time.perf_counter()
    m = latih_xgb(params)
    t_latih = time.perf_counter() - t
    t = time.perf_counter()
    pred = m.predict(X_val)
    return pred, t_latih, time.perf_counter() - t
''')

md("""
**6a. GridSearch**

Grid berisi 24 kombinasi per model. Untuk Random Forest dan Extra Trees, kombinasi yang hanya berbeda di jumlah pohon (100 dan 300) diambil dari satu hutan yang sama: 100 pohon pertama dinilai, lalu 200 pohon ditambahkan dan dinilai lagi. Hasilnya sama dengan melatih hutan 100 dan 300 pohon secara terpisah dengan seed yang sama, tetapi lebih hemat waktu. Waktu latih yang dicatat untuk 100 pohon adalah waktu sampai pohon ke-100.
""")

code(r'''
GRID_HUTAN = {"n_estimators": [100, 300], "max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 2], "class_weight": ["tanpa", "balanced"]}
GRID_XGB = {"n_estimators": [100, 300], "learning_rate": [0.1, 0.3], "max_depth": [6, 10, 15], "class_weight": ["tanpa", "balanced"]}
print("Kombinasi per model:", len(ParameterGrid(GRID_HUTAN)), "dan", len(ParameterGrid(GRID_XGB)))

t_mulai = time.perf_counter()
for nama, kelas_model in HUTAN.items():
    tanpa_pohon = {k: v for k, v in GRID_HUTAN.items() if k != "n_estimators"}
    for dasar in ParameterGrid(tanpa_pohon):
        semua = [{**dasar, "n_estimators": n} for n in GRID_HUTAN["n_estimators"]]
        selesai = sudah_tercatat()
        belum = [p for p in semua if kunci("GridSearch", nama, p) not in selesai]
        if not belum:
            continue
        hasil = hutan_val(kelas_model, dasar, GRID_HUTAN["n_estimators"])
        for p in belum:
            pred, tl, tp = hasil[p["n_estimators"]]
            catat("GridSearch", nama, p, pred, tl, tp)

for p in ParameterGrid(GRID_XGB):
    if kunci("GridSearch", "XGBoost", p) in sudah_tercatat():
        continue
    catat("GridSearch", "XGBoost", p, *xgb_val(p))
print(f"GridSearch selesai dalam {(time.perf_counter() - t_mulai) / 60:.1f} menit")
''')

md("""
**6b. Bayesian optimization dengan TPE (Optuna)**

Setiap model mendapat satu study Optuna dengan `TPESampler(seed=42)` dan 24 percobaan. Sepuluh percobaan pertama dipilih acak oleh sampler (pengaturan bawaan `n_startup_trials`), lalu sisanya dipilih dari model pengganti TPE (Bergstra et al., 2011). Study disimpan di `results/05_optuna_tpe.db`, sehingga kalau proses terhenti, percobaan yang sudah selesai tidak diulang.
""")

code(r'''
def ruang_hutan(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 300, step=25),
            "max_features": trial.suggest_float("max_features", 0.11, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 2),
            "class_weight": trial.suggest_categorical("class_weight", ["tanpa", "balanced"])}


def ruang_xgb(trial):
    return {"n_estimators": trial.suggest_int("n_estimators", 100, 300, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 0.1, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 6, 15),
            "class_weight": trial.suggest_categorical("class_weight", ["tanpa", "balanced"])}


def objektif(nama):
    def f(trial):
        if nama in HUTAN:
            p = ruang_hutan(trial)
            pred, tl, tp = hutan_val(HUTAN[nama], p, [p["n_estimators"]])[p["n_estimators"]]
        else:
            p = ruang_xgb(trial)
            pred, tl, tp = xgb_val(p)
        return catat("TPE", nama, p, pred, tl, tp)
    return f


studi = {}
t_mulai = time.perf_counter()
for nama in ["Random Forest", "Extra Trees", "XGBoost"]:
    studi[nama] = optuna.create_study(study_name=f"TPE {nama}", storage=STORAGE, load_if_exists=True, direction="maximize",
                                      sampler=optuna.samplers.TPESampler(seed=SEED))
    selesai = len([t for t in studi[nama].trials if t.state == optuna.trial.TrialState.COMPLETE])
    if selesai < N_PERCOBAAN:
        studi[nama].optimize(objektif(nama), n_trials=N_PERCOBAAN - selesai)
    print(f"{nama}: terbaik {studi[nama].best_value:.4f} dengan {studi[nama].best_params}")
print(f"TPE selesai dalam {(time.perf_counter() - t_mulai) / 60:.1f} menit")
''')

md("""
**6c. Ringkasan: sebelum tuning, GridSearch terbaik, dan TPE terbaik**

Skor sebelum tuning diambil dari percobaan GridSearch yang memakai nilai bawaan library, sehingga cara latihnya sama persis dengan percobaan lain. Skor Tahap 3 ikut ditampilkan sebagai pembanding. Skor validasi terbaik cenderung terlalu optimis karena dipakai untuk memilih (Cawley & Talbot, 2010), jadi skor akhir tetap diambil dari data uji di Tahap 6.
""")

code(r'''
import matplotlib.pyplot as plt

semua = pd.read_csv(LOG).drop_duplicates("kunci", keep="last")
tahap3 = pd.read_csv(RESULT_DIR / "03_hasil_tahap3_validasi.csv").set_index("model")
BAWAAN = {"Random Forest": {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "tanpa"},
          "Extra Trees": {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1, "class_weight": "tanpa"},
          "XGBoost": {"n_estimators": 100, "learning_rate": 0.3, "max_depth": 6, "class_weight": "tanpa"}}
KOLOM = ["model", "versi", "macro_F1", "akurasi", "weighted_F1", "FAR", "detik_latih"] + PARAM

baris = []
for nama in BAWAAN:
    g = semua[semua["model"] == nama]
    bawaan = g[g["kunci"] == kunci("GridSearch", nama, BAWAAN[nama])].iloc[0]
    baris.append({**bawaan.to_dict(), "versi": "Sebelum tuning (nilai bawaan)"})
    for metode in ["GridSearch", "TPE"]:
        terbaik = g[g["metode"] == metode].sort_values("macro_F1", ascending=False).iloc[0]
        baris.append({**terbaik.to_dict(), "versi": f"{metode} terbaik"})
ringkasan = pd.DataFrame(baris)
ringkasan.insert(3, "selisih_dari_bawaan", ringkasan["macro_F1"] - ringkasan.groupby("model")["macro_F1"].transform("first"))
ringkasan["macro_F1_tahap3"] = ringkasan["model"].map(tahap3["macro_F1"])
ringkasan.to_csv(RESULT_DIR / "05_ringkasan_tuning.csv", index=False)
display(ringkasan[KOLOM[:3] + ["selisih_dari_bawaan"] + KOLOM[3:] + ["macro_F1_tahap3"]].round(4))

f1_kelas = ringkasan.set_index(["model", "versi"])[[f"F1_{k}" for k in KELAS]]
f1_kelas.to_csv(RESULT_DIR / "05_f1_per_kelas_tuning.csv")
display(f1_kelas.round(4))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, nama in zip(axes, BAWAAN):
    for metode, warna in [("GridSearch", (0.357, 0.420, 0.498)), ("TPE", (0.757, 0.016, 0.016))]:
        g = semua[(semua["model"] == nama) & (semua["metode"] == metode)].reset_index(drop=True)
        kurva = 100 * g["macro_F1"].cummax()
        ax.plot(np.arange(1, len(g) + 1), kurva, drawstyle="steps-post", color=warna, label=metode)
        ax.scatter(np.arange(1, len(g) + 1), 100 * g["macro_F1"], s=10, color=warna, alpha=0.4)
        ax.annotate(f"{kurva.iloc[-1]:.2f}".replace(".", ","), (len(g), kurva.iloc[-1]), textcoords="offset points", xytext=(4, 4), fontsize=8, color=warna)
    ax.set_title(nama)
    ax.set_xlabel("Percobaan ke-")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Macro-F1 validasi (%)")
axes[0].legend()
fig.suptitle("Macro-F1 terbaik sejauh ini: GridSearch vs TPE")
fig.tight_layout()
fig.savefig(RESULT_DIR / "05_kurva_tuning.png", dpi=150)
plt.show()
''')

md("""
**6d. Kepentingan hyperparameter dengan fANOVA**

Kepentingan tiap hyperparameter dihitung dengan fANOVA (Hutter et al., 2014) lewat `optuna.importance.get_param_importances` dengan `FanovaImportanceEvaluator` yang ditulis eksplisit. Perhitungan dilakukan dua kali: dari 24 percobaan TPE (sesuai rancangan) dan dari 24 percobaan GridSearch, yang sebarannya lebih rata karena semua kombinasi dicoba. Kalau `n_estimators` ternyata penting di Random Forest atau Extra Trees, klaim di rancangan bahwa pengaruhnya berbeda di tiap model gugur.
""")

code(r'''
from optuna.distributions import CategoricalDistribution
from optuna.importance import FanovaImportanceEvaluator, get_param_importances


def teks(v):
    try:
        f = float(v)
    except ValueError:
        return str(v)
    return str(int(f)) if f.is_integer() else str(f)


def studi_dari_grid(nama, grid):
    s = optuna.create_study(direction="maximize")
    g = semua[(semua["model"] == nama) & (semua["metode"] == "GridSearch")]
    dist = {k: CategoricalDistribution([teks(v) for v in vals]) for k, vals in grid.items()}
    for _, r in g.iterrows():
        s.add_trial(optuna.trial.create_trial(params={k: teks(r[k]) for k in grid}, distributions=dist, value=r["macro_F1"]))
    return s


kepentingan = []
for nama in BAWAAN:
    grid = GRID_XGB if nama == "XGBoost" else GRID_HUTAN
    for sumber, s in [("TPE", studi[nama]), ("GridSearch", studi_dari_grid(nama, grid))]:
        for param, v in get_param_importances(s, evaluator=FanovaImportanceEvaluator(seed=SEED)).items():
            kepentingan.append({"model": nama, "dari_percobaan": sumber, "hyperparameter": param, "kepentingan": v})
kepentingan = pd.DataFrame(kepentingan)
kepentingan.to_csv(RESULT_DIR / "05_kepentingan_fanova.csv", index=False)
display(kepentingan.pivot_table(index=["model", "hyperparameter"], columns="dari_percobaan", values="kepentingan").round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharex=True)
for ax, nama in zip(axes, BAWAAN):
    t = kepentingan[kepentingan["model"] == nama].pivot(index="hyperparameter", columns="dari_percobaan", values="kepentingan").fillna(0)
    t = t.sort_values("TPE")
    y = np.arange(len(t))
    ax.barh(y - 0.2, t["TPE"], height=0.4, color=(0.757, 0.016, 0.016), label="TPE")
    ax.barh(y + 0.2, t["GridSearch"], height=0.4, color=(0.357, 0.420, 0.498), label="GridSearch")
    for yi, (a, b) in enumerate(zip(t["TPE"], t["GridSearch"])):
        ax.annotate(f"{a:.2f}".replace(".", ","), (a, yi - 0.2), xytext=(3, -3), textcoords="offset points", fontsize=7)
        ax.annotate(f"{b:.2f}".replace(".", ","), (b, yi + 0.2), xytext=(3, -3), textcoords="offset points", fontsize=7)
    ax.set_yticks(y, t.index)
    ax.set_title(nama)
    ax.set_xlabel("Kepentingan fANOVA")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend()
fig.tight_layout()
fig.savefig(RESULT_DIR / "05_kepentingan_fanova.png", dpi=150)
plt.show()
''')

md("""
**6e. Simpan model terbaik**

Konfigurasi terbaik dari tiap metode dilatih ulang dengan seed yang sama lalu disimpan ke `models/tahap5/`, sehingga ada 6 model hasil tuning. Hutan dilatih bertahap per 25 pohon lalu digabung menjadi satu model. Skor validasinya dihitung ulang untuk memastikan model yang disimpan sama dengan percobaan yang tercatat.
""")

code(r'''
SIMPAN = MODEL_DIR / "tahap5"
SIMPAN.mkdir(parents=True, exist_ok=True)


def latih_hutan_utuh(kelas_model, params, batch=25):
    gabungan = None
    for dibuat in range(0, params["n_estimators"], batch):
        m = kelas_model(n_estimators=batch, n_jobs=-1, random_state=SEED + dibuat, **parameter_hutan(params)).fit(X_latih, y_latih)
        if gabungan is None:
            gabungan = m
        else:
            gabungan.estimators_ += m.estimators_
            del m
    gabungan.n_estimators = len(gabungan.estimators_)
    return gabungan


def baca_params(r, nama):
    nama_p = ["n_estimators", "max_features", "min_samples_leaf", "class_weight"] if nama in HUTAN else ["n_estimators", "learning_rate", "max_depth", "class_weight"]
    p = {}
    for k in nama_p:
        v = r[k]
        if k in ["n_estimators", "min_samples_leaf", "max_depth"]:
            v = int(float(v))
        elif k in ["learning_rate"] or (k == "max_features" and v != "sqrt"):
            v = float(v)
        p[k] = v
    return p


cek = []
for i, (_, r) in enumerate(ringkasan[ringkasan["versi"] != "Sebelum tuning (nilai bawaan)"].iterrows(), 1):
    nama, metode = r["model"], r["versi"].split()[0]
    p = baca_params(r, nama)
    m = latih_hutan_utuh(HUTAN[nama], p) if nama in HUTAN else latih_xgb(p)
    skor = f1_score(y_val, m.predict(X_val), average="macro", labels=range(len(KELAS)))
    berkas = SIMPAN / f"{i:02d}_{nama.lower().replace(' ', '_')}_{metode.lower()}.joblib"
    joblib.dump({"model": m, "params": p, "metode": metode}, berkas, compress=3)
    cek.append({"berkas": berkas.name, "params": json.dumps(p), "macro_F1_tercatat": r["macro_F1"], "macro_F1_model_disimpan": skor,
                "selisih": skor - r["macro_F1"], "ukuran_MB": round(berkas.stat().st_size / 1e6, 1)})
    del m
cek = pd.DataFrame(cek)
cek.to_csv(RESULT_DIR / "05_model_tersimpan.csv", index=False)
display(cek.round(4))
''')

md("""
**6f. Uji berpasangan `class_weight` dengan 5-fold**

Pengaruh `class_weight` di 6a baru terlihat dari satu set validasi. Supaya dasarnya sama dengan pasangan lain di bagian 4b, pasangan "tanpa" vs "balanced" diuji lagi dengan 5-fold di data latih. Fold-nya sama dengan bagian 4 (`StratifiedKFold`, `random_state = 42`). Setiap model memakai konfigurasi GridSearch terbaiknya, dan hanya `class_weight` yang diganti. Selisih per fold diuji dengan corrected resampled t-test (Nadeau & Bengio, 2003), lalu p-value dikoreksi dengan Holm untuk 3 pasangan.
""")

code(r'''
import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
RESULT_DIR = Path("../results")
data = np.load(Path("../data/split") / "siap_model.npz")
X_latih, y_latih = data["X_latih"].astype(np.float32), data["y_latih"]
KELAS = joblib.load(Path("../models") / "tahap3" / "preprocessor.joblib")["kelas"]
lipatan = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_latih, y_latih))

KONFIG = {"Random Forest": {"n_estimators": 100, "max_features": 0.5, "min_samples_leaf": 2},
          "Extra Trees": {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 2},
          "XGBoost": {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 10}}
HUTAN = {"Random Forest": RandomForestClassifier, "Extra Trees": ExtraTreesClassifier}


def prediksi(nama, bobot, Xa, ya, Xb, batch=25):
    p = KONFIG[nama]
    if nama == "XGBoost":
        m = XGBClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                          tree_method="hist", n_jobs=-1, random_state=SEED)
        m.fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya) if bobot == "balanced" else None)
        return m.predict(Xb)
    jumlah = np.zeros((len(Xb), len(KELAS)))
    for dibuat in range(0, p["n_estimators"], batch):
        m = HUTAN[nama](n_estimators=batch, max_features=p["max_features"], min_samples_leaf=p["min_samples_leaf"],
                        class_weight=None if bobot == "tanpa" else "balanced", n_jobs=-1, random_state=SEED + dibuat).fit(Xa, ya)
        jumlah[:, m.classes_] += m.predict_proba(Xb)
        del m
    return jumlah.argmax(1)


baris = []
t_awal = time.perf_counter()
for k, (i_a, i_b) in enumerate(lipatan, 1):
    for nama in KONFIG:
        for bobot in ["tanpa", "balanced"]:
            t = time.perf_counter()
            pred = prediksi(nama, bobot, X_latih[i_a], y_latih[i_a], X_latih[i_b])
            f1k = f1_score(y_latih[i_b], pred, average=None, labels=range(len(KELAS)))
            baris.append({"model": nama, "class_weight": bobot, "fold": k,
                          "macro_F1": f1_score(y_latih[i_b], pred, average="macro", labels=range(len(KELAS))),
                          "detik": round(time.perf_counter() - t, 1), **{f"F1_{c}": v for c, v in zip(KELAS, f1k)}})
            print(f"fold {k} | {nama:13s} | {bobot:8s} | macro-F1 {baris[-1]['macro_F1']:.4f} | {baris[-1]['detik']:.0f} dtk", flush=True)
    print(f"fold {k} selesai, total {(time.perf_counter() - t_awal) / 60:.1f} menit", flush=True)

per_fold_cw = pd.DataFrame(baris)
per_fold_cw.to_csv(RESULT_DIR / "05_cv5_class_weight_per_fold.csv", index=False)

K_FOLD = len(lipatan)
FAKTOR = 1 / K_FOLD + 1 / (K_FOLD - 1)
uji_cw = []
for nama in KONFIG:
    a = per_fold_cw[(per_fold_cw["model"] == nama) & (per_fold_cw["class_weight"] == "tanpa")].sort_values("fold")
    b = per_fold_cw[(per_fold_cw["model"] == nama) & (per_fold_cw["class_weight"] == "balanced")].sort_values("fold")
    d = b["macro_F1"].to_numpy() - a["macro_F1"].to_numpy()
    se = np.sqrt(FAKTOR * d.var(ddof=1))
    t_hit = d.mean() / se if se > 0 else 0.0
    batas = stats.t.ppf(0.975, K_FOLD - 1) * se
    uji_cw.append({"model": nama, "konfigurasi": json.dumps(KONFIG[nama]), "nilai_a": "tanpa", "nilai_b": "balanced",
                   "rata2_a": a["macro_F1"].mean(), "rata2_b": b["macro_F1"].mean(), "selisih_b_min_a": d.mean(),
                   "ci95_bawah": d.mean() - batas, "ci95_atas": d.mean() + batas, "t": t_hit,
                   "p_value": 2 * stats.t.sf(abs(t_hit), K_FOLD - 1), "fold_b_menang": int((d > 0).sum()),
                   **{f"selisih_F1_{c}": b[f"F1_{c}"].mean() - a[f"F1_{c}"].mean() for c in KELAS}})
uji_cw = pd.DataFrame(uji_cw)
urut = uji_cw["p_value"].sort_values().index
holm = np.maximum.accumulate([(len(uji_cw) - i) * uji_cw.loc[j, "p_value"] for i, j in enumerate(urut)])
uji_cw.loc[urut, "p_holm"] = np.minimum(holm, 1)
uji_cw.to_csv(RESULT_DIR / "05_uji_berpasangan_class_weight.csv", index=False)
display(per_fold_cw.pivot_table(index=["model", "class_weight"], columns="fold", values="macro_F1").round(4))
display(uji_cw[["model", "rata2_a", "rata2_b", "selisih_b_min_a", "ci95_bawah", "ci95_atas", "p_value", "p_holm", "fold_b_menang"]].round(4))
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
