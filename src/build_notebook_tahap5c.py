import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 5c CV vs tanpa CV NF-UNSW-NB15-v3.ipynb"
UJI_KECIL = len(sys.argv) > 1 and sys.argv[1] == "kecil"
if UJI_KECIL:
    OUT = ROOT / "notebook" / "_uji_kecil_tahap5c.ipynb"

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
**1. Import library dan data**

Tahap 5c membandingkan tuning **dengan CV** dan **tanpa CV**, sesuai ketentuan UAS. GridSearch di Tahap 5 adalah versi tanpa CV: setiap kombinasi dinilai di satu set validasi. Di sini grid yang sama persis (24 kombinasi untuk Random Forest, Extra Trees, dan XGBoost) dinilai dengan rata-rata macro-F1 5-fold stratified CV di data latih. Fold-nya sama dengan analisis awal di Tahap 4 (`StratifiedKFold`, `random_state = 42`).

Dasar pemilihan 5-fold: Bischl et al. (2023, Bagian 6.1) menyarankan 5- atau 10-fold CV untuk data berukuran sedang, dan mencatat bahwa data timpang tetap bisa kekurangan sampel walaupun datanya besar. Data latih kita 268.424 baris, tetapi Worms hanya sekitar 102 baris.
""")

code(r'''
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")
UJI_KECIL = __UJI_KECIL__
LOG = RESULT_DIR / ("_uji_kecil_05c_log.csv" if UJI_KECIL else "05c_cv_per_fold.csv")

data = np.load(DATA_DIR / "siap_model.npz")
X_latih, y_latih = data["X_latih"].astype(np.float32), data["y_latih"]
X_val, y_val = data["X_val"].astype(np.float32), data["y_val"]
X_uji, y_uji = data["X_uji"].astype(np.float32), data["y_uji"]
del data
KELAS = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")["kelas"]
K = len(KELAS)
lipatan = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_latih, y_latih))
if UJI_KECIL:
    lipatan = [(a[:6000], b[:3000]) for a, b in lipatan[:2]]
HUTAN = {"Random Forest": RandomForestClassifier, "Extra Trees": ExtraTreesClassifier}
GRID_HUTAN = {"n_estimators": [100, 300], "max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 2], "class_weight": ["tanpa", "balanced"]}
GRID_XGB = {"n_estimators": [100, 300], "learning_rate": [0.1, 0.3], "max_depth": [6, 10, 15], "class_weight": ["tanpa", "balanced"]}
print("Data latih:", X_latih.shape, "| jumlah fold:", len(lipatan))


def macro(y, p):
    return f1_score(y, p, average="macro", labels=range(K))


def kunci(model, p, fold):
    return json.dumps([model, {k: p[k] for k in sorted(p)}, fold], default=str)


def sudah():
    return set(pd.read_csv(LOG)["kunci"]) if LOG.exists() else set()


def catat(model, p, fold, skor, detik):
    pd.DataFrame([{"model": model, "parameter": json.dumps(p, default=str), "fold": fold, "macro_F1": skor, "detik": round(detik, 1), "kunci": kunci(model, p, fold)}]).to_csv(
        LOG, mode="a", header=not LOG.exists(), index=False)
''')

md("""
**2. GridSearch dengan 5-fold CV**

Caranya sama dengan GridSearch Tahap 5, supaya satu-satunya perbedaan adalah cara menilai:

- Hutan dilatih per 25 pohon dengan seed berbeda, dan probabilitasnya dijumlahkan. Kombinasi 100 dan 300 pohon diambil dari satu hutan 300 pohon.
- XGBoost dilatih 300 ronde, dan prediksi 100 ronde diambil dengan `iteration_range`.
- Bobot kelas balanced dihitung dari bagian latih tiap fold.
- Skor setiap fold disimpan begitu selesai, jadi kalau proses terhenti, fold yang sudah selesai tidak diulang.
""")

code(r'''
t_mulai = time.perf_counter()
for k, (i_a, i_b) in enumerate(lipatan, 1):
    Xa, ya, Xb, yb = X_latih[i_a], y_latih[i_a], X_latih[i_b], y_latih[i_b]
    for nama, kelas_model in HUTAN.items():
        for dasar in ParameterGrid({k2: v for k2, v in GRID_HUTAN.items() if k2 != "n_estimators"}):
            semua = [{**dasar, "n_estimators": n} for n in GRID_HUTAN["n_estimators"]]
            if all(kunci(nama, p, k) in sudah() for p in semua):
                continue
            jumlah = np.zeros((len(yb), K))
            t = time.perf_counter()
            for dibuat in range(0, 300, 25):
                m = kelas_model(n_estimators=25, max_features=dasar["max_features"], min_samples_leaf=dasar["min_samples_leaf"],
                                class_weight=None if dasar["class_weight"] == "tanpa" else "balanced", n_jobs=-1, random_state=SEED + dibuat).fit(Xa, ya)
                jumlah[:, m.classes_] += m.predict_proba(Xb)
                del m
                if dibuat + 25 == 100:
                    catat(nama, {**dasar, "n_estimators": 100}, k, macro(yb, jumlah.argmax(1)), time.perf_counter() - t)
            catat(nama, {**dasar, "n_estimators": 300}, k, macro(yb, jumlah.argmax(1)), time.perf_counter() - t)
    for dasar in ParameterGrid({k2: v for k2, v in GRID_XGB.items() if k2 != "n_estimators"}):
        semua = [{**dasar, "n_estimators": n} for n in GRID_XGB["n_estimators"]]
        if all(kunci("XGBoost", p, k) in sudah() for p in semua):
            continue
        t = time.perf_counter()
        m = XGBClassifier(n_estimators=300, learning_rate=dasar["learning_rate"], max_depth=dasar["max_depth"], tree_method="hist", n_jobs=-1,
                          random_state=SEED).fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya) if dasar["class_weight"] == "balanced" else None)
        detik = time.perf_counter() - t
        for n in [100, 300]:
            catat("XGBoost", {**dasar, "n_estimators": n}, k, macro(yb, m.predict(Xb, iteration_range=(0, n))), detik * n / 300)
        del m
    print(f"fold {k} selesai, total {(time.perf_counter() - t_mulai) / 60:.1f} menit", flush=True)
''')

md("""
**3. Perbandingan GridSearch dengan CV dan tanpa CV**

Untuk tiap model:

- **Konfigurasi terpilih.** Versi CV memilih kombinasi dengan rata-rata macro-F1 5-fold tertinggi. Versi tanpa CV adalah GridSearch terbaik dari Tahap 5.
- **Kestabilan peringkat.** Korelasi Spearman antara peringkat 24 kombinasi menurut CV dan menurut skor validasi Tahap 5.
- **Biaya.** Total waktu latih semua fold dibanding total waktu GridSearch Tahap 5.

Catatan: Benign di data latih sudah dikurangi menjadi sekitar 75% baris, sedangkan di data validasi dan uji sekitar 93%. Jadi skor CV dihitung pada sebaran kelas yang berbeda dari data uji, sedangkan skor validasi pada sebaran yang sama. Ini sedikit menguntungkan versi tanpa CV dalam ketepatan perkiraan.
""")

code(r'''
log = pd.read_csv(LOG)
log = pd.concat([log, pd.DataFrame([json.loads(x) for x in log["parameter"]])], axis=1)
PARAM = {"Random Forest": ["n_estimators", "max_features", "min_samples_leaf", "class_weight"],
         "Extra Trees": ["n_estimators", "max_features", "min_samples_leaf", "class_weight"],
         "XGBoost": ["n_estimators", "learning_rate", "max_depth", "class_weight"]}
tahap5 = pd.read_csv(RESULT_DIR / "05_tuning_semua_percobaan.csv")
tahap5 = tahap5[tahap5["metode"] == "GridSearch"]


def label(df, ps):
    return df[ps].astype(str).agg(" | ".join, axis=1).str.replace(".0 ", " ", regex=False).str.replace(r"\.0$", "", regex=True)


baris_semua, pilihan = [], {}
for m, ps in PARAM.items():
    cv = log[log["model"] == m].groupby(ps, dropna=False).agg(rata2_CV=("macro_F1", "mean"), sd_CV=("macro_F1", "std"), n_fold=("fold", "count"), detik=("detik", "sum")).reset_index()
    cv["konfigurasi"] = label(cv, ps)
    t5 = tahap5[tahap5["model"] == m].copy()
    t5["konfigurasi"] = label(t5, ps)
    gabung = cv.merge(t5[["konfigurasi", "macro_F1", "detik_latih"]].rename(columns={"macro_F1": "skor_validasi_tanpa_CV"}), on="konfigurasi", how="left")
    gabung["model"] = m
    gabung["peringkat_CV"] = gabung["rata2_CV"].rank(ascending=False)
    gabung["peringkat_tanpa_CV"] = gabung["skor_validasi_tanpa_CV"].rank(ascending=False)
    baris_semua.append(gabung)
    rho, p = stats.spearmanr(gabung["rata2_CV"], gabung["skor_validasi_tanpa_CV"])
    pilihan[m] = {"terbaik_CV": gabung.loc[gabung["rata2_CV"].idxmax()], "terbaik_tanpa_CV": gabung.loc[gabung["skor_validasi_tanpa_CV"].idxmax()],
                  "spearman": rho, "p_spearman": p, "detik_CV": cv["detik"].sum(), "detik_tanpa_CV": t5["detik_latih"].sum()}
semua_konfig = pd.concat(baris_semua, ignore_index=True)
if not UJI_KECIL:
    semua_konfig.to_csv(RESULT_DIR / "05c_cv_vs_tanpa_cv_semua_konfigurasi.csv", index=False)
display(semua_konfig[["model", "konfigurasi", "rata2_CV", "sd_CV", "skor_validasi_tanpa_CV", "peringkat_CV", "peringkat_tanpa_CV"]].round(4))
''')

md("""
**4. Skor uji konfigurasi terpilih**

Kalau versi CV memilih konfigurasi yang sama dengan versi tanpa CV, skor ujinya sama dengan Tahap 6. Kalau berbeda, konfigurasi pilihan CV dilatih ulang di seluruh data latih dengan cara yang sama seperti Tahap 5, lalu dinilai di data validasi dan uji. Selisih skor uji keduanya diuji dengan paired bootstrap 10.000 kali (Berg-Kirkpatrick et al., 2012), lalu p-value dikoreksi Holm.

**Ketepatan perkiraan** adalah selisih antara skor yang dipakai untuk memilih (rata-rata CV atau skor validasi) dan skor uji konfigurasi terpilih. Buturovic (2026) menemukan bahwa CV memberi perkiraan yang lebih dekat ke skor uji, tetapi skor uji akhirnya umumnya mirip dengan holdout.
""")

code(r'''
def latih_penuh(m, p):
    if m == "XGBoost":
        mod = XGBClassifier(n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]), max_depth=int(p["max_depth"]), tree_method="hist",
                            n_jobs=-1, random_state=SEED).fit(X_latih, y_latih, sample_weight=compute_sample_weight("balanced", y_latih) if p["class_weight"] == "balanced" else None)
        return mod.predict(X_val), mod.predict(X_uji)
    mf = p["max_features"] if p["max_features"] == "sqrt" else float(p["max_features"])
    pv, pu = np.zeros((len(y_val), K)), np.zeros((len(y_uji), K))
    for dibuat in range(0, int(p["n_estimators"]), 25):
        mod = HUTAN[m](n_estimators=25, max_features=mf, min_samples_leaf=int(float(p["min_samples_leaf"])),
                       class_weight=None if p["class_weight"] == "tanpa" else "balanced", n_jobs=-1, random_state=SEED + dibuat).fit(X_latih, y_latih)
        pv[:, mod.classes_] += mod.predict_proba(X_val)
        pu[:, mod.classes_] += mod.predict_proba(X_uji)
        del mod
    return pv.argmax(1), pu.argmax(1)


def macro_f1_dari_bobot(c, w):
    cm = np.bincount(c, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    penyebut = cm.sum(0) + cm.sum(1)
    return np.mean(np.divide(2 * tp, penyebut, out=np.zeros(K), where=penyebut > 0))


if not UJI_KECIL:
    simpanan = np.load(RESULT_DIR / "06_prediksi_uji.npz")
    nama6 = list(simpanan["nama"])
    uji6 = pd.read_csv(RESULT_DIR / "06_hasil_uji.csv").set_index(["model", "versi"])
    rng = np.random.default_rng(SEED)
    ringkas = []
    for m, d in pilihan.items():
        cvb, hob = d["terbaik_CV"], d["terbaik_tanpa_CV"]
        pu_ho = simpanan[f"p{nama6.index(f'{m} | GridSearch'):02d}"]
        uji_ho = macro(y_uji, pu_ho)
        sama = cvb["konfigurasi"] == hob["konfigurasi"]
        if sama:
            pv_cv, pu_cv = None, pu_ho
            val_cv = hob["skor_validasi_tanpa_CV"]
        else:
            pv_cv, pu_cv = latih_penuh(m, cvb)
            val_cv = macro(y_val, pv_cv)
        uji_cv = macro(y_uji, pu_cv)
        p_val, lo, hi = np.nan, 0.0, 0.0
        if not sama:
            ka, kb = y_uji * K + pu_cv, y_uji * K + pu_ho
            d_boot = np.zeros(10000)
            for b in range(len(d_boot)):
                w = np.bincount(rng.integers(0, len(y_uji), len(y_uji)), minlength=len(y_uji)).astype(float)
                d_boot[b] = macro_f1_dari_bobot(ka, w) - macro_f1_dari_bobot(kb, w)
            asli = uji_cv - uji_ho
            unggul = d_boot if asli > 0 else -d_boot
            p_val, lo, hi = (unggul > 2 * abs(asli)).mean(), np.percentile(d_boot, 2.5), np.percentile(d_boot, 97.5)
        ringkas.append({"model": m, "konfigurasi_CV": cvb["konfigurasi"], "konfigurasi_tanpa_CV": hob["konfigurasi"], "sama": sama,
                        "skor_pemilih_CV": cvb["rata2_CV"], "skor_pemilih_tanpa_CV": hob["skor_validasi_tanpa_CV"],
                        "macro_F1_validasi_CV": val_cv, "macro_F1_uji_CV": uji_cv, "macro_F1_uji_tanpa_CV": uji_ho,
                        "selisih_uji_CV_min_tanpa_CV": uji_cv - uji_ho, "ci95_bawah": lo, "ci95_atas": hi, "p_value": p_val,
                        "galat_perkiraan_CV": abs(cvb["rata2_CV"] - uji_cv), "galat_perkiraan_tanpa_CV": abs(hob["skor_validasi_tanpa_CV"] - uji_ho),
                        "spearman_peringkat": d["spearman"], "p_spearman": d["p_spearman"],
                        "menit_CV": d["detik_CV"] / 60, "menit_tanpa_CV": d["detik_tanpa_CV"] / 60})
    ringkas = pd.DataFrame(ringkas)
    ada = ringkas["p_value"].notna()
    if ada.any():
        urut = ringkas.loc[ada, "p_value"].sort_values().index
        holm = np.maximum.accumulate([(len(urut) - i) * ringkas.loc[j, "p_value"] for i, j in enumerate(urut)])
        ringkas.loc[urut, "p_holm"] = np.minimum(holm, 1)
    ringkas.to_csv(RESULT_DIR / "05c_ringkasan_cv_vs_tanpa_cv.csv", index=False)
    display(ringkas.T)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, m in zip(axes, PARAM):
        t = semua_konfig[semua_konfig["model"] == m]
        ax.scatter(100 * t["skor_validasi_tanpa_CV"], 100 * t["rata2_CV"], color=(0.357, 0.420, 0.498))
        for nama_k, warna in [("terbaik_CV", (0.757, 0.016, 0.016)), ("terbaik_tanpa_CV", (0.95, 0.6, 0.1))]:
            r = pilihan[m][nama_k]
            ax.scatter(100 * r["skor_validasi_tanpa_CV"], 100 * r["rata2_CV"], color=warna, s=90, label=nama_k.replace("_", " "))
        ax.set_xlabel("Macro-F1 validasi, tanpa CV (%)")
        ax.set_ylabel("Rata-rata macro-F1 5-fold CV (%)")
        ax.set_title(f"{m} (Spearman {pilihan[m]['spearman']:.2f})".replace(".", ","))
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "05c_cv_vs_tanpa_cv.png", dpi=150)
    plt.show()
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["source"] = c["source"].replace("__UJI_KECIL__", "True" if UJI_KECIL else "False")
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
