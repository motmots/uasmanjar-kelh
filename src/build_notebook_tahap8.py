from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 8 NF-UNSW-NB15-v3.ipynb"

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

Tahap 8 menjawab tiga pertanyaan dengan bukti dari eksperimen: hyperparameter mana yang berpengaruh dan ke arah mana, fitur mana yang dipakai model, dan fitur mana yang membuat model salah menebak. Model yang dianalisis sama dengan Tahap 7, yaitu konfigurasi dengan macro-F1 validasi tertinggi: Random Forest GridSearch, Extra Trees TPE, dan XGBoost TPE.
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
import shap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEED = 42
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")

data = np.load(DATA_DIR / "siap_model.npz")
X_latih, y_latih = data["X_latih"].astype(np.float32), data["y_latih"]
X_val, y_val = data["X_val"].astype(np.float32), data["y_val"]
X_uji, y_uji = data["X_uji"].astype(np.float32), data["y_uji"]
del data
info = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")
KELAS, FITUR = info["kelas"], info["fitur_input"]
K = len(KELAS)
KATEGORI = ["PROTOCOL", "L7_PROTO"]
KOLOM = info["preprocessor"].get_feature_names_out().tolist()
ASAL = [next(f for f in KATEGORI if c.startswith(f"kategori__{f}_")) if c.startswith("kategori__") else c.replace("numerik__", "") for c in KOLOM]
KOLOM_PER_FITUR = {f: [i for i, a in enumerate(ASAL) if a == f] for f in FITUR}
print("Kolom setelah preprocessing:", len(KOLOM), "| fitur asli:", len(FITUR))

MODEL = {"Random Forest": "tahap5/01_random_forest_gridsearch.joblib",
         "Extra Trees": "tahap5/04_extra_trees_tpe.joblib",
         "XGBoost": "tahap5/06_xgboost_tpe.joblib"}
BAWAAN = {"Random Forest": "tahap3/04_random_forest.joblib",
          "Extra Trees": "tahap3/05_extra_trees.joblib",
          "XGBoost": "tahap3/06_xgboost.joblib"}


def muat(berkas):
    isi = joblib.load(MODEL_DIR / berkas)
    return isi["model"] if isinstance(isi, dict) else isi


def macro(y, p):
    return f1_score(y, p, average="macro", labels=range(K))
''')

md("""
**2. Tahap 8a: pengaruh tiap nilai hyperparameter**

Karena GridSearch mencoba semua kombinasi, rata-rata macro-F1 validasi untuk tiap nilai bisa dihitung langsung dari 24 percobaan tiap model. Hyperparameter yang dimiliki lebih dari satu model digambar berdampingan. Peringkat kepentingan dari fANOVA (Hutter et al., 2014) sudah dihitung di Tahap 5 dan ditampilkan ulang di sini.
""")

code(r'''
log = pd.read_csv(RESULT_DIR / "05_tuning_semua_percobaan.csv")
grid = log[log["metode"] == "GridSearch"].copy()
PARAM = {"Random Forest": ["n_estimators", "max_features", "min_samples_leaf", "class_weight"],
         "Extra Trees": ["n_estimators", "max_features", "min_samples_leaf", "class_weight"],
         "XGBoost": ["n_estimators", "learning_rate", "max_depth", "class_weight"]}
baris = []
for m, ps in PARAM.items():
    g = grid[grid["model"] == m]
    for p in ps:
        for v, s in g.groupby(g[p].astype(str))["macro_F1"]:
            baris.append({"model": m, "hyperparameter": p, "nilai": v, "rata2_macro_F1": s.mean(), "min": s.min(), "maks": s.max(), "n": len(s)})
pengaruh = pd.DataFrame(baris)
pengaruh.to_csv(RESULT_DIR / "08_pengaruh_nilai_hyperparameter.csv", index=False)
display(pengaruh.round(4))
display(pd.read_csv(RESULT_DIR / "05_kepentingan_fanova.csv").round(3))

WARNA = {"Random Forest": (0.357, 0.420, 0.498), "Extra Trees": (0.757, 0.016, 0.016), "XGBoost": (0.95, 0.6, 0.1)}
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, p in zip(axes.ravel(), ["n_estimators", "class_weight", "max_features", "min_samples_leaf", "learning_rate", "max_depth"]):
    t = pengaruh[pengaruh["hyperparameter"] == p]
    nilai = list(dict.fromkeys(t.sort_values("nilai", key=lambda s: s.map(lambda x: (0, float(x)) if x.replace(".", "").isdigit() else (1, x)))["nilai"]))
    model_ada = t["model"].unique()
    lebar = 0.8 / len(model_ada)
    for i, m in enumerate(model_ada):
        tm = t[t["model"] == m].set_index("nilai").reindex(nilai)
        x = np.arange(len(nilai)) + (i - (len(model_ada) - 1) / 2) * lebar
        ax.bar(x, 100 * tm["rata2_macro_F1"], width=lebar, color=WARNA[m], label=m)
        for xi, v in zip(x, 100 * tm["rata2_macro_F1"]):
            ax.text(xi, v + 0.1, f"{v:.2f}".replace(".", ","), ha="center", fontsize=7)
    ax.set_xticks(range(len(nilai)), [v.replace(".", ",") for v in nilai])
    ax.set_ylim(58, 64)
    ax.set_title(p)
    ax.set_ylabel("Rata-rata macro-F1 validasi (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
fig.suptitle("Rata-rata macro-F1 validasi per nilai hyperparameter (24 percobaan GridSearch per model)")
fig.tight_layout()
fig.savefig(RESULT_DIR / "08_pengaruh_nilai_hyperparameter.png", dpi=150)
plt.show()
''')

md("""
**3. Skor data latih dibanding validasi dan uji**

Untuk model bawaan dan model hasil tuning, macro-F1 dihitung di data latih, validasi, dan uji. Yang dibaca adalah arah perubahannya setelah tuning, bukan besar selisihnya, karena Benign di data latih sudah dikurangi menjadi 200.000 baris sehingga sebaran kelasnya berbeda dengan data validasi dan uji.

- Di Random Forest dan Extra Trees, `min_samples_leaf` yang lebih besar membuat pohon lebih kecil, dengan bias lebih tinggi dan varians lebih rendah (Probst et al., 2019b, Bagian 2.1.3).
- Di XGBoost, `max_depth` adalah pengendali utama kerumitan model (dokumentasi XGBoost).
""")

code(r'''
baris = []
for m in MODEL:
    for versi, berkas in [("bawaan", BAWAAN[m]), ("tuning", MODEL[m])]:
        model = muat(berkas)
        baris.append({"model": m, "versi": versi, "macro_F1_latih": macro(y_latih, model.predict(X_latih)),
                      "macro_F1_validasi": macro(y_val, model.predict(X_val)), "macro_F1_uji": macro(y_uji, model.predict(X_uji))})
        del model
        gc.collect()
latih_uji = pd.DataFrame(baris)
latih_uji["selisih_latih_min_uji"] = latih_uji["macro_F1_latih"] - latih_uji["macro_F1_uji"]
latih_uji.to_csv(RESULT_DIR / "08_latih_vs_uji.csv", index=False)
display(latih_uji.round(4))

fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(len(latih_uji))
for i, (kol, warna, nama) in enumerate([("macro_F1_latih", (0.8, 0.8, 0.8), "latih"), ("macro_F1_validasi", (0.357, 0.420, 0.498), "validasi"), ("macro_F1_uji", (0.757, 0.016, 0.016), "uji")]):
    ax.bar(x + (i - 1) * 0.27, 100 * latih_uji[kol], width=0.27, color=warna, label=nama)
    for xi, v in zip(x + (i - 1) * 0.27, 100 * latih_uji[kol]):
        ax.text(xi, v + 0.5, f"{v:.2f}".replace(".", ","), ha="center", fontsize=6.5)
ax.set_xticks(x, latih_uji["model"] + "\n" + latih_uji["versi"])
ax.set_ylabel("Macro-F1 (%)")
ax.set_ylim(0, 108)
ax.legend()
ax.set_title("Macro-F1 di data latih, validasi, dan uji, sebelum dan sesudah tuning")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "08_latih_vs_uji.png", dpi=150)
plt.show()
''')

md("""
**4. Tahap 8c: ablation 8 fitur IAT**

Paper dataset v3 menambahkan 10 fitur waktu dibanding v2: dua timestamp (`FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`) dan delapan fitur jeda antar paket atau IAT, masing-masing min, max, rata-rata, dan simpangan baku untuk dua arah (Luay et al., 2025, preprint arXiv:2503.04404, Tabel 1). Dua timestamp sudah dibuang sejak Tahap 2, jadi yang diuji di sini adalah 8 fitur IAT. Paper tersebut tidak menguji model ML (Luay et al., 2025, Bagian 1), sehingga pertanyaannya adalah apakah 8 fitur ini membantu model kita.

Random Forest dengan konfigurasi GridSearch terbaik dilatih ulang tanpa 8 fitur IAT dengan cara yang sama seperti Tahap 5 (per 25 pohon, seed sama). Hasilnya dibandingkan dengan model lengkap di data validasi dan uji, dan selisih di data uji diuji dengan paired bootstrap 10.000 kali (Berg-Kirkpatrick et al., 2012). `max_features` = 0,5 berarti setengah dari jumlah kolom, jadi 34 dari 69 kolom tanpa IAT dan 38 dari 77 kolom dengan IAT.

Fitur IAT berkorelasi kuat dengan fitur durasi yang tetap dipakai (dihitung di bagian 5). Jadi kalau skor tidak turun, artinya informasinya sudah terwakili fitur lain, bukan berarti informasi waktu tidak berguna.
""")

code(r'''
IAT = [f for f in FITUR if "_IAT_" in f]
print("Fitur IAT:", IAT)
pakai = [i for i, a in enumerate(ASAL) if a not in IAT]
params = joblib.load(MODEL_DIR / MODEL["Random Forest"])["params"]
print("Konfigurasi:", params)

t = time.perf_counter()
proba_val, proba_uji = np.zeros((len(y_val), K)), np.zeros((len(y_uji), K))
for dibuat in range(0, params["n_estimators"], 25):
    m = RandomForestClassifier(n_estimators=25, max_features=params["max_features"], min_samples_leaf=params["min_samples_leaf"],
                               class_weight=None if params["class_weight"] == "tanpa" else "balanced",
                               n_jobs=-1, random_state=SEED + dibuat).fit(X_latih[:, pakai], y_latih)
    proba_val[:, m.classes_] += m.predict_proba(X_val[:, pakai])
    proba_uji[:, m.classes_] += m.predict_proba(X_uji[:, pakai])
    del m
pred_tanpa_val, pred_tanpa_uji = proba_val.argmax(1), proba_uji.argmax(1)
print(f"Dilatih dalam {time.perf_counter() - t:.0f} detik")

simpanan = np.load(RESULT_DIR / "06_prediksi_uji.npz")
pred_lengkap_uji = simpanan[f"p{list(simpanan['nama']).index('Random Forest | GridSearch'):02d}"]
skor_val_lengkap = pd.read_csv(RESULT_DIR / "05_model_tersimpan.csv").set_index("berkas").loc["01_random_forest_gridsearch.joblib", "macro_F1_tercatat"]


def macro_f1_dari_bobot(c, w):
    cm = np.bincount(c, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    penyebut = cm.sum(0) + cm.sum(1)
    return np.mean(np.divide(2 * tp, penyebut, out=np.zeros(K), where=penyebut > 0))


rng = np.random.default_rng(SEED)
ka, kb = y_uji * K + pred_lengkap_uji, y_uji * K + pred_tanpa_uji
d = np.zeros(10000)
for b in range(len(d)):
    w = np.bincount(rng.integers(0, len(y_uji), len(y_uji)), minlength=len(y_uji)).astype(float)
    d[b] = macro_f1_dari_bobot(kb, w) - macro_f1_dari_bobot(ka, w)
asli = macro(y_uji, pred_tanpa_uji) - macro(y_uji, pred_lengkap_uji)
unggul = d if asli > 0 else -d
f1_l = f1_score(y_uji, pred_lengkap_uji, average=None, labels=range(K))
f1_t = f1_score(y_uji, pred_tanpa_uji, average=None, labels=range(K))
ablation = pd.DataFrame([{"versi": "lengkap (77 kolom)", "macro_F1_validasi": skor_val_lengkap, "macro_F1_uji": macro(y_uji, pred_lengkap_uji)},
                         {"versi": "tanpa 8 fitur IAT (69 kolom)", "macro_F1_validasi": macro(y_val, pred_tanpa_val), "macro_F1_uji": macro(y_uji, pred_tanpa_uji),
                          "selisih_uji": asli, "ci95_bawah": np.percentile(d, 2.5), "ci95_atas": np.percentile(d, 97.5), "p_value": (unggul > 2 * abs(asli)).mean()}])
ablation.to_csv(RESULT_DIR / "08_ablation_iat.csv", index=False)
display(ablation.round(4))
ablation_kelas = pd.DataFrame({"F1_lengkap": f1_l, "F1_tanpa_IAT": f1_t, "selisih": f1_t - f1_l, "jumlah_baris": np.bincount(y_uji, minlength=K)}, index=KELAS)
ablation_kelas.to_csv(RESULT_DIR / "08_ablation_iat_per_kelas.csv", index_label="kelas")
display(ablation_kelas.round(3))
del X_latih, X_val, proba_val, proba_uji
gc.collect()
''')

md("""
**5. Korelasi antar fitur dan kelompok fitur**

Permutation importance bisa menyesatkan kalau fiturnya berkorelasi kuat: mengacak satu fitur tidak banyak menurunkan skor karena model masih bisa memakai fitur kembarannya, sehingga keduanya tampak kurang penting (dokumentasi scikit-learn, User Guide 5.2.3). Cara yang disarankan di sana adalah mengelompokkan fitur yang berkorelasi.

Korelasi Spearman dihitung dari 50.000 baris data latih asli (sebelum preprocessing, `random_state = 42`). Fitur dikelompokkan dengan hierarchical clustering complete linkage pada jarak 1 − |ρ|, dipotong di jarak 0,1. Dengan complete linkage, setiap pasangan fitur di dalam satu kelompok punya |ρ| ≥ 0,9. Batas 0,9 adalah pilihan kita sendiri, karena dokumentasi scikit-learn tidak menetapkan angka. Karena itu hasil per fitur dan per kelompok ditampilkan berdampingan. `PROTOCOL` dan `L7_PROTO` adalah kategori, jadi tidak ikut dihitung korelasinya dan masing-masing menjadi kelompok sendiri.
""")

code(r'''
NUMERIK = [f for f in FITUR if f not in KATEGORI]
mentah = pd.read_parquet(DATA_DIR / "latih.parquet", columns=NUMERIK).sample(50000, random_state=SEED)
rho = mentah.corr(method="spearman").abs().fillna(0).to_numpy(copy=True)
np.fill_diagonal(rho, 1)
jarak = squareform(1 - rho, checks=False)
label_kelompok = fcluster(linkage(jarak, method="complete"), t=0.1, criterion="distance")
KELOMPOK = {}
for f, g in zip(NUMERIK, label_kelompok):
    KELOMPOK.setdefault(g, []).append(f)
KELOMPOK = {" + ".join(v): v for v in KELOMPOK.values()}
for f in KATEGORI:
    KELOMPOK[f] = [f]
pasangan = int(((rho > 0.9).sum() - len(NUMERIK)) / 2)
print("Pasangan fitur numerik dengan |rho| > 0,9:", pasangan)
print("Jumlah kelompok:", len(KELOMPOK), "dari", len(FITUR), "fitur")
display(pd.Series({k: len(v) for k, v in KELOMPOK.items() if len(v) > 1}, name="jumlah fitur").to_frame())
pd.DataFrame([{"kelompok": k, "anggota": ", ".join(v), "jumlah": len(v)} for k, v in KELOMPOK.items()]).to_csv(RESULT_DIR / "08_kelompok_fitur.csv", index=False)
''')

md("""
**6. SHAP untuk Random Forest: fitur yang mendorong prediksi**

SHAP dihitung dengan TreeExplainer (Lundberg et al., 2020) untuk Random Forest GridSearch, model pohon dengan macro-F1 validasi tertinggi. Nilai SHAP bersifat aditif, jadi nilai kolom one-hot dari fitur yang sama dijumlahkan menjadi satu nilai per fitur asli.

Sampel yang dipakai:

- Sampai 200 baris per kelas dari data uji (Worms dan Analysis diambil semua) untuk ringkasan fitur terpenting per kelas.
- Baris Exploits yang ditebak Fuzzers oleh model ini, dan baris Exploits yang ditebak benar dalam jumlah yang sama. Exploits → Fuzzers adalah pasangan dengan kesalahan terbanyak di kelima model pada Tahap 7.

Kecepatan TreeExplainer diukur dulu pada 20 baris. Kalau perkiraan waktu total lebih dari 40 menit, jumlah sampel dikurangi secara proporsional dan jumlah akhirnya dicetak.
""")

code(r'''
rf = muat(MODEL["Random Forest"])
pred_rf = rf.predict(X_uji)
explainer = shap.TreeExplainer(rf)


def hitung_shap(X):
    nilai = explainer.shap_values(X, check_additivity=False)
    nilai = np.stack(nilai, axis=-1) if isinstance(nilai, list) else nilai
    return np.stack([nilai[:, KOLOM_PER_FITUR[f], :].sum(1) for f in FITUR], axis=1)


t = time.perf_counter()
hitung_shap(X_uji[:20])
detik_per_baris = (time.perf_counter() - t) / 20
print(f"TreeExplainer: {detik_per_baris:.2f} detik per baris")

rng = np.random.default_rng(SEED)
I_EXP, I_FUZ = KELAS.index("Exploits"), KELAS.index("Fuzzers")
idx_salah = np.where((y_uji == I_EXP) & (pred_rf == I_FUZ))[0]
idx_benar = rng.choice(np.where((y_uji == I_EXP) & (pred_rf == I_EXP))[0], size=len(idx_salah), replace=False)
per_kelas = 200
rencana = per_kelas * K + 2 * len(idx_salah)
skala = min(1.0, 40 * 60 / (detik_per_baris * rencana))
per_kelas = max(20, int(per_kelas * skala))
n_banding = max(50, int(len(idx_salah) * skala))
idx_salah, idx_benar = rng.choice(idx_salah, size=min(n_banding, len(idx_salah)), replace=False), idx_benar[:min(n_banding, len(idx_benar))]
idx_kelas = np.concatenate([rng.choice(np.where(y_uji == k)[0], size=min(per_kelas, (y_uji == k).sum()), replace=False) for k in range(K)])
print(f"Sampel: {per_kelas} baris per kelas (total {len(idx_kelas)}), {len(idx_salah)} Exploits ditebak Fuzzers, {len(idx_benar)} Exploits ditebak benar")

t = time.perf_counter()
shap_kelas = hitung_shap(X_uji[idx_kelas])
shap_salah = hitung_shap(X_uji[idx_salah])
shap_benar = hitung_shap(X_uji[idx_benar])
print(f"SHAP selesai dalam {(time.perf_counter() - t) / 60:.1f} menit")
np.savez_compressed(RESULT_DIR / "08_shap_rf.npz", fitur=np.array(FITUR), kelas=np.array(KELAS), idx_kelas=idx_kelas, idx_salah=idx_salah, idx_benar=idx_benar,
                    shap_kelas=shap_kelas, shap_salah=shap_salah, shap_benar=shap_benar)
''')

code(r'''
y_sampel = y_uji[idx_kelas]
penting_kelas = pd.DataFrame({k: np.abs(shap_kelas[y_sampel == i, :, i]).mean(0) for i, k in enumerate(KELAS)}, index=FITUR)
penting_kelas["rata2_kelas_serangan"] = penting_kelas[[k for k in KELAS if k != "Benign"]].mean(1)
penting_kelas = penting_kelas.sort_values("rata2_kelas_serangan", ascending=False)
penting_kelas.to_csv(RESULT_DIR / "08_shap_kepentingan_per_kelas.csv", index_label="fitur")
display(penting_kelas.head(15).round(4))

atas = penting_kelas.head(15)
fig, ax = plt.subplots(figsize=(12, 7))
nilai = atas[KELAS].values
im = ax.imshow(nilai / nilai.max(0, keepdims=True), cmap="Reds", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(K), KELAS, rotation=35, ha="right")
ax.set_yticks(range(len(atas)), atas.index)
for i in range(nilai.shape[0]):
    for j in range(K):
        ax.text(j, i, f"{nilai[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7, color="white" if nilai[i, j] / nilai[:, j].max() > 0.6 else "black")
ax.set_title("Rata-rata |SHAP| Random Forest per kelas (warna dinormalkan per kolom)\n15 fitur teratas menurut rata-rata kelas serangan")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()
fig.savefig(RESULT_DIR / "08_shap_kepentingan_per_kelas.png", dpi=150)
plt.show()
''')

md("""
**7. Fitur yang membuat Exploits ditebak Fuzzers**

Untuk baris Exploits, dibandingkan nilai SHAP ke arah kelas Fuzzers antara baris yang salah ditebak Fuzzers dan baris yang ditebak benar. Fitur dengan selisih terbesar adalah fitur yang paling mendorong baris Exploits ke arah Fuzzers. Setelah itu nilai asli fitur-fitur tersebut (sebelum preprocessing) dibandingkan antara tiga kelompok: Exploits yang benar, Exploits yang salah ditebak Fuzzers, dan Fuzzers yang benar. Kalau nilai Exploits yang salah lebih mirip Fuzzers, berarti baris itu memang terlihat seperti Fuzzers dari sisi fitur tersebut.
""")

code(r'''
dorong = pd.DataFrame({"shap_ke_Fuzzers_salah": shap_salah[:, :, I_FUZ].mean(0), "shap_ke_Fuzzers_benar": shap_benar[:, :, I_FUZ].mean(0),
                       "shap_ke_Exploits_salah": shap_salah[:, :, I_EXP].mean(0), "shap_ke_Exploits_benar": shap_benar[:, :, I_EXP].mean(0)}, index=FITUR)
dorong["selisih_ke_Fuzzers"] = dorong["shap_ke_Fuzzers_salah"] - dorong["shap_ke_Fuzzers_benar"]
dorong = dorong.sort_values("selisih_ke_Fuzzers", ascending=False)
dorong.to_csv(RESULT_DIR / "08_shap_exploits_ke_fuzzers.csv", index_label="fitur")
display(dorong.head(10).round(4))

atas = dorong.head(6).index.tolist()
mentah_uji = pd.read_parquet(DATA_DIR / "uji.parquet", columns=atas)
idx_fuz = np.where((y_uji == I_FUZ) & (pred_rf == I_FUZ))[0]
banding = pd.DataFrame({
    "Exploits benar (median)": mentah_uji.iloc[np.where((y_uji == I_EXP) & (pred_rf == I_EXP))[0]].median(),
    "Exploits ditebak Fuzzers (median)": mentah_uji.iloc[np.where((y_uji == I_EXP) & (pred_rf == I_FUZ))[0]].median(),
    "Fuzzers benar (median)": mentah_uji.iloc[idx_fuz].median()})
banding.to_csv(RESULT_DIR / "08_nilai_fitur_exploits_fuzzers.csv", index_label="fitur")
display(banding)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), atas):
    grup = [mentah_uji[f].iloc[np.where((y_uji == I_EXP) & (pred_rf == I_EXP))[0]], mentah_uji[f].iloc[np.where((y_uji == I_EXP) & (pred_rf == I_FUZ))[0]], mentah_uji[f].iloc[idx_fuz]]
    ax.boxplot([np.log1p(g.clip(lower=0)) for g in grup], showfliers=False)
    ax.set_xticks([1, 2, 3], ["Exploits\nbenar", "Exploits\nditebak Fuzzers", "Fuzzers\nbenar"])
    ax.set_title(f, fontsize=9)
    ax.set_ylabel("log(1 + nilai asli)")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Nilai asli 6 fitur yang paling mendorong Exploits ke arah Fuzzers (Random Forest, data uji)")
fig.tight_layout()
fig.savefig(RESULT_DIR / "08_nilai_fitur_exploits_fuzzers.png", dpi=150)
plt.show()
del rf, explainer
gc.collect()
''')

md("""
**8. Tahap 8c: permutation importance ketiga model**

Setiap fitur (atau kelompok fitur) diacak di data uji, lalu penurunan macro-F1 dicatat. Penurunan yang besar berarti model banyak bergantung pada fitur itu. Dihitung di data uji karena data yang tidak dipakai melatih menunjukkan fitur mana yang menentukan kemampuan generalisasi (dokumentasi scikit-learn, User Guide 5.2). Importance bawaan pohon (impurity) tidak dipakai karena bias ke fitur dengan banyak nilai unik (Strobl et al., 2007).

- Kolom one-hot dari fitur yang sama diacak bersama, jadi yang dinilai tetap fitur asli.
- Untuk versi kelompok, semua kolom dalam satu kelompok diacak dengan urutan acak yang sama, sehingga hubungan antar fitur di dalam kelompok tetap terjaga.
- Setiap fitur diacak 5 kali (`n_repeats = 5`, nilai bawaan `permutation_importance` di scikit-learn 1.8), memakai seluruh data uji. Hasil tiap model disimpan begitu selesai.
""")

code(r'''
BERKAS_PI = RESULT_DIR / "08_permutation_importance.csv"
UNIT = {"per fitur": {f: [f] for f in FITUR}, "per kelompok": KELOMPOK}
sudah = pd.read_csv(BERKAS_PI) if BERKAS_PI.exists() else pd.DataFrame(columns=["model"])
for m, berkas in MODEL.items():
    if m in set(sudah["model"]):
        print(m, "sudah dihitung, dilewati")
        continue
    model = muat(berkas)
    dasar = macro(y_uji, model.predict(X_uji))
    rng = np.random.default_rng(SEED)
    baris = []
    t = time.perf_counter()
    X = X_uji.copy()
    for jenis, unit in UNIT.items():
        for nama, anggota in unit.items():
            kolom = [c for f in anggota for c in KOLOM_PER_FITUR[f]]
            asli = X[:, kolom].copy()
            turun = []
            for r in range(5):
                X[:, kolom] = asli[rng.permutation(len(X))]
                turun.append(dasar - macro(y_uji, model.predict(X)))
            X[:, kolom] = asli
            baris.append({"model": m, "jenis": jenis, "unit": nama, "jumlah_fitur": len(anggota), "macro_F1_dasar": dasar,
                          "penurunan_rata2": np.mean(turun), "penurunan_sd": np.std(turun)})
    pd.DataFrame(baris).to_csv(BERKAS_PI, mode="a", header=not BERKAS_PI.exists(), index=False)
    print(f"{m} selesai dalam {(time.perf_counter() - t) / 60:.1f} menit", flush=True)
    del model, X
    gc.collect()
''')

code(r'''
pi = pd.read_csv(BERKAS_PI)
for jenis in ["per fitur", "per kelompok"]:
    t = pi[pi["jenis"] == jenis].pivot(index="unit", columns="model", values="penurunan_rata2")[list(MODEL)]
    t["rata2"] = t.mean(1)
    t = t.sort_values("rata2", ascending=False)
    for m in MODEL:
        t[f"peringkat_{m}"] = t[m].rank(ascending=False).astype(int)
    t.to_csv(RESULT_DIR / f"08_permutation_importance_{jenis.replace(' ', '_')}.csv", index_label="unit")
    print(jenis)
    display(t.head(15).round(4))

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, jenis in zip(axes, ["per fitur", "per kelompok"]):
    t = pd.read_csv(RESULT_DIR / f"08_permutation_importance_{jenis.replace(' ', '_')}.csv", index_col="unit").head(12).iloc[::-1]
    y = np.arange(len(t))
    for i, m in enumerate(MODEL):
        ax.barh(y + (i - 1) * 0.27, 100 * t[m], height=0.27, color=WARNA[m], label=m)
        for yi, v in zip(y + (i - 1) * 0.27, 100 * t[m]):
            ax.text(max(v, 0) + 0.05, yi, f"{v:.2f}".replace(".", ","), va="center", fontsize=6)
    ax.set_yticks(y, [u if len(u) < 45 else u[:42] + "..." for u in t.index], fontsize=8)
    ax.set_xlabel("Penurunan macro-F1 uji saat diacak (poin persen)")
    ax.set_title(f"Permutation importance, {jenis}")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "08_permutation_importance.png", dpi=150)
plt.show()
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
