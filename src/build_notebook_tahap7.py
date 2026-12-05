from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 7 NF-UNSW-NB15-v3.ipynb"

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
**1. Import library dan prediksi data uji dari Tahap 6**

Tahap 7 tidak melatih ulang model. Semua analisis memakai prediksi data uji yang disimpan di Tahap 6 (`results/06_prediksi_uji.npz`).

Model yang dianalisis ditetapkan dari data validasi sebelum data uji dibuka, supaya data uji tidak ikut dipakai untuk memilih (Cawley & Talbot, 2010):

- **Tiga model terbaik setelah tuning**, yaitu konfigurasi dengan macro-F1 validasi tertinggi untuk tiap model: Random Forest GridSearch, Extra Trees TPE, dan XGBoost TPE.
- **Dua model hybrid** versi Tahap 3: CNN-LSTM dan Autoencoder + XGBoost.
- **Dua pembanding** yang hanya dipakai di bagian 7: XGBoost bawaan (pembanding Autoencoder + XGBoost) dan MLP (pembanding CNN-LSTM).
""")

code(r'''
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

SEED = 42
DATA_DIR = Path("../data")
RESULT_DIR = Path("../results")
KELAS = joblib.load(Path("../models") / "tahap3" / "preprocessor.joblib")["kelas"]
K = len(KELAS)

simpanan = np.load(RESULT_DIR / "06_prediksi_uji.npz")
y_uji = simpanan["y_uji"]
prediksi = {str(n): simpanan[f"p{i:02d}"] for i, n in enumerate(simpanan["nama"])}

LIMA = {"Random Forest": "Random Forest | GridSearch", "Extra Trees": "Extra Trees | TPE", "XGBoost": "XGBoost | TPE",
        "CNN-LSTM": "CNN-LSTM | Tahap 3 (bawaan)", "Autoencoder + XGBoost": "Autoencoder + XGBoost | Tahap 3 (bawaan)"}
PEMBANDING = {"XGBoost bawaan": "XGBoost | Tahap 3 (bawaan)", "MLP": "MLP | Tahap 3 (bawaan)"}
pred = {k: prediksi[v] for k, v in {**LIMA, **PEMBANDING}.items()}
TIGA = ["Random Forest", "Extra Trees", "XGBoost"]
salah = {k: pred[k] != y_uji for k in pred}

ringkas = pd.DataFrame({"macro_F1_uji": {k: f1_score(y_uji, pred[k], average="macro", labels=range(K)) for k in pred},
                        "jumlah_salah": {k: int(salah[k].sum()) for k in pred},
                        "salah_selain_Benign": {k: int((salah[k] & (y_uji != KELAS.index("Benign"))).sum()) for k in pred}})
print("Jumlah baris uji:", len(y_uji))
display(ringkas.round(4))
''')

md("""
**2. Tandai baris uji yang labelnya ambigu**

Baris ambigu adalah baris yang nilai semua fiturnya sama persis dengan baris lain, tetapi labelnya berbeda. Untuk baris seperti ini, model apa pun pasti salah di salah satunya karena inputnya identik.

Penandaannya mengulang cara Tahap 1: CSV dibaca per potongan, setiap baris di-hash dari kolom fitur, duplikat (fitur dan label sama) dibuang, lalu baris ditandai ambigu kalau hash fiturnya muncul dengan lebih dari satu label di data tanpa duplikat. Baris uji diambil dari nomor baris yang disimpan di Tahap 2 (`data/split/indeks_split.npz`). Urutan baris di data uji sama dengan urutan nomor baris di CSV, karena data uji disusun sambil membaca CSV dari atas ke bawah. Hasilnya dicek ulang: jumlah baris ambigu harus sama dengan Tahap 1 (2.374) dan label hasil pencocokan harus sama dengan label data uji.
""")

code(r'''
CSV = DATA_DIR / "NF-UNSW-NB15-v3.csv"
TARGET = "Attack"
DIBUANG = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]
header = pd.read_csv(CSV, nrows=0).columns.tolist()
FITUR = [c for c in header if c not in DIBUANG + ["Label", TARGET]]

t = time.perf_counter()
hash_fitur, hash_baris, label = [], [], []
for df in pd.read_csv(CSV, chunksize=250_000, low_memory=False):
    hash_fitur.append(pd.util.hash_pandas_object(df[FITUR], index=False).values)
    hash_baris.append(pd.util.hash_pandas_object(df[FITUR + [TARGET]], index=False).values)
    label.append(df[TARGET].values)
hf, hb, label = np.concatenate(hash_fitur), np.concatenate(hash_baris), np.concatenate(label)
del hash_fitur, hash_baris
print(f"CSV dibaca dalam {time.perf_counter() - t:.0f} detik")

unik = ~pd.Series(hb).duplicated().values
grup = pd.DataFrame({"hf": hf[unik], "y": label[unik]})
jumlah_label = grup.groupby("hf")["y"].nunique()
ambigu_unik = grup["hf"].map(jumlah_label).values > 1
print("Baris ambigu setelah hapus duplikat:", int(ambigu_unik.sum()), "(Tahap 1: 2.374)")

idx_uji = np.sort(np.load(DATA_DIR / "split" / "indeks_split.npz")["uji"])
label_uji_csv = pd.Series(label[idx_uji]).map({k: i for i, k in enumerate(KELAS)}).values
print("Label hasil pencocokan sama dengan data uji:", bool((label_uji_csv == y_uji).all()))
hf_uji = hf[idx_uji]
ambigu = pd.Series(hf_uji).map(jumlah_label).values > 1
del hf, hb, label, grup

print("Baris uji yang ambigu:", int(ambigu.sum()), f"({100 * ambigu.mean():.2f}%)")
display(pd.DataFrame({"jumlah_baris": np.bincount(y_uji, minlength=K), "ambigu": np.bincount(y_uji[ambigu], minlength=K)}, index=KELAS)
        .assign(persen_ambigu=lambda t: (100 * t["ambigu"] / t["jumlah_baris"]).round(2)).T)
''')

md("""
**3. Berapa kesalahan yang berasal dari baris ambigu**

Untuk tiap model dihitung berapa kesalahan yang jatuh di baris ambigu. Sebagai patokan, dihitung juga jumlah kesalahan minimal yang pasti terjadi di data uji: di setiap kelompok baris uji dengan fitur identik, tebakan terbaik adalah label terbanyak, jadi baris dengan label lain pasti salah. Ini prinsip yang sama dengan batas atas akurasi di Tahap 1.
""")

code(r'''
kelompok = pd.DataFrame({"hf": hf_uji, "y": y_uji})
pasti_salah = int(len(kelompok) - kelompok.groupby(["hf", "y"]).size().groupby(level=0).max().sum())
pasti_salah_kelas = (kelompok.assign(n=1).groupby(["hf", "y"])["n"].sum().reset_index()
                     .assign(maks=lambda t: t.groupby("hf")["n"].transform("max"))
                     .assign(rank=lambda t: t.groupby("hf")["n"].rank(method="first", ascending=False)))
pasti_salah_kelas = pasti_salah_kelas[pasti_salah_kelas["rank"] > 1].groupby("y")["n"].sum().reindex(range(K), fill_value=0)

tabel_ambigu = pd.DataFrame({
    "jumlah_salah": {k: int(salah[k].sum()) for k in LIMA},
    "salah_di_baris_ambigu": {k: int((salah[k] & ambigu).sum()) for k in LIMA},
    "salah_selain_Benign": {k: int((salah[k] & (y_uji != KELAS.index("Benign"))).sum()) for k in LIMA},
    "salah_selain_Benign_di_baris_ambigu": {k: int((salah[k] & ambigu & (y_uji != KELAS.index("Benign"))).sum()) for k in LIMA},
})
tabel_ambigu["persen_salah_dari_ambigu"] = 100 * tabel_ambigu["salah_di_baris_ambigu"] / tabel_ambigu["jumlah_salah"]
tabel_ambigu["kesalahan_minimal_data_uji"] = pasti_salah
tabel_ambigu["persen_ambigu_yang_ditebak_salah"] = 100 * tabel_ambigu["salah_di_baris_ambigu"] / ambigu.sum()
tabel_ambigu.to_csv(RESULT_DIR / "07_kesalahan_label_ambigu.csv", index_label="model")
print("Kesalahan minimal yang pasti terjadi di data uji karena label ambigu:", pasti_salah)
display(pd.Series(pasti_salah_kelas.values, index=KELAS, name="kesalahan minimal per kelas").to_frame().T)
display(tabel_ambigu.round(2))

pasangan_ambigu = (kelompok[ambigu].groupby("hf")["y"].apply(lambda s: " / ".join(sorted({KELAS[i] for i in s})))
                   .value_counts().rename("jumlah_kelompok").to_frame())
display(pasangan_ambigu.head(10))
''')

md("""
**4. Pasangan kelas yang paling sering tertukar**

Dari confusion matrix tiap model diambil 8 pasangan (kelas sebenarnya → kelas tebakan) dengan jumlah kesalahan terbanyak. Persen dihitung dari jumlah baris kelas sebenarnya. Kolom "porsi ambigu" menunjukkan berapa persen kesalahan di pasangan itu jatuh di baris berlabel ambigu. Setelah itu dicek pasangan mana yang muncul di 8 besar kelima model, dan mana yang hanya muncul di satu model.
""")

code(r'''
n_kelas = np.bincount(y_uji, minlength=K)
baris = []
for m in LIMA:
    cm = confusion_matrix(y_uji, pred[m], labels=range(K))
    np.fill_diagonal(cm, 0)
    for a, b in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:8], cm.shape)):
        pilih = (y_uji == a) & (pred[m] == b)
        baris.append({"model": m, "sebenarnya": KELAS[a], "ditebak": KELAS[b], "jumlah": int(cm[a, b]),
                      "persen_dari_kelas": 100 * cm[a, b] / n_kelas[a], "porsi_ambigu": 100 * ambigu[pilih].mean()})
tertukar = pd.DataFrame(baris)
tertukar.to_csv(RESULT_DIR / "07_pasangan_tertukar.csv", index=False)
display(tertukar.round(2))

tertukar["pasangan"] = tertukar["sebenarnya"] + " → " + tertukar["ditebak"]
muncul = tertukar.pivot_table(index="pasangan", columns="model", values="jumlah", aggfunc="sum")[list(LIMA)]
muncul["muncul_di_berapa_model"] = muncul.notna().sum(1)
muncul = muncul.sort_values(["muncul_di_berapa_model", "Random Forest"], ascending=False)
muncul.to_csv(RESULT_DIR / "07_pasangan_tertukar_antar_model.csv")
display(muncul)
''')

md("""
**5. Irisan kesalahan antar model**

Untuk tiga model terbaik setelah tuning, setiap baris uji dikelompokkan menurut model mana saja yang salah menebaknya. Baris yang salah di ketiga model menunjukkan bagian data yang sulit untuk semua model. Baris yang hanya salah di satu model menunjukkan kelemahan khas model itu, dan dipakai lagi di Tahap 8. Tabel kedua merinci per kelas.
""")

code(r'''
kombinasi = {}
for i in range(1, 8):
    pakai = [TIGA[j] for j in range(3) if i >> j & 1]
    lain = [m for m in TIGA if m not in pakai]
    maska = np.logical_and.reduce([salah[m] for m in pakai]) & ~np.logical_or.reduce([salah[m] for m in lain] if lain else [np.zeros(len(y_uji), bool)])
    kombinasi[" + ".join(pakai)] = maska
irisan = pd.DataFrame({"jumlah_baris": {k: int(v.sum()) for k, v in kombinasi.items()},
                       "di_baris_ambigu": {k: int((v & ambigu).sum()) for k, v in kombinasi.items()}})
irisan["persen_ambigu"] = 100 * irisan["di_baris_ambigu"] / irisan["jumlah_baris"]
irisan = irisan.sort_values("jumlah_baris", ascending=False)
irisan.to_csv(RESULT_DIR / "07_irisan_kesalahan.csv", index_label="salah_di")
display(irisan.round(2))

semua_salah = np.logical_and.reduce([salah[m] for m in TIGA])
per_kelas_irisan = pd.DataFrame({
    "jumlah_baris": n_kelas,
    "salah_di_ketiga": np.bincount(y_uji[semua_salah], minlength=K),
    **{f"hanya_{m}": np.bincount(y_uji[kombinasi[m]], minlength=K) for m in TIGA},
}, index=KELAS)
per_kelas_irisan["persen_salah_di_ketiga"] = 100 * per_kelas_irisan["salah_di_ketiga"] / per_kelas_irisan["jumlah_baris"]
per_kelas_irisan.to_csv(RESULT_DIR / "07_irisan_kesalahan_per_kelas.csv", index_label="kelas")
display(per_kelas_irisan.round(2))

fig, ax = plt.subplots(figsize=(9, 4))
urut = irisan.iloc[::-1]
ax.barh(urut.index, urut["jumlah_baris"], color=(0.357, 0.420, 0.498))
ax.barh(urut.index, urut["di_baris_ambigu"], color=(0.757, 0.016, 0.016), label="di baris berlabel ambigu")
for yi, v in enumerate(urut["jumlah_baris"]):
    ax.text(v + 20, yi, f"{v:,}".replace(",", "."), va="center", fontsize=8)
ax.set_xlabel("Jumlah baris uji yang salah ditebak")
ax.set_title("Irisan kesalahan tiga model terbaik setelah tuning")
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "07_irisan_kesalahan.png", dpi=150)
plt.show()
''')

md("""
**6. Kesalahan di kelas kecil dalam jumlah baris**

Worms, Analysis, dan Shellcode punya sedikit baris di data uji, jadi persen bisa menyesatkan. Contohnya, di Worms yang hanya 22 baris, satu baris salah sudah menggeser recall sekitar 4,5 poin persen. Tabel berikut menulis jumlah baris yang benar, yang salah, dan ke kelas mana baris yang salah itu ditebak.
""")

code(r'''
KECIL = ["Worms", "Analysis", "Shellcode"]
baris = []
for m in LIMA:
    for k in KECIL:
        i = KELAS.index(k)
        di_kelas = y_uji == i
        tebakan = pd.Series(pred[m][di_kelas & (pred[m] != i)]).map(dict(enumerate(KELAS))).value_counts()
        baris.append({"model": m, "kelas": k, "jumlah_baris": int(di_kelas.sum()), "benar": int((pred[m][di_kelas] == i).sum()),
                      "salah": int((pred[m][di_kelas] != i).sum()), "salah_di_baris_ambigu": int((di_kelas & salah[m] & ambigu).sum()),
                      "kelas_lain_yang_ditebak_sebagai_ini": int(((pred[m] == i) & ~di_kelas).sum()),
                      "salah_ditebak_sebagai": ", ".join(f"{a} {b}" for a, b in tebakan.items())})
kecil = pd.DataFrame(baris)
kecil.to_csv(RESULT_DIR / "07_kelas_kecil.csv", index=False)
display(kecil)
''')

md("""
**7. Kenapa model hybrid kalah**

Setiap model hybrid dibandingkan dengan model non-hybrid yang paling mirip:

- **Autoencoder + XGBoost vs XGBoost bawaan.** Keduanya memakai XGBoost dengan pengaturan bawaan. Bedanya hanya input: 77 fitur asli atau 16 angka ringkasan dari encoder. Jadi selisihnya menunjukkan pengaruh peringkasan oleh autoencoder.
- **CNN-LSTM vs MLP.** Keduanya neural network yang dilatih dengan data, optimizer, batch, dan early stopping yang sama. Selisihnya menunjukkan apakah lapisan CNN dan LSTM menambah sesuatu pada data tabel yang urutan fiturnya buatan.

Selisih macro-F1 tiap pasangan diuji dengan paired bootstrap 10.000 kali seperti di Tahap 6 (Berg-Kirkpatrick et al., 2012), lalu p-value dikoreksi Holm untuk 2 pasangan. F1 per kelas dan pasangan kelas tertukar dibandingkan untuk melihat di kelas mana selisihnya terjadi.

Rencana awal menghitung galat rekonstruksi autoencoder per kelas tidak bisa dikerjakan, karena di Tahap 3 hanya bagian encoder yang disimpan. Sebagai gantinya, dicek apakah baris dari kelas berbeda menjadi lebih sulit dipisahkan setelah diringkas, lewat pasangan kelas yang makin sering tertukar.
""")

code(r'''
def macro_f1_dari_bobot(c, w):
    cm = np.bincount(c, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    penyebut = cm.sum(0) + cm.sum(1)
    return np.mean(np.divide(2 * tp, penyebut, out=np.zeros(K), where=penyebut > 0))


PASANGAN = [("Autoencoder + XGBoost", "XGBoost bawaan"), ("CNN-LSTM", "MLP")]
B = 10000
rng = np.random.default_rng(SEED)
kode = {m: y_uji * K + pred[m] for p in PASANGAN for m in p}
boot = {m: np.zeros(B) for m in kode}
for b in range(B):
    w = np.bincount(rng.integers(0, len(y_uji), len(y_uji)), minlength=len(y_uji)).astype(float)
    for m in kode:
        boot[m][b] = macro_f1_dari_bobot(kode[m], w)

baris = []
for hybrid, banding in PASANGAN:
    asli = f1_score(y_uji, pred[hybrid], average="macro", labels=range(K)) - f1_score(y_uji, pred[banding], average="macro", labels=range(K))
    d = boot[hybrid] - boot[banding]
    unggul = d if asli > 0 else -d
    baris.append({"hybrid": hybrid, "pembanding": banding, "selisih_hybrid_min_pembanding": asli,
                  "ci95_bawah": np.percentile(d, 2.5), "ci95_atas": np.percentile(d, 97.5),
                  "p_value": (unggul > 2 * abs(asli)).mean()})
uji_hybrid = pd.DataFrame(baris)
urut = uji_hybrid["p_value"].sort_values().index
holm = np.maximum.accumulate([(len(urut) - i) * uji_hybrid.loc[j, "p_value"] for i, j in enumerate(urut)])
uji_hybrid.loc[urut, "p_holm"] = np.minimum(holm, 1)
uji_hybrid.to_csv(RESULT_DIR / "07_uji_hybrid_vs_pembanding.csv", index=False)
display(uji_hybrid.round(4))
''')

code(r'''
f1_kelas = pd.DataFrame({m: f1_score(y_uji, pred[m], average=None, labels=range(K)) for m in pred}, index=KELAS)
banding_kelas = pd.DataFrame({
    "XGBoost bawaan": f1_kelas["XGBoost bawaan"], "Autoencoder + XGBoost": f1_kelas["Autoencoder + XGBoost"],
    "selisih_AE": f1_kelas["Autoencoder + XGBoost"] - f1_kelas["XGBoost bawaan"],
    "MLP": f1_kelas["MLP"], "CNN-LSTM": f1_kelas["CNN-LSTM"], "selisih_CNN_LSTM": f1_kelas["CNN-LSTM"] - f1_kelas["MLP"],
    "jumlah_baris": n_kelas})
banding_kelas.to_csv(RESULT_DIR / "07_f1_per_kelas_hybrid.csv", index_label="kelas")
display(banding_kelas.round(3))

baris = []
for hybrid, banding in PASANGAN:
    ch = confusion_matrix(y_uji, pred[hybrid], labels=range(K))
    cb = confusion_matrix(y_uji, pred[banding], labels=range(K))
    d = ch - cb
    np.fill_diagonal(d, 0)
    for a, b in zip(*np.unravel_index(np.argsort(d, axis=None)[::-1][:6], d.shape)):
        baris.append({"hybrid": hybrid, "sebenarnya": KELAS[a], "ditebak": KELAS[b], "jumlah_di_hybrid": int(ch[a, b]),
                      "jumlah_di_pembanding": int(cb[a, b]), "tambahan_kesalahan": int(d[a, b])})
tambah = pd.DataFrame(baris)
tambah.to_csv(RESULT_DIR / "07_tambahan_kesalahan_hybrid.csv", index=False)
display(tambah)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, (kol, judul) in zip(axes, [("selisih_AE", "Autoencoder + XGBoost dikurangi XGBoost bawaan"), ("selisih_CNN_LSTM", "CNN-LSTM dikurangi MLP")]):
    v = banding_kelas[kol]
    ax.barh(KELAS, v, color=[(0.757, 0.016, 0.016) if x < 0 else (0.357, 0.420, 0.498) for x in v])
    for yi, x in enumerate(v):
        ax.text(x + (0.005 if x >= 0 else -0.005), yi, f"{x:+.2f}".replace(".", ","), va="center", ha="left" if x >= 0 else "right", fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(judul, fontsize=10)
    ax.set_xlabel("Selisih F1 di data uji")
    ax.set_xlim(-0.35, 0.35)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "07_selisih_f1_hybrid.png", dpi=150)
plt.show()
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, OUT)
print("Sel yang masih punya tanda pagar:", [i for i, c in enumerate(cells) if "#" in c["source"]])
print("Notebook ditulis:", OUT)
