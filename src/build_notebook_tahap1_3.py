from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 1-3 NF-UNSW-NB15-v3.ipynb"
OUT.parent.mkdir(exist_ok=True)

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
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sklearn.set_config(working_memory=256)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)

DATA_DIR = Path("../data")
CSV = DATA_DIR / "NF-UNSW-NB15-v3.csv"
SPLIT_DIR = DATA_DIR / "split"
MODEL_DIR = Path("../models/tahap3")
RESULT_DIR = Path("../results")
for d in [SPLIT_DIR, MODEL_DIR, RESULT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TARGET = "Attack"
LABEL = "Label"
DIBUANG = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]
KATEGORI = ["PROTOCOL", "L7_PROTO"]
N_BENIGN_LATIH = 200_000
CHUNK = 250_000

header = pd.read_csv(CSV, nrows=0).columns.tolist()
FITUR = [c for c in header if c not in DIBUANG + [LABEL, TARGET]]
NUMERIK = [c for c in FITUR if c not in KATEGORI]
print("Jumlah kolom CSV:", len(header))
print("Jumlah fitur model:", len(FITUR), "| kategori:", len(KATEGORI), "| numerik:", len(NUMERIK))
''')

md("""
**2. Tahap 1: Kenali data**

Data dibaca per potongan 250.000 baris supaya hemat memori. Di setiap potongan dihitung jumlah tiap kelas, nilai kosong dan tak hingga, serta sidik baris (hash) untuk mencari duplikat dan baris ambigu. Duplikat dan baris ambigu dihitung pada 47 fitur yang nanti dipakai model.
""")

code(r'''
n_baris = 0
kelas = pd.Series(dtype="int64")
kosong = pd.Series(0, index=header, dtype="int64")
tak_hingga = pd.Series(0, index=FITUR, dtype="int64")
hash_fitur, hash_baris, target_semua = [], [], []
waktu_min, waktu_maks = np.inf, -np.inf

t0 = time.perf_counter()
for df in pd.read_csv(CSV, chunksize=CHUNK, low_memory=False):
    n_baris += len(df)
    kelas = kelas.add(df[TARGET].value_counts(), fill_value=0)
    kosong += df.isna().sum()
    tak_hingga += np.isinf(df[FITUR].astype("float64")).sum()
    waktu_min = min(waktu_min, df["FLOW_START_MILLISECONDS"].min())
    waktu_maks = max(waktu_maks, df["FLOW_END_MILLISECONDS"].max())
    hash_fitur.append(pd.util.hash_pandas_object(df[FITUR], index=False).values)
    hash_baris.append(pd.util.hash_pandas_object(df[FITUR + [TARGET]], index=False).values)
    target_semua.append(df[TARGET].values)

hf = np.concatenate(hash_fitur)
hb = np.concatenate(hash_baris)
y_semua = np.concatenate(target_semua)
del hash_fitur, hash_baris, target_semua
kelas = kelas.astype(int).sort_values(ascending=False)
CLASSES = kelas.index.tolist()
print(f"Dibaca {n_baris:,} baris dalam {time.perf_counter() - t0:.0f} detik")
print("Rentang waktu rekaman (UTC):", pd.to_datetime(waktu_min, unit="ms"), "sampai", pd.to_datetime(waktu_maks, unit="ms"))

masalah = pd.DataFrame({"kosong": kosong.reindex(FITUR), "tak_hingga": tak_hingga})
display(masalah[(masalah > 0).any(axis=1)])
''')

code(r'''
duplikat = pd.Series(hb).duplicated().values
grup = pd.DataFrame({"hf": hf, "y": y_semua})
ambigu = grup["hf"].map(grup.groupby("hf")["y"].nunique()).values > 1
unik = grup[~duplikat]
ambigu_unik = unik["hf"].map(unik.groupby("hf")["y"].nunique()).values > 1


def batas_atas(frame):
    return frame.groupby(["hf", "y"]).size().groupby(level=0).max().sum() / len(frame)


distribusi = pd.DataFrame({
    "jumlah": kelas,
    "persen": (100 * kelas / n_baris).round(3),
    "duplikat": pd.Series(duplikat).groupby(y_semua).sum().reindex(CLASSES),
    "ambigu": pd.Series(ambigu).groupby(y_semua).sum().reindex(CLASSES),
    "sisa_tanpa_duplikat": unik.groupby("y").size().reindex(CLASSES),
})
distribusi["persen_ambigu"] = (100 * distribusi["ambigu"] / distribusi["jumlah"]).round(2)
distribusi.index.name = "kelas"
display(distribusi)

ringkasan_data = pd.Series({
    "jumlah baris": f"{n_baris:,}",
    "baris duplikat (fitur dan label sama)": f"{duplikat.sum():,} ({100 * duplikat.mean():.2f}%)",
    "baris setelah hapus duplikat": f"{(~duplikat).sum():,}",
    "baris ambigu, data asli": f"{ambigu.sum():,} ({100 * ambigu.mean():.2f}%)",
    "baris ambigu, setelah hapus duplikat": f"{ambigu_unik.sum():,} ({100 * ambigu_unik.mean():.2f}%)",
    "batas atas akurasi, data asli": f"{100 * batas_atas(grup):.2f}%",
    "batas atas akurasi, setelah hapus duplikat": f"{100 * batas_atas(unik):.2f}%",
    "rasio Benign : Worms": f"{kelas.max() / kelas.min():,.0f} : 1",
})
display(ringkasan_data.to_frame("nilai"))
distribusi.to_csv(RESULT_DIR / "01_distribusi_kelas.csv")
''')

code(r'''
fig, ax = plt.subplots(figsize=(9, 4.8))
urut = kelas.sort_values()
warna = [(0.757, 0.016, 0.016) if k == "Benign" else (0.357, 0.420, 0.498) for k in urut.index]
bar = ax.barh(urut.index, urut.values, color=warna)
ax.set_xscale("log")
ax.set_xlabel("Jumlah baris (skala log)")
ax.set_title("Distribusi kelas NF-UNSW-NB15-v3")
for b, v in zip(bar, urut.values):
    ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", fontsize=9)
ax.set_xlim(right=urut.max() * 6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "01_distribusi_kelas.png", dpi=150)
plt.show()
''')

md("""
**3. Tahap 2: Bersihkan dan bagi data**

Urutan langkahnya:

1. Kolom yang bisa dihafal model dibuang: IP sumber dan tujuan, port sumber, waktu mulai dan selesai, serta `DNS_QUERY_ID`. `DNS_QUERY_ID` adalah nomor transaksi 16 bit yang dipakai untuk mencocokkan query DNS dengan balasannya (RFC 1035), dan nilainya dianjurkan acak demi keamanan (RFC 5452), sehingga tidak membawa makna tentang jenis trafik. Informasi bahwa sebuah aliran adalah DNS tetap ada di port tujuan dan `DNS_QUERY_TYPE`.
2. Kolom `Label` dan `Attack` dipisahkan dari fitur. Targetnya `Attack`.
3. Baris duplikat (fitur dan label sama) dihapus.
4. Data dibagi 70% latih, 15% validasi, dan 15% uji secara stratified dengan `random_state = 42`.
5. Baris Benign dikurangi menjadi 200.000 hanya di data latih. Validasi dan uji tetap memakai proporsi asli.
6. Preprocessing dipelajari dari data latih saja, lalu diterapkan ke validasi dan uji.

Pembagian dilakukan pada nomor baris terlebih dahulu, lalu CSV dibaca sekali lagi dan setiap baris langsung dimasukkan ke bagiannya. Dengan cara ini seluruh data tidak perlu dimuat ke memori sekaligus.
""")

code(r'''
idx_unik = np.where(~duplikat)[0]
y_unik = y_semua[idx_unik]
idx_latih, idx_sisa = train_test_split(idx_unik, test_size=0.30, stratify=y_unik, random_state=SEED)
idx_val, idx_uji = train_test_split(idx_sisa, test_size=0.50, stratify=y_semua[idx_sisa], random_state=SEED)

rng = np.random.default_rng(SEED)
benign_latih = idx_latih[y_semua[idx_latih] == "Benign"]
benign_dibuang = rng.choice(benign_latih, size=len(benign_latih) - N_BENIGN_LATIH, replace=False)
idx_latih_akhir = np.setdiff1d(idx_latih, benign_dibuang)

bagian = np.full(n_baris, -1, dtype=np.int8)
bagian[idx_latih_akhir] = 0
bagian[idx_val] = 1
bagian[idx_uji] = 2
np.savez_compressed(SPLIT_DIR / "indeks_split.npz", latih=idx_latih_akhir, validasi=idx_val, uji=idx_uji)

tabel_split = pd.DataFrame({
    "latih_sebelum_dikurangi": pd.Series(y_semua[idx_latih]).value_counts(),
    "latih": pd.Series(y_semua[idx_latih_akhir]).value_counts(),
    "validasi": pd.Series(y_semua[idx_val]).value_counts(),
    "uji": pd.Series(y_semua[idx_uji]).value_counts(),
}).reindex(CLASSES)
tabel_split.loc["Total"] = tabel_split.sum()
display(tabel_split)
del hf, hb, grup, unik
''')

code(r'''
potongan = {0: [], 1: [], 2: []}
posisi = 0
for df in pd.read_csv(CSV, chunksize=CHUNK, usecols=FITUR + [TARGET], low_memory=False):
    b = bagian[posisi:posisi + len(df)]
    posisi += len(df)
    df = df[FITUR + [TARGET]]
    df[FITUR] = df[FITUR].astype("float32")
    for k in potongan:
        potongan[k].append(df[b == k])

latih, validasi, uji = (pd.concat(potongan[k], ignore_index=True) for k in [0, 1, 2])
del potongan
for nama, frame in [("latih", latih), ("validasi", validasi), ("uji", uji)]:
    frame.to_parquet(SPLIT_DIR / f"{nama}.parquet", index=False)
    print(f"{nama:9s}: {len(frame):,} baris")
''')

md("""
Preprocessing yang sama dipakai untuk semua model:

- `PROTOCOL` dan `L7_PROTO` adalah kode, jadi diperlakukan sebagai kategori dengan one-hot encoding. Kategori yang muncul kurang dari 100 kali di data latih digabung menjadi satu kategori "jarang".
- Kolom kode lain seperti port tujuan, TCP flags, dan tipe ICMP tetap numerik, karena one-hot untuk puluhan ribu nilai port akan membuat fitur meledak.
- Nilai tak hingga diubah menjadi kosong, lalu semua nilai kosong diisi median data latih.
- Semua fitur numerik bernilai nol atau positif dan sangat menceng (misalnya jumlah byte dari 1 sampai 27 juta), jadi ditransformasi dengan log(1 + x), lalu distandarkan.
""")

code(r'''
for frame in [latih, validasi, uji]:
    frame[FITUR] = frame[FITUR].replace([np.inf, -np.inf], np.nan)

print("Nilai minimum fitur numerik di data latih:", float(latih[NUMERIK].min().min()))

preprocessor = ColumnTransformer([
    ("kategori", Pipeline([
        ("isi", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False)),
    ]), KATEGORI),
    ("numerik", Pipeline([
        ("isi", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("skala", StandardScaler()),
    ]), NUMERIK),
])

X_latih = preprocessor.fit_transform(latih[FITUR]).astype("float32")
X_val = preprocessor.transform(validasi[FITUR]).astype("float32")
X_uji = preprocessor.transform(uji[FITUR]).astype("float32")
NAMA_FITUR = preprocessor.get_feature_names_out().tolist()

KELAS_URUT = sorted(CLASSES)
peta = {k: i for i, k in enumerate(KELAS_URUT)}
y_latih = latih[TARGET].map(peta).values
y_val = validasi[TARGET].map(peta).values
y_uji = uji[TARGET].map(peta).values
BENIGN = peta["Benign"]

joblib.dump({"preprocessor": preprocessor, "fitur_input": FITUR, "kelas": KELAS_URUT}, MODEL_DIR / "preprocessor.joblib")
np.savez_compressed(SPLIT_DIR / "siap_model.npz", X_latih=X_latih, y_latih=y_latih, X_val=X_val, y_val=y_val, X_uji=X_uji, y_uji=y_uji)
print("Ukuran data siap model:", X_latih.shape, X_val.shape, X_uji.shape)
print("Jumlah fitur setelah one-hot:", len(NAMA_FITUR))
del latih, validasi, uji
''')

md("""
**4. Tahap 3: Latih 10 metode dengan pengaturan awal**

Semua metode dilatih pada data latih yang sama dan dinilai di data validasi. Data uji belum disentuh. Pengaturan awal memakai bawaan library, dengan dua pengecualian: Logistic Regression diberi `max_iter = 1000` supaya konvergen, dan neural network memakai konfigurasi dasar yang ditulis di sel masing-masing. Neural network memakai early stopping dengan 10% potongan dari data latih, bukan dari data validasi.

Metrik yang dicatat: macro-F1 (utama), akurasi, weighted-F1, false alarm rate (porsi Benign yang dianggap serangan), lama latih, dan lama prediksi.
""")

code(r'''
hasil = []
f1_per_kelas = {}


def catat(nama, kelompok, pred, detik_latih, detik_prediksi, catatan=""):
    benign = y_val == BENIGN
    hasil.append({
        "model": nama,
        "kelompok": kelompok,
        "macro_F1": f1_score(y_val, pred, average="macro"),
        "akurasi": accuracy_score(y_val, pred),
        "weighted_F1": f1_score(y_val, pred, average="weighted"),
        "FAR": float((pred[benign] != BENIGN).mean()),
        "detik_latih": round(detik_latih, 1),
        "detik_prediksi_val": round(detik_prediksi, 1),
        "catatan": catatan,
    })
    f1_per_kelas[nama] = f1_score(y_val, pred, average=None, labels=range(len(KELAS_URUT)))
    print(f"{nama:24s} macro-F1 {hasil[-1]['macro_F1']:.4f} | akurasi {hasil[-1]['akurasi']:.4f} | latih {detik_latih:.0f} dtk")


def latih_sklearn(nama, kelompok, model, file, catatan=""):
    t = time.perf_counter()
    model.fit(X_latih, y_latih)
    detik_latih = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(X_val)
    detik_prediksi = time.perf_counter() - t
    joblib.dump(model, MODEL_DIR / file, compress=3)
    catat(nama, kelompok, np.asarray(pred).ravel(), detik_latih, detik_prediksi, catatan)
    return model
''')

code(r'''
model_klasik = [
    ("Logistic Regression", "Dasar", LogisticRegression(max_iter=1000, random_state=SEED), "01_logistic_regression.joblib", "max_iter=1000"),
    ("kNN", "Dasar", KNeighborsClassifier(n_jobs=-1), "02_knn.joblib", ""),
    ("Decision Tree", "Dasar", DecisionTreeClassifier(random_state=SEED), "03_decision_tree.joblib", ""),
    ("Random Forest", "Ensemble", RandomForestClassifier(n_jobs=-1, random_state=SEED), "04_random_forest.joblib", ""),
    ("Extra Trees", "Ensemble", ExtraTreesClassifier(n_jobs=-1, random_state=SEED), "05_extra_trees.joblib", ""),
    ("XGBoost", "Ensemble", XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED), "06_xgboost.joblib", ""),
    ("LightGBM", "Ensemble", lgb.LGBMClassifier(n_jobs=-1, random_state=SEED, verbose=-1), "07_lightgbm.joblib", ""),
]
for nama, kelompok, model, file, catatan in model_klasik:
    latih_sklearn(nama, kelompok, model, file, catatan)
    del model
''')

md("""
Tiga metode berikutnya memakai PyTorch. Semua dilatih dengan optimizer Adam (learning rate 0,001), batch 512, maksimal 30 epoch, dan berhenti kalau loss di potongan early stopping tidak membaik selama 3 epoch. Bobot terbaik dikembalikan setelah pelatihan.

- **MLP:** dua hidden layer (128 dan 64 neuron) dengan ReLU dan dropout 0,1.
- **CNN-LSTM:** fitur dibaca sebagai deret satu kanal. Conv1D (32 filter, kernel 3) dan max pooling menangkap pola antar fitur yang berdekatan, lalu LSTM (64 unit) membaca urutannya. Urutan fitur ini buatan, bukan urutan waktu.
- **Autoencoder + XGBoost:** autoencoder dilatih merekonstruksi fitur, lalu bagian encoder meringkas fitur menjadi representasi kecil yang diklasifikasikan XGBoost bawaan. Ukuran ringkasan dipilih dari 8, 16, dan 32 berdasarkan macro-F1 validasi, lalu dikunci.
""")

code(r'''
i_fit, i_es = train_test_split(np.arange(len(y_latih)), test_size=0.10, stratify=y_latih, random_state=SEED)
D = X_latih.shape[1]
K = len(KELAS_URUT)


def ke_tensor(X):
    return torch.from_numpy(np.ascontiguousarray(X))


def latih_torch(model, X_fit, t_fit, X_es, t_es, loss_fn, max_epoch=30, sabar=3, batch=512):
    torch.manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xf, Tf, Xe, Te = ke_tensor(X_fit), torch.as_tensor(t_fit), ke_tensor(X_es), torch.as_tensor(t_es)
    terbaik, bobot_terbaik, tanpa_perbaikan, riwayat = np.inf, None, 0, []
    for epoch in range(max_epoch):
        model.train()
        urutan = torch.randperm(len(Xf))
        for i in range(0, len(Xf), batch):
            j = urutan[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xf[j]), Tf[j])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss_es = float(sum(loss_fn(model(Xe[i:i + 8192]), Te[i:i + 8192]) * len(Xe[i:i + 8192]) for i in range(0, len(Xe), 8192)) / len(Xe))
        riwayat.append(loss_es)
        if loss_es < terbaik - 1e-5:
            terbaik, tanpa_perbaikan = loss_es, 0
            bobot_terbaik = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            tanpa_perbaikan += 1
            if tanpa_perbaikan >= sabar:
                break
    model.load_state_dict(bobot_terbaik)
    model.eval()
    return len(riwayat)


def keluaran_torch(model, X, batch=8192):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(ke_tensor(X[i:i + batch])) for i in range(0, len(X), batch)]).numpy()


def simpan_torch(model, file, contoh_dim):
    model.eval()
    torch.save(model.state_dict(), MODEL_DIR / f"{file}_state_dict.pt")
    torch.jit.trace(model, torch.zeros(2, contoh_dim)).save(str(MODEL_DIR / f"{file}_torchscript.pt"))


class MLP(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, k))

    def forward(self, x):
        return self.net(x)


class CNNLSTM(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(64, k)

    def forward(self, x):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)
        _, (h_akhir, _) = self.lstm(h)
        return self.out(self.drop(h_akhir[-1]))


class Autoencoder(nn.Module):
    def __init__(self, d, kode):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, kode))
        self.decoder = nn.Sequential(nn.Linear(kode, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x):
        return self.decoder(self.encoder(x))
''')

code(r'''
ce = nn.CrossEntropyLoss()
for nama, kelompok, model, file in [
    ("MLP", "Neural network", MLP(D, K), "08_mlp"),
    ("CNN-LSTM", "Hybrid", CNNLSTM(K), "09_cnn_lstm"),
]:
    t = time.perf_counter()
    n_epoch = latih_torch(model, X_latih[i_fit], y_latih[i_fit], X_latih[i_es], y_latih[i_es], ce)
    detik_latih = time.perf_counter() - t
    t = time.perf_counter()
    pred = keluaran_torch(model, X_val).argmax(1)
    detik_prediksi = time.perf_counter() - t
    simpan_torch(model, file, D)
    catat(nama, kelompok, pred, detik_latih, detik_prediksi, f"{n_epoch} epoch")
''')

code(r'''
mse = nn.MSELoss()
pilihan_kode = []
for kode in [8, 16, 32]:
    t = time.perf_counter()
    ae = Autoencoder(D, kode)
    n_epoch = latih_torch(ae, X_latih[i_fit], X_latih[i_fit], X_latih[i_es], X_latih[i_es], mse)
    Z_latih = keluaran_torch(ae.encoder, X_latih)
    Z_val = keluaran_torch(ae.encoder, X_val)
    xgb_ae = XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED).fit(Z_latih, y_latih)
    detik_latih = time.perf_counter() - t
    t = time.perf_counter()
    pred = xgb_ae.predict(keluaran_torch(ae.encoder, X_val))
    detik_prediksi = time.perf_counter() - t
    skor = f1_score(y_val, pred, average="macro")
    pilihan_kode.append({"ukuran_ringkasan": kode, "macro_F1_val": skor, "epoch_autoencoder": n_epoch, "detik_latih": round(detik_latih, 1)})
    if skor >= max(p["macro_F1_val"] for p in pilihan_kode):
        terbaik_ae = (kode, ae, xgb_ae, pred, detik_latih, detik_prediksi, n_epoch)

display(pd.DataFrame(pilihan_kode).round(4))
kode, ae, xgb_ae, pred, detik_latih, detik_prediksi, n_epoch = terbaik_ae
simpan_torch(ae.encoder, "10_autoencoder_xgboost_encoder", D)
joblib.dump({"ukuran_ringkasan": kode, "xgboost": xgb_ae}, MODEL_DIR / "10_autoencoder_xgboost_xgb.joblib", compress=3)
catat("Autoencoder + XGBoost", "Hybrid", pred, detik_latih, detik_prediksi, f"ringkasan {kode} dimensi, autoencoder {n_epoch} epoch")
''')

md("**5. Hasil Tahap 3 di data validasi**")

code(r'''
tabel_hasil = pd.DataFrame(hasil).sort_values("macro_F1", ascending=False).reset_index(drop=True)
tabel_hasil.index = tabel_hasil.index + 1
tabel_hasil.to_csv(RESULT_DIR / "03_hasil_tahap3_validasi.csv", index_label="peringkat")
display(tabel_hasil.round(4))

tabel_f1_kelas = pd.DataFrame(f1_per_kelas, index=KELAS_URUT).T.loc[tabel_hasil["model"]]
tabel_f1_kelas.to_csv(RESULT_DIR / "03_f1_per_kelas_validasi.csv", index_label="model")
display(tabel_f1_kelas.round(3))
''')

code(r'''
fig, ax = plt.subplots(figsize=(9, 5))
urut = tabel_hasil.sort_values("macro_F1")
warna = [(0.757, 0.016, 0.016) if k == "Hybrid" else (0.357, 0.420, 0.498) for k in urut["kelompok"]]
bar = ax.barh(urut["model"], 100 * urut["macro_F1"], color=warna)
for b, v in zip(bar, 100 * urut["macro_F1"]):
    ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f}".replace(".", ","), va="center", fontsize=9)
ax.set_xlabel("Macro-F1 validasi (%)")
ax.set_title("Tahap 3: 10 metode dengan pengaturan awal (merah = hybrid)")
ax.set_xlim(0, 105)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RESULT_DIR / "03_macro_f1_validasi.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(tabel_f1_kelas.values, cmap="Reds", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(K), KELAS_URUT, rotation=35, ha="right")
ax.set_yticks(range(len(tabel_f1_kelas)), tabel_f1_kelas.index)
for i in range(tabel_f1_kelas.shape[0]):
    for j in range(K):
        v = tabel_f1_kelas.values[i, j]
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
ax.set_title("F1 per kelas di data validasi")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()
fig.savefig(RESULT_DIR / "03_f1_per_kelas_validasi.png", dpi=150)
plt.show()
''')

code(r'''
file_model = sorted(p for p in MODEL_DIR.iterdir() if p.is_file())
display(pd.DataFrame({"file": [p.name for p in file_model], "ukuran_MB": [round(p.stat().st_size / 1e6, 2) for p in file_model]}))
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, OUT)

pagar = [i for i, c in enumerate(cells) if "#" in c["source"]]
print("Sel yang masih punya tanda pagar:", pagar)
print("Notebook ditulis:", OUT)
