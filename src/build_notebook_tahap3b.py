import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 3b GCN NF-UNSW-NB15-v3.ipynb"
UJI_KECIL = len(sys.argv) > 1 and sys.argv[1] == "kecil"
if UJI_KECIL:
    OUT = ROOT / "notebook" / "_uji_kecil_tahap3b.ipynb"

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

Tahap 3b menambahkan satu metode graph-based classification sesuai ketentuan UAS, yaitu Graph Convolutional Network (GCN) pada graf kemiripan fitur (graf kNN). Data, preprocessing, dan pembagian data sama persis dengan Tahap 3. Metode ini ditambahkan setelah pemilihan 3 terbaik dikunci, jadi tidak ikut tuning.
""")

code(r'''
import gc
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
sklearn.set_config(working_memory=256)
torch.set_num_threads(os.cpu_count())

SEED = 42
K_TETANGGA = 10
DATA_DIR = Path("../data/split")
MODEL_DIR = Path("../models")
RESULT_DIR = Path("../results")
SIMPAN = MODEL_DIR / "tahap3b"
SIMPAN.mkdir(parents=True, exist_ok=True)
UJI_KECIL = __UJI_KECIL__

data = np.load(DATA_DIR / "siap_model.npz")
X_latih, y_latih = data["X_latih"].astype(np.float32), data["y_latih"]
X_val, y_val = data["X_val"].astype(np.float32), data["y_val"]
X_uji, y_uji = data["X_uji"].astype(np.float32), data["y_uji"]
del data
info = joblib.load(MODEL_DIR / "tahap3" / "preprocessor.joblib")
KELAS = info["kelas"]
K = len(KELAS)
I_BENIGN = KELAS.index("Benign")
if UJI_KECIL:
    pilih = lambda n: np.random.default_rng(SEED).choice(n, size=min(n, 20000), replace=False)
    a, b, c = pilih(len(y_latih)), pilih(len(y_val)), pilih(len(y_uji))
    X_latih, y_latih, X_val, y_val, X_uji, y_uji = X_latih[a], y_latih[a], X_val[b], y_val[b], X_uji[c], y_uji[c]
print("Latih:", X_latih.shape, "| validasi:", X_val.shape, "| uji:", X_uji.shape)
''')

md("""
**2. Potongan early stopping dan graf kNN**

Potongan early stopping sama persis dengan neural network di Tahap 3: 10% data latih, stratified, `random_state = 42`. Sisanya (90%) adalah titik latih graf.

Graf dibangun mengikuti Iqbal (2026, Bagian 2.2):

- Setiap aliran adalah satu titik. Titik latih dihubungkan ke 10 titik latih terdekat menurut jarak Euclidean pada fitur hasil preprocessing, tanpa dirinya sendiri.
- Baris potongan early stopping, validasi, dan uji hanya dihubungkan ke 10 titik latih terdekat. Tidak ada garis antar baris tersebut, jadi model tidak pernah melihat data uji saat dilatih.
- Pencarian tetangga memakai pencarian lengkap (brute force), sehingga tetangganya pasti yang terdekat.
""")

code(r'''
i_fit, i_es = train_test_split(np.arange(len(y_latih)), test_size=0.10, stratify=y_latih, random_state=SEED)
X_fit, y_fit, X_es, y_es = X_latih[i_fit], y_latih[i_fit], X_latih[i_es], y_latih[i_es]
print("Titik latih graf:", len(i_fit), "| potongan early stopping:", len(i_es))

t = time.perf_counter()
cari = NearestNeighbors(n_neighbors=K_TETANGGA, algorithm="brute", n_jobs=-1).fit(X_fit)
_, tetangga_fit = cari.kneighbors(X_fit, n_neighbors=K_TETANGGA + 1)
bukan_diri = tetangga_fit != np.arange(len(i_fit))[:, None]
tetangga_fit = np.array([baris[m][:K_TETANGGA] for baris, m in zip(tetangga_fit, bukan_diri)])
print(f"Tetangga titik latih selesai: {time.perf_counter() - t:.0f} detik", flush=True)
tetangga = {"es": cari.kneighbors(X_es, return_distance=False)}
for nama, X in [("val", X_val), ("uji", X_uji)]:
    tetangga[nama] = cari.kneighbors(X, return_distance=False)
    print(f"Tetangga {nama} selesai: {time.perf_counter() - t:.0f} detik", flush=True)
detik_graf = time.perf_counter() - t
''')

md("""
**3. Model GCN**

Arsitektur mengikuti Iqbal (2026, Bagian 2.2):

- Agregasi tetangga memakai rata-rata baris Â = D⁻¹(A + I): setiap titik dirata-rata dengan 10 tetangganya (Persamaan 2). Untuk baris query, rata-ratanya adalah dirinya sendiri dan 10 titik latih terdekat.
- 2 lapis GCN dengan 64 neuron. Setiap lapis: agregasi, linear, batch normalization, ReLU, dropout 0,2.
- Sambungan residual: keluaran lapis kedua ditambah keluaran lapis pertama, lalu lapisan linear ke 10 kelas.
- Adam dengan learning rate 0,01, full-batch, 200 epoch.

Aturan memilih epoch mengikuti Tahap 3, bukan Iqbal (2026). Iqbal memilih bobot terbaik dari macro-F1 data validasi, sedangkan semua neural network di Tahap 3 memilih dari loss di potongan 10% data latih. Jadi di sini bobot dengan loss terkecil di potongan early stopping dikembalikan setelah 200 epoch. Loss dipakai karena potongan itu hanya berisi sekitar 10 baris Worms, sehingga macro-F1-nya tidak stabil.

Dua versi dilatih:

- **Berbobot:** weighted cross-entropy dengan bobot min(N / (C × n_c), 100) dari jumlah tiap kelas di titik latih, sesuai Iqbal (2026, Bagian 2.2).
- **Tanpa bobot:** cross-entropy biasa, sama seperti MLP dan CNN-LSTM di Tahap 3.
""")

code(r'''
def matriks_rata(tetangga_idx, n_kolom):
    n = len(tetangga_idx)
    baris = np.repeat(np.arange(n), tetangga_idx.shape[1])
    nilai = np.full(baris.shape, 1.0 / (tetangga_idx.shape[1] + 1), dtype=np.float32)
    return torch.sparse_coo_tensor(np.vstack([baris, tetangga_idx.ravel()]), nilai, (n, n_kolom)).coalesce()


class GCN(nn.Module):
    def __init__(self, d, k, h=64, p=0.2):
        super().__init__()
        self.lin1, self.bn1 = nn.Linear(d, h), nn.BatchNorm1d(h)
        self.lin2, self.bn2 = nn.Linear(h, h), nn.BatchNorm1d(h)
        self.out = nn.Linear(h, k)
        self.drop = nn.Dropout(p)

    def lapis(self, agg, lin, bn):
        return self.drop(torch.relu(bn(lin(agg))))

    def forward_latih(self, x, A, bobot_diri):
        z1 = self.lapis(bobot_diri * x + torch.sparse.mm(A, x), self.lin1, self.bn1)
        z2 = self.lapis(bobot_diri * z1 + torch.sparse.mm(A, z1), self.lin2, self.bn2) + z1
        return self.out(z2), z1

    def forward_query(self, xq, Q, x_fit, z1_fit, bobot_diri):
        z1 = self.lapis(bobot_diri * xq + torch.sparse.mm(Q, x_fit), self.lin1, self.bn1)
        z2 = self.lapis(bobot_diri * z1 + torch.sparse.mm(Q, z1_fit), self.lin2, self.bn2) + z1
        return self.out(z2)


BOBOT_DIRI = 1.0 / (K_TETANGGA + 1)
A_fit = matriks_rata(tetangga_fit, len(i_fit))
Q = {nama: matriks_rata(idx, len(i_fit)) for nama, idx in tetangga.items()}
Xf = torch.from_numpy(X_fit)
Xq = {"es": torch.from_numpy(X_es), "val": torch.from_numpy(X_val), "uji": torch.from_numpy(X_uji)}
yf, ye = torch.from_numpy(y_fit).long(), torch.from_numpy(y_es).long()

n_c = np.bincount(y_fit, minlength=K)
BOBOT_KELAS = torch.tensor(np.minimum(len(y_fit) / (K * np.maximum(n_c, 1)), 100), dtype=torch.float32)
display(pd.Series(BOBOT_KELAS.numpy(), index=KELAS, name="bobot kelas").round(2).to_frame().T)


def prediksi_query(model, nama):
    model.eval()
    with torch.no_grad():
        _, z1_fit = model.forward_latih(Xf, A_fit, BOBOT_DIRI)
        return model.forward_query(Xq[nama], Q[nama], Xf, z1_fit, BOBOT_DIRI)


def latih(berbobot, epoch=200):
    torch.manual_seed(SEED)
    model = GCN(X_fit.shape[1], K)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss(weight=BOBOT_KELAS if berbobot else None)
    riwayat, terbaik, bobot_terbaik = [], np.inf, None
    t = time.perf_counter()
    for e in range(epoch):
        model.train()
        opt.zero_grad()
        logit, _ = model.forward_latih(Xf, A_fit, BOBOT_DIRI)
        loss = loss_fn(logit, yf)
        loss.backward()
        opt.step()
        loss_es = float(loss_fn(prediksi_query(model, "es"), ye))
        riwayat.append({"epoch": e + 1, "loss_latih": float(loss), "loss_es": loss_es})
        if loss_es < terbaik:
            terbaik, bobot_terbaik = loss_es, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(bobot_terbaik)
    model.eval()
    riwayat = pd.DataFrame(riwayat)
    print(f"{'berbobot' if berbobot else 'tanpa bobot'}: {time.perf_counter() - t:.0f} detik, epoch terbaik {int(riwayat.loc[riwayat['loss_es'].idxmin(), 'epoch'])}", flush=True)
    return model, riwayat, time.perf_counter() - t


hasil_model = {}
for nama, berbobot in [("GCN berbobot", True), ("GCN tanpa bobot", False)]:
    model, riwayat, detik = latih(berbobot)
    hasil_model[nama] = {"model": model, "riwayat": riwayat, "detik_latih": detik}
    riwayat.to_csv(RESULT_DIR / f"03b_riwayat_{nama.replace(' ', '_').lower()}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (nama, h) in zip(axes, hasil_model.items()):
    r = h["riwayat"]
    ax.plot(r["epoch"], r["loss_latih"], color=(0.357, 0.420, 0.498), label="loss titik latih")
    ax.plot(r["epoch"], r["loss_es"], color=(0.757, 0.016, 0.016), label="loss potongan early stopping")
    e = int(r.loc[r["loss_es"].idxmin(), "epoch"])
    ax.axvline(e, color="black", linestyle="--", linewidth=0.8)
    ax.set_title(f"{nama} (epoch terpilih {e})")
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Cross-entropy")
fig.tight_layout()
fig.savefig(RESULT_DIR / "03b_kurva_loss_gcn.png", dpi=150)
plt.show()
''')

md("""
**4. Hasil di data validasi dan uji**

Metriknya sama dengan Tahap 3 dan Tahap 6: macro-F1 (utama), akurasi, weighted-F1, false alarm rate (porsi Benign yang dianggap serangan), dan F1 per kelas. Skor kNN, MLP, dan model terbaik dari Tahap 3 dan 6 ditaruh di sebelahnya sebagai pembanding.
""")

code(r'''
def nilai(y, pred):
    benign = y == I_BENIGN
    return {"macro_F1": f1_score(y, pred, average="macro", labels=range(K)), "akurasi": accuracy_score(y, pred),
            "weighted_F1": f1_score(y, pred, average="weighted"), "FAR": float((pred[benign] != I_BENIGN).mean())}


baris, per_kelas, pred_uji = [], [], {}
for nama, h in hasil_model.items():
    m = h["model"]
    t = time.perf_counter()
    pv = prediksi_query(m, "val").argmax(1).numpy()
    pu = prediksi_query(m, "uji").argmax(1).numpy()
    pred_uji[nama] = pu
    sv, su = nilai(y_val, pv), nilai(y_uji, pu)
    baris.append({"model": nama, "macro_F1_validasi": sv["macro_F1"], **{f"{k}_uji": v for k, v in su.items()},
                  "detik_latih": round(h["detik_latih"], 1), "detik_bangun_graf": round(detik_graf, 1)})
    for i, (fv, fu) in enumerate(zip(f1_score(y_val, pv, average=None, labels=range(K)), f1_score(y_uji, pu, average=None, labels=range(K)))):
        per_kelas.append({"model": nama, "kelas": KELAS[i], "F1_validasi": fv, "F1_uji": fu})
hasil = pd.DataFrame(baris)
per_kelas = pd.DataFrame(per_kelas)
if not UJI_KECIL:
    hasil.to_csv(RESULT_DIR / "03b_hasil_gcn.csv", index=False)
    per_kelas.to_csv(RESULT_DIR / "03b_f1_per_kelas_gcn.csv", index=False)
display(hasil.round(4))
display(per_kelas.pivot(index="kelas", columns="model", values="F1_uji").loc[KELAS].round(3))

if not UJI_KECIL:
    uji6 = pd.read_csv(RESULT_DIR / "06_hasil_uji.csv")
    banding = uji6[(uji6["model"].isin(["kNN", "MLP"]) & (uji6["versi"] == "Tahap 3 (bawaan)")) | (uji6["peringkat"] == 1)][["model", "versi", "macro_F1_validasi", "macro_F1", "akurasi", "FAR"]]
    display(banding.round(4))
''')

md("""
**5. Uji berpasangan di data uji**

Setiap versi GCN dibandingkan dengan tiga model memakai paired bootstrap 10.000 kali (Berg-Kirkpatrick et al., 2012), dengan cara yang sama seperti Tahap 6 dan 7:

- **kNN (Tahap 3):** tetangganya juga dari data latih, tetapi tanpa pelatihan. Selisihnya menunjukkan apakah pelatihan GCN menambah sesuatu dibanding voting tetangga.
- **MLP (Tahap 3):** neural network tanpa graf. Selisihnya menunjukkan apakah informasi tetangga membantu. Arsitekturnya tidak sama persis (MLP 128 dan 64 neuron, GCN 64 dan 64), jadi perbandingan ini kasar.
- **Model dengan macro-F1 uji tertinggi di Tahap 6.**

p-value dikoreksi Holm untuk 6 perbandingan.
""")

code(r'''
if not UJI_KECIL:
    simpanan = np.load(RESULT_DIR / "06_prediksi_uji.npz")
    nama6 = list(simpanan["nama"])
    terbaik6 = f"{uji6.loc[uji6['peringkat'] == 1, 'model'].iloc[0]} | {uji6.loc[uji6['peringkat'] == 1, 'versi'].iloc[0]}"
    lawan = {"kNN": "kNN | Tahap 3 (bawaan)", "MLP": "MLP | Tahap 3 (bawaan)", f"terbaik Tahap 6 ({terbaik6})": terbaik6}
    pred_lawan = {k: simpanan[f"p{nama6.index(v):02d}"] for k, v in lawan.items()}

    def macro_f1_dari_bobot(c, w):
        cm = np.bincount(c, weights=w, minlength=K * K).reshape(K, K)
        tp = np.diag(cm)
        penyebut = cm.sum(0) + cm.sum(1)
        return np.mean(np.divide(2 * tp, penyebut, out=np.zeros(K), where=penyebut > 0))

    semua = {**pred_uji, **pred_lawan}
    kode = {k: y_uji * K + v for k, v in semua.items()}
    B = 10000
    rng = np.random.default_rng(SEED)
    boot = {k: np.zeros(B) for k in kode}
    for b in range(B):
        w = np.bincount(rng.integers(0, len(y_uji), len(y_uji)), minlength=len(y_uji)).astype(float)
        for k in kode:
            boot[k][b] = macro_f1_dari_bobot(kode[k], w)

    baris = []
    for g in pred_uji:
        for l in pred_lawan:
            asli = f1_score(y_uji, semua[g], average="macro", labels=range(K)) - f1_score(y_uji, semua[l], average="macro", labels=range(K))
            d = boot[g] - boot[l]
            unggul = d if asli > 0 else -d
            baris.append({"GCN": g, "lawan": l, "selisih_GCN_min_lawan": asli, "ci95_bawah": np.percentile(d, 2.5),
                          "ci95_atas": np.percentile(d, 97.5), "p_value": (unggul > 2 * abs(asli)).mean()})
    uji_gcn = pd.DataFrame(baris)
    urut = uji_gcn["p_value"].sort_values().index
    holm = np.maximum.accumulate([(len(urut) - i) * uji_gcn.loc[j, "p_value"] for i, j in enumerate(urut)])
    uji_gcn.loc[urut, "p_holm"] = np.minimum(holm, 1)
    uji_gcn.to_csv(RESULT_DIR / "03b_uji_gcn.csv", index=False)
    display(uji_gcn.round(4))
''')

md("""
**6. Simpan model dan ukur waktu prediksi 100 data**

Model GCN disimpan bersama data yang dibutuhkan untuk memprediksi baris baru: bobot jaringan, fitur titik latih, dan nilai k. Memprediksi baris baru berarti mencari 10 titik latih terdekat, lalu menjalankan GCN. Waktu prediksi 100 data diukur dengan cara yang sama seperti Tahap 9: 100 baris (10 per kelas, `random_state = 42`) dari data mentah, preprocessing ikut dihitung, 1 kali pemanasan, 100 ulangan, dan dicatat waktu tercepat, median, dan persentil 95, untuk 1 thread dan semua core.
""")

code(r'''
if not UJI_KECIL:
    PRE, FITUR = info["preprocessor"], info["fitur_input"]
    uji_mentah = pd.read_parquet(DATA_DIR / "uji.parquet")
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(uji_mentah["Attack"].values == k)[0], size=10, replace=False) for k in KELAS])
    mentah = uji_mentah.iloc[idx][FITUR].reset_index(drop=True)
    y100 = uji_mentah.iloc[idx]["Attack"].map({k: i for i, k in enumerate(KELAS)}).values
    del uji_mentah
    gc.collect()

    def prediksi_mentah(model, df, z1_fit):
        X = PRE.transform(df.replace([np.inf, -np.inf], np.nan)).astype("float32")
        idx_t = cari.kneighbors(X, return_distance=False)
        with torch.no_grad():
            return model.forward_query(torch.from_numpy(X), matriks_rata(idx_t, len(i_fit)), Xf, z1_fit, BOBOT_DIRI).argmax(1).numpy()

    baris = []
    for nama, h in hasil_model.items():
        m = h["model"]
        berkas = SIMPAN / f"{nama.replace(' ', '_').lower()}.pt"
        torch.save({"state_dict": m.state_dict(), "X_fit": X_fit, "k": K_TETANGGA, "kelas": KELAS, "indeks_titik_latih": i_fit}, berkas)
        with torch.no_grad():
            _, z1_fit = m.forward_latih(Xf, A_fit, BOBOT_DIRI)
        hasil_waktu = {"model": nama, "ukuran_file_MB": round(berkas.stat().st_size / 1e6, 2)}
        for label, n in [("1_thread", 1), ("semua_core", os.cpu_count())]:
            torch.set_num_threads(n)
            cari.set_params(n_jobs=1 if n == 1 else -1)
            with threadpool_limits(limits=n):
                prediksi_mentah(m, mentah, z1_fit)
                w = []
                for _ in range(100):
                    t = time.perf_counter()
                    p = prediksi_mentah(m, mentah, z1_fit)
                    w.append(time.perf_counter() - t)
            w = 1000 * np.array(w)
            hasil_waktu.update({f"min_ms_{label}": w.min(), f"median_ms_{label}": np.median(w), f"p95_ms_{label}": np.percentile(w, 95)})
        hasil_waktu["benar_dari_100"] = int((p == y100).sum())
        baris.append(hasil_waktu)
        print(nama, hasil_waktu, flush=True)
    torch.set_num_threads(os.cpu_count())
    waktu = pd.DataFrame(baris)
    waktu.to_csv(RESULT_DIR / "03b_waktu_prediksi_gcn.csv", index=False)
    display(waktu.round(2))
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
