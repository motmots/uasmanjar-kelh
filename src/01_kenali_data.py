from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "NF-UNSW-NB15-v3.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

TARGET = "Attack"
LABEL = "Label"
DIBUANG = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]
CHUNK = 250_000

header = pd.read_csv(CSV, nrows=0).columns.tolist()
FITUR = [c for c in header if c not in DIBUANG + [LABEL, TARGET]]
NUMERIK = [c for c in header if c not in ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", TARGET]]

n_baris = 0
kelas = pd.Series(dtype="int64")
label_per_kelas = {}
kosong = pd.Series(0, index=header, dtype="int64")
tak_hingga = pd.Series(0, index=NUMERIK, dtype="int64")
nol = pd.Series(0, index=NUMERIK, dtype="int64")
minimum = pd.Series(np.inf, index=NUMERIK)
maksimum = pd.Series(-np.inf, index=NUMERIK)
jumlah = pd.Series(0.0, index=NUMERIK)
dtypes = None
hash_fitur, hash_baris, target_semua = [], [], []
waktu_min, waktu_maks = np.inf, -np.inf

for df in pd.read_csv(CSV, chunksize=CHUNK, low_memory=False):
    if dtypes is None:
        dtypes = df.dtypes.astype(str)
    n_baris += len(df)
    kelas = kelas.add(df[TARGET].value_counts(), fill_value=0)
    for k, g in df.groupby(TARGET)[LABEL]:
        label_per_kelas.setdefault(k, set()).update(g.unique().tolist())
    kosong += df.isna().sum()
    num = df[NUMERIK].astype("float64")
    tak_hingga += np.isinf(num).sum()
    nol += (num == 0).sum()
    terbatas = num.where(np.isfinite(num))
    minimum = np.minimum(minimum, terbatas.min())
    maksimum = np.maximum(maksimum, terbatas.max())
    jumlah += terbatas.sum()
    waktu_min = min(waktu_min, df["FLOW_START_MILLISECONDS"].min())
    waktu_maks = max(waktu_maks, df["FLOW_END_MILLISECONDS"].max())
    hash_fitur.append(pd.util.hash_pandas_object(df[FITUR], index=False).values)
    hash_baris.append(pd.util.hash_pandas_object(df[FITUR + [TARGET]], index=False).values)
    target_semua.append(df[TARGET].values)
    print(f"dibaca {n_baris:,} baris", flush=True)

hf = np.concatenate(hash_fitur)
hb = np.concatenate(hash_baris)
y = np.concatenate(target_semua)
del hash_fitur, hash_baris, target_semua

kelas = kelas.astype(int).sort_values(ascending=False)
tabel_kelas = pd.DataFrame({
    "jumlah": kelas,
    "persen": (100 * kelas / n_baris).round(3),
    "nilai_Label": [",".join(map(str, sorted(label_per_kelas[k]))) for k in kelas.index],
})

dup_baris = pd.Series(hb).duplicated().values
g = pd.DataFrame({"hf": hf, "y": y})
n_label = g.groupby("hf")["y"].nunique()
ambigu = g["hf"].map(n_label).values > 1


def batas_atas(frame):
    hitung = frame.groupby(["hf", "y"]).size()
    return hitung.groupby(level=0).max().sum() / len(frame)


unik = g[~dup_baris]
n_label_unik = unik.groupby("hf")["y"].nunique()
ambigu_unik = unik["hf"].map(n_label_unik).values > 1

tabel_kelas["duplikat"] = pd.Series(dup_baris).groupby(y).sum().reindex(kelas.index).values
tabel_kelas["ambigu"] = pd.Series(ambigu).groupby(y).sum().reindex(kelas.index).values
tabel_kelas["persen_ambigu"] = (100 * tabel_kelas["ambigu"] / tabel_kelas["jumlah"]).round(2)
tabel_kelas["sisa_setelah_hapus_duplikat"] = unik.groupby("y").size().reindex(kelas.index).values
tabel_kelas.index.name = "kelas"
tabel_kelas.to_csv(OUT / "01_distribusi_kelas.csv", encoding="utf-8")

tabel_kolom = pd.DataFrame({
    "tipe": dtypes,
    "dipakai_sebagai_fitur": [c in FITUR for c in header],
    "kosong": kosong,
    "tak_hingga": tak_hingga.reindex(header),
    "persen_nol": (100 * nol / n_baris).round(2).reindex(header),
    "min": minimum.reindex(header),
    "maks": maksimum.reindex(header),
    "rata_rata": (jumlah / n_baris).reindex(header),
})
tabel_kolom.index.name = "kolom"
tabel_kolom.to_csv(OUT / "01_ringkasan_kolom.csv", encoding="utf-8")

ringkasan = pd.Series({
    "jumlah_baris": n_baris,
    "jumlah_kolom": len(header),
    "jumlah_fitur_model": len(FITUR),
    "kolom_dibuang": ", ".join(DIBUANG),
    "sel_kosong": int(kosong.sum()),
    "sel_tak_hingga": int(tak_hingga.sum()),
    "baris_duplikat_fitur_dan_label": int(dup_baris.sum()),
    "persen_duplikat": round(100 * dup_baris.mean(), 2),
    "baris_setelah_hapus_duplikat": int((~dup_baris).sum()),
    "baris_ambigu_data_asli": int(ambigu.sum()),
    "persen_ambigu_data_asli": round(100 * ambigu.mean(), 2),
    "baris_ambigu_setelah_hapus_duplikat": int(ambigu_unik.sum()),
    "persen_ambigu_setelah_hapus_duplikat": round(100 * ambigu_unik.mean(), 2),
    "batas_atas_akurasi_data_asli_persen": round(100 * batas_atas(g), 2),
    "batas_atas_akurasi_setelah_hapus_duplikat_persen": round(100 * batas_atas(unik), 2),
    "rasio_Benign_banding_Worms": round(kelas.max() / kelas.min()),
    "waktu_mulai_rekaman_utc": pd.to_datetime(waktu_min, unit="ms"),
    "waktu_akhir_rekaman_utc": pd.to_datetime(waktu_maks, unit="ms"),
}, name="nilai")
ringkasan.index.name = "item"
ringkasan.to_csv(OUT / "01_ringkasan_data.csv", encoding="utf-8")

fig, ax = plt.subplots(figsize=(9, 4.8))
urut = kelas.sort_values()
bar = ax.barh(urut.index, urut.values, color=["#C10404" if k == "Benign" else "#5B6B7F" for k in urut.index])
ax.set_xscale("log")
ax.set_xlabel("Jumlah baris (skala log)")
ax.set_title("Distribusi kelas NF-UNSW-NB15-v3")
for b, v in zip(bar, urut.values):
    ax.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."), va="center", fontsize=9)
ax.set_xlim(right=urut.max() * 6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "01_distribusi_kelas.png", dpi=150)

pd.set_option("display.width", 200)
print(ringkasan.to_string())
print(tabel_kelas.to_string())
print(tabel_kolom.to_string())
