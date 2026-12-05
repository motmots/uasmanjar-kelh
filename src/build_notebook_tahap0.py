from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "Kelompok H - Tahap 0 EDA NF-UNSW-NB15-v3.ipynb"
OUT.parent.mkdir(exist_ok=True)

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
**KELOMPOK** : H
**KELAS** : Manajemen Jaringan SD-A1

**Tahap 0: Exploratory Data Analysis (EDA) NF-UNSW-NB15-v3**

Notebook ini mengenali data sebelum model dilatih. Pertanyaan yang dijawab:

1. Kolom apa saja yang ada, dan mana yang layak jadi fitur?
2. Seberapa bersih datanya: nilai kosong, tak hingga, kolom konstan, duplikat, dan label ambigu?
3. Seberapa timpang kelasnya?
4. Bagaimana bentuk sebaran fitur, dan transformasi apa yang cocok?
5. Fitur apa yang membedakan tiap jenis serangan, dan kelas mana yang saling tumpang tindih?
6. Apakah ada jalan pintas (shortcut) di data, misalnya IP atau TTL, yang bisa membuat model terlihat pintar padahal hanya menghafal lingkungan uji?

Semua angka di notebook ini dihitung dari CSV mentah, dan semua grafik disimpan di `results/` dengan awalan `00_`. Keputusan di Tahap 1-3 (kolom yang dibuang, penghapusan duplikat, transformasi log, dan pemakaian macro-F1) dibahas buktinya di sini.
""")

md("**1. Import library, konfigurasi, dan gaya grafik**")

code(r'''
import time
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import offset_copy
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 80)

SEED = 42
rng = np.random.default_rng(SEED)

DATA_DIR = Path("../data")
CSV = DATA_DIR / "NF-UNSW-NB15-v3.csv"
KAMUS_CSV = DATA_DIR / "NetFlow_v3_Features.csv"
RESULT_DIR = Path("../results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Attack"
LABEL = "Label"
DIBUANG = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]
KATEGORI = ["PROTOCOL", "L7_PROTO"]

MERAH = (0.757, 0.016, 0.016)
MERAH_MUDA = (0.973, 0.808, 0.796)
SLATE = (0.357, 0.420, 0.498)
SLATE_MUDA = (0.812, 0.835, 0.863)
ABU = (0.780, 0.780, 0.780)
ABU_MUDA = (0.925, 0.925, 0.925)
BIRU = (0.145, 0.490, 0.878)
TINTA = (0.098, 0.098, 0.098)
TINTA_2 = (0.400, 0.400, 0.400)

CMAP_SEQ = LinearSegmentedColormap.from_list("merah", [(1.0, 1.0, 1.0), (0.988, 0.878, 0.863), (0.937, 0.541, 0.502), MERAH, (0.420, 0.0, 0.0)])
CMAP_DIV = LinearSegmentedColormap.from_list("biru_merah", [(0.055, 0.239, 0.494), BIRU, (0.937, 0.937, 0.937), (0.925, 0.275, 0.278), (0.420, 0.0, 0.0)])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9.5,
    "text.color": TINTA,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": 9,
    "axes.labelcolor": TINTA_2,
    "axes.edgecolor": ABU,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.facecolor": "white",
    "grid.color": (0.906, 0.906, 0.906),
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})


def angka(v, d=0):
    return f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def persen(v, d=1):
    return angka(100 * v, d) + "%"


def koma(ax, sumbu="x", d=None):
    def f(v, _):
        return angka(v, d if d is not None else (0 if float(v).is_integer() else 1))
    (ax.xaxis if sumbu == "x" else ax.yaxis).set_major_formatter(FuncFormatter(f))


def judul(fig, teks, sub=None):
    atas = 0.34 + 0.16 * sub.count("\n") if sub else 0.12
    fig.text(0.0, 1.0, teks, transform=offset_copy(fig.transFigure, fig=fig, y=atas, units="inches"),
             ha="left", va="bottom", fontsize=14, fontweight="bold", color=TINTA)
    if sub:
        fig.text(0.0, 1.0, sub, transform=offset_copy(fig.transFigure, fig=fig, y=0.1, units="inches"),
                 ha="left", va="bottom", fontsize=9.5, color=TINTA_2)


def catatan(fig, teks):
    fig.text(0.0, 0.0, teks, transform=offset_copy(fig.transFigure, fig=fig, y=-0.12, units="inches"),
             ha="left", va="top", fontsize=7.5, color=TINTA_2)


def simpan(fig, nama):
    fig.savefig(RESULT_DIR / f"00_{nama}.png")
    plt.show()


def peta_panas(ax, data, cmap=CMAP_SEQ, vmin=None, vmax=None, norm=None, teks=None, ukuran=7.5, ambang=0.55, rotasi=40):
    nilai = data.to_numpy(dtype="float64")
    im = ax.imshow(nilai, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(data.shape[1]), [str(c) for c in data.columns], rotation=rotasi, ha="right" if rotasi else "center")
    ax.set_yticks(range(data.shape[0]), [str(i) for i in data.index])
    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    if teks is not None:
        skala = im.norm(np.ma.masked_invalid(nilai))
        for i in range(nilai.shape[0]):
            for j in range(nilai.shape[1]):
                s = teks(nilai[i, j])
                if s:
                    terang = bool(skala[i, j] > ambang) if not np.ma.is_masked(skala[i, j]) else False
                    ax.text(j, i, s, ha="center", va="center", fontsize=ukuran, color="white" if terang else TINTA)
    return im


def bilah_warna(fig, im, ax, label, format_angka=None, lokasi="right"):
    cb = fig.colorbar(im, ax=ax, location=lokasi, fraction=0.035 if lokasi == "right" else 0.025, pad=0.02, aspect=30 if lokasi == "right" else 40)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.5, colors=TINTA_2)
    cb.set_label(label, fontsize=8, color=TINTA_2)
    if format_angka is not None:
        sumbu = cb.ax.yaxis if lokasi in ("right", "left") else cb.ax.xaxis
        sumbu.set_major_formatter(FuncFormatter(format_angka))
    return cb


print("Konfigurasi siap. Folder hasil:", RESULT_DIR.resolve())
''')

md("""
**2. Muat data**

CSV dibaca sekaligus dengan engine `pyarrow` (sekitar 2,4 juta baris). Setelah itu tipe data diperkecil: kolom bilangan bulat diturunkan ke tipe integer terkecil yang cukup, alamat IP disimpan sebagai kategori, dan kelas disimpan sebagai kategori berurutan dari yang terbanyak. Urutan kelas ini dipakai di semua grafik supaya posisi tiap kelas selalu sama.
""")

code(r'''
t0 = time.perf_counter()
df = pd.read_csv(CSV, engine="pyarrow")
detik_baca = time.perf_counter() - t0
df.columns = df.columns.str.strip()
memori_awal = df.memory_usage(deep=True).sum()

for c in df.select_dtypes("integer").columns:
    df[c] = pd.to_numeric(df[c], downcast="integer")
for c in ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]:
    df[c] = df[c].astype("category")

KELAS = df[TARGET].value_counts().index.tolist()
SERANGAN = [k for k in KELAS if k != "Benign"]
df[TARGET] = pd.Categorical(df[TARGET], categories=KELAS)
WARNA_KELAS = {k: (SLATE if k == "Benign" else MERAH) for k in KELAS}

FITUR = [c for c in df.columns if c not in DIBUANG + [LABEL, TARGET]]
NUMERIK = [c for c in FITUR if c not in KATEGORI]
waktu_mulai = pd.to_datetime(df["FLOW_START_MILLISECONDS"].min(), unit="ms")
waktu_akhir = pd.to_datetime(df["FLOW_END_MILLISECONDS"].max(), unit="ms")

display(pd.Series({
    "jumlah baris": angka(len(df)),
    "jumlah kolom": len(df.columns),
    "fitur untuk model": f"{len(FITUR)} ({len(KATEGORI)} kategori, {len(NUMERIK)} numerik)",
    "kolom dibuang": len(DIBUANG),
    "lama baca CSV": f"{angka(detik_baca, 1)} detik",
    "memori sebelum diperkecil": f"{angka(memori_awal / 1e6)} MB",
    "memori setelah diperkecil": f"{angka(df.memory_usage(deep=True).sum() / 1e6)} MB",
    "rekaman mulai (UTC)": str(waktu_mulai),
    "rekaman selesai (UTC)": str(waktu_akhir),
}, name="nilai").to_frame())
display(df.head(3).T.rename(columns=lambda i: f"baris {i}").head(12))
''')

md("""
**3. Kamus kolom**

Deskripsi kolom diambil dari file resmi `NetFlow_v3_Features.csv`. File itu punya beberapa salah ketik ("Arrval", "Deviaion"), dan tiga kolom IAT arah balik (`DST_TO_SRC_IAT_MAX`, `_AVG`, `_STDDEV`) keliru dideskripsikan sebagai "Minimum". Deskripsi kolom IAT ditulis ulang supaya sesuai dengan namanya.

Kolom dikelompokkan menurut maknanya. Kelompok ini dipakai lagi di analisis korelasi dan pemisahan kelas.
""")

code(r'''
KELOMPOK = {
    "Identitas dan waktu": ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"],
    "Port dan protokol": ["L4_DST_PORT", "PROTOCOL", "L7_PROTO"],
    "Volume": ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS"],
    "Durasi dan laju": ["FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT"],
    "TCP": ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"],
    "TTL dan ukuran paket": ["MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
                             "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES"],
    "ICMP, DNS, FTP": ["ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"],
    "IAT (baru di v3)": [c for c in df.columns if "_IAT_" in c],
    "Target": [LABEL, TARGET],
}
KELOMPOK_KOLOM = {c: g for g, kolom in KELOMPOK.items() for c in kolom}
assert sorted(KELOMPOK_KOLOM) == sorted(df.columns), "Ada kolom yang belum masuk kelompok"

kamus = pd.read_csv(KAMUS_CSV, encoding="utf-8-sig")
kamus["Feature"] = kamus["Feature"].str.strip()
kamus["Description"] = (kamus["Description"].str.replace(r"[^\x20-\x7E]", "", regex=True)
                        .str.replace("Arrval", "Arrival").str.replace("Sandard Deviaion", "Standard Deviation")
                        .str.replace(r"\s+", " ", regex=True).str.strip())
deskripsi = kamus.set_index("Feature")["Description"].to_dict()
STAT_IAT = {"MIN": "Minimum", "MAX": "Maximum", "AVG": "Average", "STDDEV": "Standard deviation"}
for c in KELOMPOK["IAT (baru di v3)"]:
    arah = "src->dst" if c.startswith("SRC_TO_DST") else "dst->src"
    deskripsi[c] = f"{STAT_IAT[c.rsplit('_', 1)[1]]} inter-packet arrival time ({arah})"
deskripsi[LABEL] = "0 = Benign, 1 = serangan"
deskripsi[TARGET] = "Jenis trafik: Benign atau salah satu dari 9 serangan"

PERAN = {c: ("target" if c in [LABEL, TARGET] else "dibuang" if c in DIBUANG else "fitur") for c in df.columns}
tabel_kamus = pd.DataFrame({
    "kelompok": [KELOMPOK_KOLOM[c] for c in df.columns],
    "peran": [PERAN[c] for c in df.columns],
    "tipe": df.dtypes.astype(str).values,
    "deskripsi": [deskripsi.get(c, "") for c in df.columns],
}, index=pd.Index(df.columns, name="kolom"))
tabel_kamus["kelompok"] = pd.Categorical(tabel_kamus["kelompok"], categories=list(KELOMPOK))
tabel_kamus = tabel_kamus.sort_values("kelompok", kind="stable")
tabel_kamus.to_csv(RESULT_DIR / "00_kamus_kolom.csv")
display(tabel_kamus)
''')

code(r'''
komposisi = pd.crosstab(tabel_kamus["kelompok"], tabel_kamus["peran"]).reindex(columns=["fitur", "dibuang", "target"], fill_value=0)
komposisi = komposisi.iloc[::-1]
warna_peran = {"fitur": SLATE, "dibuang": ABU, "target": MERAH}

fig, ax = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
kiri = np.zeros(len(komposisi))
for peran in komposisi.columns:
    ax.barh(komposisi.index.astype(str), komposisi[peran], left=kiri, color=warna_peran[peran], height=0.62,
            edgecolor="white", linewidth=1.5, label=peran)
    kiri += komposisi[peran].values
for i, total in enumerate(kiri):
    ax.text(total + 0.15, i, str(int(total)), va="center", fontsize=8.5, color=TINTA_2)
ax.set_xlabel("Jumlah kolom")
ax.grid(axis="x")
ax.set_xlim(0, kiri.max() + 1.5)
ax.legend(ncols=3, loc="lower right")
judul(fig, f"{len(df.columns)} kolom dalam 9 kelompok makna",
      f"{len(FITUR)} kolom dipakai sebagai fitur, {len(DIBUANG)} dibuang karena berupa identitas atau stempel waktu, 2 kolom target")
simpan(fig, "komposisi_kolom")
''')

md("""
**4. Kualitas data per kolom**

Untuk setiap fitur dihitung jumlah nilai unik, nilai kosong, nilai tak hingga, persentase nol, dan porsi nilai yang paling sering muncul. Fitur yang satu nilainya menguasai 99,9% baris atau lebih ditandai "hampir konstan", karena fitur seperti ini hampir tidak membawa informasi.
""")

code(r'''
baris_kualitas = []
for c in FITUR:
    s = df[c]
    nilai = s.to_numpy(dtype="float64")
    vc = s.value_counts(normalize=True, dropna=False)
    baris_kualitas.append({
        "kolom": c,
        "kelompok": KELOMPOK_KOLOM[c],
        "nilai_unik": s.nunique(),
        "kosong": int(s.isna().sum()),
        "tak_hingga": int(np.isinf(nilai).sum()),
        "persen_nol": 100 * float((nilai == 0).mean()),
        "nilai_terbanyak": vc.index[0],
        "porsi_nilai_terbanyak": 100 * float(vc.iloc[0]),
        "min": np.nanmin(np.where(np.isfinite(nilai), nilai, np.nan)),
        "maks": np.nanmax(np.where(np.isfinite(nilai), nilai, np.nan)),
    })
kualitas = pd.DataFrame(baris_kualitas).set_index("kolom")
kualitas["status"] = np.select([kualitas["nilai_unik"] <= 1, kualitas["porsi_nilai_terbanyak"] >= 99.9], ["konstan", "hampir konstan"], "")
kualitas.to_csv(RESULT_DIR / "00_kualitas_fitur.csv")

print("Total sel kosong di seluruh CSV:", angka(int(df.isna().sum().sum())))
print("Total sel tak hingga di fitur:", angka(int(kualitas["tak_hingga"].sum())))
print("Nilai negatif di fitur numerik:", angka(int((df[NUMERIK] < 0).sum().sum())))
print("Fitur konstan atau hampir konstan:", ", ".join(kualitas.index[kualitas["status"] != ""]))
print()
print("Kecocokan kolom Label dengan Attack:")
display(pd.crosstab(df[TARGET], df[LABEL]).rename(columns=lambda v: f"Label = {v}"))
display(kualitas.round(2))
''')

code(r'''
urut = kualitas.sort_values("persen_nol")
hampir = urut["status"] != ""

fig, ax = plt.subplots(figsize=(8.5, 10.5), layout="constrained")
ax.barh(urut.index, urut["persen_nol"], color=[MERAH if h else SLATE for h in hampir], height=0.68)
for i, (v, h) in enumerate(zip(urut["persen_nol"], hampir)):
    ax.text(v + 0.8, i, angka(v, 1) + "%", va="center", fontsize=7.5, color=MERAH if h else TINTA_2, fontweight="bold" if h else "normal")
ax.set_xlim(0, 112)
ax.set_xlabel("Baris bernilai nol (%)")
ax.tick_params(axis="y", labelsize=7.8)
ax.grid(axis="x")
ax.margins(y=0.005)
ax.legend(handles=[Patch(color=MERAH, label="hampir konstan (satu nilai menguasai 99,9% baris atau lebih)"), Patch(color=SLATE, label="fitur lain")],
          loc="lower right")
judul(fig, "Seberapa sering tiap fitur bernilai nol",
      "Banyak fitur jarang terisi: wajar untuk NetFlow, karena kolom DNS, FTP, ICMP, dan retransmisi hanya terisi untuk trafik tertentu")
catatan(fig, f"Dihitung dari {angka(len(df))} baris CSV mentah.")
simpan(fig, "persen_nol_per_fitur")
''')

md("""
**5. Distribusi kelas**

Kolom `Attack` berisi 10 kelas: Benign dan 9 jenis serangan. Grafik kiri memakai skala log karena perbedaan jumlahnya sangat jauh. Grafik kanan hanya melihat baris serangan, supaya komposisi antar jenis serangan terlihat.
""")

code(r'''
jumlah_kelas = df[TARGET].value_counts().reindex(KELAS)
jumlah_serangan = jumlah_kelas[SERANGAN]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(KELAS))[::-1]
ax1.barh(y, jumlah_kelas.values, color=[WARNA_KELAS[k] for k in KELAS], height=0.66)
for yi, v in zip(y, jumlah_kelas.values):
    ax1.text(v * 1.12, yi, f"{angka(v)}  ({persen(v / len(df), 2)})", va="center", fontsize=8.2, color=TINTA)
ax1.set_xscale("log")
ax1.set_xlim(80, jumlah_kelas.max() * 30)
koma(ax1)
ax1.set_yticks(y, KELAS)
ax1.set_xlabel("Jumlah baris (skala log)")
ax1.grid(axis="x", which="major")
ax1.set_title("Semua baris")

y2 = np.arange(len(SERANGAN))[::-1]
porsi = jumlah_serangan / jumlah_serangan.sum()
ax2.barh(y2, 100 * porsi.values, color=MERAH, height=0.66)
for yi, v in zip(y2, porsi.values):
    ax2.text(100 * v + 0.6, yi, persen(v, 1), va="center", fontsize=8.2)
ax2.set_yticks(y2, SERANGAN)
ax2.set_xlim(0, 100 * porsi.max() + 7)
ax2.set_xlabel("Porsi dari seluruh baris serangan (%)")
ax2.grid(axis="x")
ax2.set_title(f"Hanya serangan ({angka(jumlah_serangan.sum())} baris)")

judul(fig, f"Benign menguasai {persen(jumlah_kelas['Benign'] / len(df), 1)} data, Worms hanya {angka(jumlah_kelas['Worms'])} baris",
      f"Rasio kelas terbesar dan terkecil {angka(jumlah_kelas.max() / jumlah_kelas.min())} : 1. Akurasi akan menyesatkan, sehingga metrik utama adalah macro-F1.")
fig.legend(handles=[Patch(color=SLATE, label="Benign"), Patch(color=MERAH, label="serangan")], loc="lower left", ncols=2, bbox_to_anchor=(0.0, -0.06))
simpan(fig, "distribusi_kelas")

print(f"Model yang selalu menebak Benign mendapat akurasi {persen(jumlah_kelas['Benign'] / len(df), 2)} tetapi macro-F1 hanya {angka(2 * (jumlah_kelas['Benign'] / len(df)) / (1 + jumlah_kelas['Benign'] / len(df)) / len(KELAS), 3)}.")
''')

md("""
**6. Duplikat dan label ambigu**

Duplikat dan baris ambigu dihitung pada 47 kolom fitur model, sama seperti di Tahap 1:

- **Duplikat**: baris yang fitur dan labelnya sama persis dengan baris sebelumnya. Duplikat yang dibiarkan bisa jatuh di data latih dan data uji sekaligus, sehingga skor uji terlalu optimis.
- **Ambigu**: vektor fitur yang sama persis muncul dengan dua label atau lebih. Model mana pun pasti salah pada sebagian baris ini, jadi baris ambigu menentukan batas atas skor.

Setiap baris dimasukkan ke salah satu dari tiga status: ambigu, duplikat (tidak ambigu), atau unik.
""")

code(r'''
hash_fitur = pd.util.hash_pandas_object(df[FITUR], index=False).to_numpy()
kode_kelas = df[TARGET].cat.codes.to_numpy()
grup = pd.DataFrame({"hf": hash_fitur, "y": kode_kelas})
ambigu = grup.groupby("hf")["y"].transform("nunique").to_numpy() > 1
duplikat = grup.duplicated().to_numpy()
status = np.where(ambigu, "ambigu", np.where(duplikat, "duplikat", "unik"))

unik = grup[~duplikat]
ambigu_unik = unik.groupby("hf")["y"].transform("nunique").to_numpy() > 1


def batas_atas(frame):
    return frame.groupby(["hf", "y"]).size().groupby(level=0).max().sum() / len(frame)


tabel_status = pd.crosstab(df[TARGET], status).reindex(index=KELAS, columns=["unik", "duplikat", "ambigu"], fill_value=0)
tabel_status["sisa_tanpa_duplikat"] = pd.Series(~duplikat).groupby(df[TARGET].to_numpy()).sum().reindex(KELAS).values
tabel_status["persen_duplikat"] = 100 * pd.Series(duplikat).groupby(df[TARGET].to_numpy()).mean().reindex(KELAS).values
tabel_status["persen_ambigu"] = 100 * tabel_status["ambigu"] / tabel_status[["unik", "duplikat", "ambigu"]].sum(axis=1)
tabel_status.index.name = "kelas"
tabel_status.to_csv(RESULT_DIR / "00_status_duplikat_per_kelas.csv")

display(pd.Series({
    "baris duplikat": f"{angka(duplikat.sum())} ({persen(duplikat.mean(), 2)})",
    "baris tersisa setelah hapus duplikat": angka((~duplikat).sum()),
    "baris ambigu, data asli": f"{angka(ambigu.sum())} ({persen(ambigu.mean(), 2)})",
    "baris ambigu, setelah hapus duplikat": f"{angka(ambigu_unik.sum())} ({persen(ambigu_unik.mean(), 2)})",
    "batas atas akurasi, data asli": persen(batas_atas(grup), 2),
    "batas atas akurasi, setelah hapus duplikat": persen(batas_atas(unik), 2),
}, name="nilai").to_frame())
display(tabel_status.round(2))
''')

code(r'''
porsi_status = tabel_status[["unik", "duplikat", "ambigu"]].div(tabel_status[["unik", "duplikat", "ambigu"]].sum(axis=1), axis=0)
warna_status = {"unik": SLATE, "duplikat": SLATE_MUDA, "ambigu": MERAH}

fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
y = np.arange(len(KELAS))[::-1]
kiri = np.zeros(len(KELAS))
for s in ["unik", "duplikat", "ambigu"]:
    ax.barh(y, 100 * porsi_status[s].values, left=kiri, color=warna_status[s], height=0.66, edgecolor="white", linewidth=1.5,
            label={"unik": "unik", "duplikat": "duplikat (label sama)", "ambigu": "ambigu (fitur sama, label berbeda)"}[s])
    kiri += 100 * porsi_status[s].values
for yi, (u, d, a) in zip(y, porsi_status.values):
    if u > 0.07:
        ax.text(100 * u / 2, yi, persen(u, 0), ha="center", va="center", fontsize=8, color="white")
    if d > 0.07:
        ax.text(100 * (u + d / 2), yi, persen(d, 0), ha="center", va="center", fontsize=8, color=TINTA)
    ax.text(101.5, yi, persen(a, 1), va="center", fontsize=8.5, color=MERAH if a >= 0.05 else TINTA_2, fontweight="bold" if a >= 0.05 else "normal")
ax.text(101.5, len(KELAS) - 0.25, "ambigu", fontsize=8, color=TINTA_2)
ax.set_yticks(y, KELAS)
ax.set_xlim(0, 109)
ax.set_xlabel("Porsi baris dalam kelas (%)")
ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0.0, -0.1))
judul(fig, f"{persen(duplikat.mean(), 0)} baris adalah duplikat, dan Generic paling banyak berlabel ambigu",
      f"Ambiguitas hanya terjadi antar jenis serangan, tidak pernah dengan Benign. Bahkan model sempurna paling tinggi mencapai akurasi {persen(batas_atas(unik), 2)} pada data tanpa duplikat.")
simpan(fig, "status_duplikat_ambigu")
''')

md("""
Baris ambigu juga menunjukkan **pasangan kelas mana yang tidak bisa dibedakan** dari fitur NetFlow. Matriks di bawah menghitung berapa banyak vektor fitur unik yang muncul di dua kelas sekaligus.
""")

code(r'''
konflik = unik.loc[ambigu_unik, ["hf", "y"]].drop_duplicates()
pasangan = konflik.merge(konflik, on="hf")
pasangan = pasangan[pasangan["y_x"] != pasangan["y_y"]]
nama_kode = dict(enumerate(df[TARGET].cat.categories))
matriks_ambigu = (pd.crosstab(pasangan["y_x"].map(nama_kode), pasangan["y_y"].map(nama_kode))
                  .reindex(index=KELAS, columns=KELAS, fill_value=0))
matriks_ambigu.to_csv(RESULT_DIR / "00_pasangan_ambigu.csv")

segitiga = matriks_ambigu.astype("float64").where(np.tril(np.ones(matriks_ambigu.shape, dtype=bool), k=-1))
segitiga = segitiga.iloc[1:, :-1].replace(0, np.nan)

fig, ax = plt.subplots(figsize=(8.6, 6.4), layout="constrained")
im = peta_panas(ax, segitiga, norm=LogNorm(vmin=0.5, vmax=np.nanmax(segitiga.values)),
                teks=lambda v: "" if np.isnan(v) else angka(v), ukuran=8, ambang=0.6)
bilah_warna(fig, im, ax, "Jumlah vektor fitur yang sama (skala log)", lambda v, _: angka(v))
ax.set_xlabel("Kelas")
ax.set_ylabel("Kelas")
teratas = (matriks_ambigu.where(np.tril(np.ones(matriks_ambigu.shape, dtype=bool), k=-1)).stack().sort_values(ascending=False))
judul(fig, "Pasangan kelas yang berbagi vektor fitur identik",
      f"Pasangan terbanyak: {teratas.index[0][0]} dan {teratas.index[0][1]} ({angka(teratas.iloc[0])} vektor). Benign dan Analysis tidak berbagi vektor dengan kelas mana pun.")
simpan(fig, "pasangan_ambigu")

du = df.loc[~duplikat].reset_index(drop=True)
KOLOM_TAK_HINGGA = kualitas.index[kualitas["tak_hingga"] > 0].tolist()
for c in KOLOM_TAK_HINGGA:
    du[c] = du[c].replace([np.inf, -np.inf], np.nan)
print(f"Analisis berikutnya memakai {angka(len(du))} baris tanpa duplikat (seperti data yang dilihat model), kecuali grafik waktu yang memakai seluruh trafik.")
print("Nilai tak hingga di", ", ".join(KOLOM_TAK_HINGGA), "diubah menjadi kosong, seperti di Tahap 2. Analisis yang butuh data lengkap mengisinya dengan median.")
''')

md("""
**7. Bentuk sebaran fitur numerik**

Fitur NetFlow berupa hitungan (byte, paket, milidetik) yang sangat menceng ke kanan: sebagian besar nilainya kecil, tetapi ada segelintir aliran raksasa. Kemiringan (skewness) dihitung sebelum dan sesudah transformasi `log(1 + x)`. Transformasi ini aman karena semua fitur bernilai nol atau positif. Nilai |skewness| di bawah 1 biasanya dianggap cukup simetris.
""")

code(r'''
VARIATIF = [c for c in NUMERIK if kualitas.loc[c, "status"] == "" and kualitas.loc[c, "nilai_unik"] > 2]
kemiringan = pd.DataFrame({
    "asli": [du[c].astype("float64").skew() for c in VARIATIF],
    "log1p": [np.log1p(du[c].astype("float64")).skew() for c in VARIATIF],
}, index=pd.Index(VARIATIF, name="fitur"))
kemiringan["turun_kali"] = kemiringan["asli"].abs() / kemiringan["log1p"].abs()
kemiringan.to_csv(RESULT_DIR / "00_kemiringan.csv")
print(f"Median |skewness|: {angka(kemiringan['asli'].abs().median(), 1)} sebelum, {angka(kemiringan['log1p'].abs().median(), 2)} sesudah log(1 + x)")
print(f"Fitur dengan |skewness| < 1: {(kemiringan['asli'].abs() < 1).sum()} sebelum, {(kemiringan['log1p'].abs() < 1).sum()} sesudah (dari {len(kemiringan)})")

urut = kemiringan.reindex(kemiringan["asli"].abs().sort_values().index)
a, b = urut["asli"].abs().clip(lower=0.01), urut["log1p"].abs().clip(lower=0.01)

fig, ax = plt.subplots(figsize=(9, 10), layout="constrained")
y = np.arange(len(urut))
ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=ABU, linewidth=1.6)
ax.scatter(a, y, s=34, color=SLATE, zorder=3, label="data asli", edgecolor="white", linewidth=0.8)
ax.scatter(b, y, s=34, color=MERAH, zorder=3, label="setelah log(1 + x)", edgecolor="white", linewidth=0.8)
ax.axvline(1, color=TINTA_2, linewidth=0.8)
ax.text(1.08, len(urut) - 0.3, "|skewness| = 1", fontsize=7.5, color=TINTA_2, va="top")
ax.set_xscale("log")
ax.set_yticks(y, urut.index, fontsize=7.6)
ax.set_xlabel("|skewness| (skala log)")
ax.grid(axis="x")
ax.margins(y=0.01)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 2 if v < 1 else 0)))
ax.legend(loc="lower right")
membaik = int((kemiringan["log1p"].abs() < kemiringan["asli"].abs()).sum())
judul(fig, f"Transformasi log(1 + x) menjinakkan kemiringan {membaik} dari {len(kemiringan)} fitur",
      "Pengecualiannya fitur kode seperti TCP flags, tipe ICMP, dan TCP window: nilainya bukan hitungan, sehingga log tidak membantu. Data tanpa duplikat.")
simpan(fig, "kemiringan_sebelum_sesudah_log")
''')

code(r'''
contoh = ["IN_BYTES", "FLOW_DURATION_MILLISECONDS", "IN_PKTS", "SRC_TO_DST_IAT_AVG"]
kotak_teks = {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}
fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), layout="constrained")
for j, c in enumerate(contoh):
    x = du[c].astype("float64").dropna().to_numpy()
    axes[0, j].hist(x, bins=60, color=SLATE, edgecolor="white", linewidth=0.4)
    axes[0, j].set_yscale("log")
    axes[0, j].set_title(c, fontsize=9.5)
    axes[0, j].xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v / 1e6, 0) + " jt" if v >= 1e6 else angka(v)))
    axes[0, j].tick_params(axis="x", labelrotation=25)
    axes[1, j].hist(np.log1p(x), bins=60, color=MERAH, edgecolor="white", linewidth=0.4)
    axes[1, j].set_yscale("log")
    for ax in axes[:, j]:
        ax.grid(axis="y")
        koma(ax, "y")
    koma(axes[1, j])
    axes[0, j].text(0.97, 0.95, f"skewness {angka(kemiringan.loc[c, 'asli'], 1)}", transform=axes[0, j].transAxes, ha="right", va="top", fontsize=8, color=TINTA_2, bbox=kotak_teks)
    axes[1, j].text(0.97, 0.95, f"skewness {angka(kemiringan.loc[c, 'log1p'], 2)}", transform=axes[1, j].transAxes, ha="right", va="top", fontsize=8, color=TINTA_2, bbox=kotak_teks)
axes[0, 0].set_ylabel("Jumlah baris (log)\nnilai asli")
axes[1, 0].set_ylabel("Jumlah baris (log)\nlog(1 + x)")
judul(fig, "Contoh sebaran sebelum dan sesudah log(1 + x)",
      "Nilai asli menumpuk di dekat nol dengan ekor sangat panjang. Setelah transformasi, pola dan kelompok nilai mulai terlihat.")
simpan(fig, "histogram_sebelum_sesudah_log")
''')

md("""
**8. Profil fitur per kelas**

Peta panas di bawah meringkas "sidik jari" tiap kelas. Untuk setiap fitur dihitung rata-rata `log(1 + x)` di tiap kelas, lalu distandarkan antar kelas (z-score per baris). Merah berarti kelas itu bernilai tinggi untuk fitur tersebut dibanding kelas lain, biru berarti rendah. Fitur hampir konstan tidak ditampilkan.
""")

code(r'''
PROFIL = [c for c in FITUR if c not in KATEGORI and kualitas.loc[c, "status"] == ""]
PROFIL = sorted(PROFIL, key=lambda c: (list(KELOMPOK).index(KELOMPOK_KOLOM[c]), FITUR.index(c)))
rata_log = np.log1p(du[PROFIL].astype("float64")).groupby(du[TARGET], observed=True).mean().reindex(KELAS).T
z_kelas = rata_log.sub(rata_log.mean(axis=1), axis=0).div(rata_log.std(axis=1).replace(0, np.nan), axis=0)

fig, ax = plt.subplots(figsize=(9.5, 12.5), layout="constrained")
im = peta_panas(ax, z_kelas, cmap=CMAP_DIV, vmin=-2.5, vmax=2.5, rotasi=35)
ax.tick_params(axis="y", labelsize=7.6)
batas, awal = [], 0
for g in KELOMPOK:
    n = sum(KELOMPOK_KOLOM[c] == g for c in PROFIL)
    if n:
        batas.append((g, awal, awal + n - 1))
        awal += n
for g, a, b in batas:
    if a > 0:
        ax.axhline(a - 0.5, color=TINTA, linewidth=1.2)
    ax.text(len(KELAS) - 0.35, (a + b) / 2, g, rotation=-90, va="center", ha="left", fontsize=7.8, color=TINTA_2)
ax.xaxis.tick_top()
ax.set_xticks(range(len(KELAS)), KELAS, rotation=35, ha="left")
bilah_warna(fig, im, ax, "z-score rata-rata log(1 + x) antar kelas: biru = lebih rendah dari kelas lain, merah = lebih tinggi", lambda v, _: angka(v, 1), lokasi="bottom")
judul(fig, "Sidik jari fitur tiap kelas",
      "Benign tampak sebagai kebalikan dari hampir semua serangan pada TTL, sedangkan Exploits, Fuzzers, dan Backdoor punya profil mirip")
simpan(fig, "profil_fitur_per_kelas")
''')

md("""
TTL (Time To Live) menempati peringkat pertama di analisis fitur Tahap 8. Grafik berikut menunjukkan alasannya: nilai TTL hampir sepenuhnya ditentukan oleh mesin pengirim di testbed UNSW-NB15, bukan oleh perilaku serangan.
""")

code(r'''
def porsi_nilai(kolom, ambang=0.005):
    tab = pd.crosstab(du[TARGET], du[kolom], normalize="index").reindex(KELAS)
    tampil = [c for c in tab.columns if tab[c].max() >= ambang]
    hasil = tab[tampil].copy()
    hasil["lain"] = tab.drop(columns=tampil).sum(axis=1)
    if hasil["lain"].max() < ambang:
        hasil = hasil.drop(columns="lain")
    return hasil


fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), layout="constrained")
for ax, kolom in zip(axes, ["MIN_TTL", "MAX_TTL"]):
    tab = porsi_nilai(kolom)
    tab.columns = [str(int(c)) if c != "lain" else c for c in tab.columns]
    im = peta_panas(ax, 100 * tab, vmin=0, vmax=100, rotasi=0, teks=lambda v: "" if v < 0.5 else angka(v, 0), ukuran=7.8)
    ax.set_title(kolom)
    ax.set_xlabel("Nilai TTL")
bilah_warna(fig, im, axes, "Porsi baris dalam kelas (%)")
benign_31 = float(((du["MIN_TTL"] == 31) & (du[TARGET] == "Benign")).sum() / (du[TARGET] == "Benign").sum())
serangan_62_254 = float((du["MIN_TTL"].isin([62, 254]) & (du[TARGET] != "Benign")).sum() / (du[TARGET] != "Benign").sum())
judul(fig, "TTL hampir memisahkan Benign dan serangan dengan sendirinya",
      f"{persen(benign_31, 1)} baris Benign punya MIN_TTL = 31, sedangkan {persen(serangan_62_254, 1)} baris serangan punya MIN_TTL = 62 atau 254")
catatan(fig, "Pola ini berasal dari jarak hop dan sistem operasi mesin di testbed. Model yang dilatih di sini belum tentu berlaku di jaringan lain dengan TTL berbeda.")
simpan(fig, "ttl_per_kelas")
''')

md("""
Boxplot di bawah membandingkan sebaran enam fitur pada sampel seimbang (maksimal 20.000 baris unik per kelas). Kotak menunjukkan kuartil 1 sampai 3, garis tengah adalah median, dan garis tipis menjangkau persentil 5 sampai 95.
""")

code(r'''
def sampel_seimbang(frame, n, seed=SEED):
    acak = np.random.default_rng(seed)
    target = np.asarray(frame[TARGET])
    idx = [acak.choice(np.flatnonzero(target == k), size=min(n, int((target == k).sum())), replace=False) for k in KELAS]
    return frame.iloc[np.sort(np.concatenate(idx))].reset_index(drop=True)


sampel_box = sampel_seimbang(du, 20_000)
fitur_box = ["IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS", "LONGEST_FLOW_PKT", "TCP_WIN_MAX_IN", "SRC_TO_DST_IAT_AVG"]

fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), layout="constrained", sharey=True)
for ax, c in zip(axes.ravel(), fitur_box):
    data = [np.log1p(sampel_box.loc[sampel_box[TARGET] == k, c].astype("float64").dropna()) for k in KELAS[::-1]]
    bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, widths=0.62, patch_artist=True,
                    medianprops={"color": TINTA, "linewidth": 1.6}, whiskerprops={"color": TINTA_2, "linewidth": 0.9},
                    capprops={"color": TINTA_2, "linewidth": 0.9})
    for kotak, k in zip(bp["boxes"], KELAS[::-1]):
        kotak.set(facecolor=SLATE_MUDA if k == "Benign" else MERAH_MUDA, edgecolor=SLATE if k == "Benign" else MERAH, linewidth=0.9)
    ax.set_yticks(range(1, len(KELAS) + 1), KELAS[::-1])
    ax.set_title(c, fontsize=9.5)
    ax.set_xlabel("log(1 + nilai)")
    ax.grid(axis="x")
    koma(ax)
judul(fig, "Sebaran fitur utama per kelas pada sampel seimbang",
      "Benign (abu) sering terpisah jelas, sedangkan antar jenis serangan (merah) kotaknya banyak tumpang tindih")
simpan(fig, "boxplot_fitur_per_kelas")
''')

md("""
**9. Protokol, aplikasi, dan port tujuan**

`PROTOCOL` adalah nomor protokol IP (6 = TCP, 17 = UDP). `L7_PROTO` adalah kode protokol aplikasi hasil deteksi nDPI. `L4_DST_PORT` adalah port tujuan. Ketiganya berupa kode, jadi yang dilihat adalah porsi tiap nilai di tiap kelas.
""")

code(r'''
nama_proto = du["PROTOCOL"].map({6: "TCP", 17: "UDP"}).fillna("lainnya")
tab_proto = pd.crosstab(du[TARGET], nama_proto, normalize="index").reindex(index=KELAS, columns=["TCP", "UDP", "lainnya"], fill_value=0)
warna_proto = {"TCP": SLATE, "UDP": MERAH, "lainnya": ABU}

fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
y = np.arange(len(KELAS))[::-1]
kiri = np.zeros(len(KELAS))
for p in tab_proto.columns:
    v = tab_proto[p].values
    ax.barh(y, 100 * v, left=kiri, color=warna_proto[p], height=0.66, edgecolor="white", linewidth=1.5, label=p)
    for yi, l, w in zip(y, kiri, v):
        if w >= 0.06:
            ax.text(l + 100 * w / 2, yi, persen(w, 0), ha="center", va="center", fontsize=8, color="white" if p != "lainnya" else TINTA)
    kiri += 100 * v
ax.set_yticks(y, KELAS)
ax.set_xlim(0, 100)
ax.set_xlabel("Porsi baris dalam kelas (%)")
ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0, -0.1))
udp_terbesar = tab_proto["UDP"].idxmax()
judul(fig, "Hampir semua kelas didominasi TCP",
      f"{udp_terbesar} punya porsi UDP terbesar ({persen(tab_proto.loc[udp_terbesar, 'UDP'], 0)}), sedangkan Analysis seluruhnya TCP. Dihitung pada data tanpa duplikat: "
      f"di data mentah Generic justru {persen(float((df.loc[df[TARGET] == 'Generic', 'PROTOCOL'] == 17).mean()), 0)} UDP karena banyak barisnya duplikat.")
simpan(fig, "protokol_per_kelas")
''')

code(r'''
def nilai_teratas(kolom, per_kelas=3):
    tab = pd.crosstab(du[TARGET], du[kolom], normalize="index").reindex(KELAS)
    pilih = []
    for k in KELAS:
        for v in tab.loc[k].sort_values(ascending=False).index[:per_kelas]:
            if v not in pilih and tab.loc[k, v] > 0.02:
                pilih.append(v)
    hasil = tab[pilih].copy()
    hasil["lain"] = 1 - hasil.sum(axis=1)
    return hasil


fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), layout="constrained")
for ax, kolom, label in [(axes[0], "L7_PROTO", "Kode L7_PROTO"), (axes[1], "L4_DST_PORT", "Port tujuan")]:
    tab = nilai_teratas(kolom)
    tab.columns = [c if c == "lain" else (angka(c, 2) if float(c) % 1 else str(int(c))) for c in tab.columns]
    im = peta_panas(ax, 100 * tab, vmin=0, vmax=100, rotasi=0, teks=lambda v: "" if v < 1 else angka(v, 0), ukuran=7.3)
    ax.set_title(kolom)
    ax.set_xlabel(label)
    ax.tick_params(axis="x", labelsize=7.8)
bilah_warna(fig, im, axes, "Porsi baris dalam kelas (%)")
judul(fig, "Protokol aplikasi dan port tujuan yang paling sering muncul di tiap kelas",
      "Kolom dipilih dari 3 nilai teratas tiap kelas. Beberapa serangan punya ciri tegas (Analysis dan Worms di L7 = 7, Reconnaissance di L7 = 11), sisanya tersebar.")
catatan(fig, "Kode L7_PROTO mengikuti penomoran nDPI, misalnya 5 = DNS dan 7 = HTTP. Kolom 'lain' adalah sisa porsi di luar nilai yang ditampilkan.")
simpan(fig, "l7_dan_port_per_kelas")
''')

md("""
**10. Alamat IP dan waktu: alasan kolom identitas dibuang**

Kolom IP dan stempel waktu tidak dipakai sebagai fitur. Bagian ini menunjukkan buktinya: kalau kolom-kolom ini dipakai, model cukup menghafal siapa pengirimnya dan kapan rekamannya, bukan mempelajari perilaku trafik.
""")

code(r'''
subnet_asal = df["IPV4_SRC_ADDR"].astype(str).str.rsplit(".", n=1).str[0] + ".0/24"
subnet_tujuan = df["IPV4_DST_ADDR"].astype(str).str.rsplit(".", n=1).str[0] + ".0/24"


def porsi_subnet(seri, ambang=0.005):
    tab = pd.crosstab(df[TARGET], seri, normalize="index").reindex(KELAS)
    urut = tab.max().sort_values(ascending=False)
    hasil = tab[urut.index[urut >= ambang]].copy()
    sisa = 1 - hasil.sum(axis=1)
    if sisa.max() >= ambang:
        hasil["lain"] = sisa
    return hasil


ip_serangan = df.loc[df[LABEL] == 1, "IPV4_SRC_ADDR"].astype(str)
ringkas_ip = pd.DataFrame({
    "IP_asal_unik": df.groupby(TARGET, observed=True)["IPV4_SRC_ADDR"].nunique(),
    "IP_tujuan_unik": df.groupby(TARGET, observed=True)["IPV4_DST_ADDR"].nunique(),
}).reindex(KELAS)
display(ringkas_ip.T)
print("IP asal seluruh baris serangan:", ", ".join(f"{ip} ({angka(n)})" for ip, n in ip_serangan.value_counts().items()))
print("Baris Benign yang berasal dari IP penyerang:", angka(int(df.loc[df[LABEL] == 0, "IPV4_SRC_ADDR"].astype(str).isin(ip_serangan.unique()).sum())))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
for ax, seri, nama in [(axes[0], subnet_asal, "Subnet asal"), (axes[1], subnet_tujuan, "Subnet tujuan")]:
    im = peta_panas(ax, 100 * porsi_subnet(seri), vmin=0, vmax=100, rotasi=20, teks=lambda v: "" if v < 0.5 else angka(v, 0), ukuran=7.8)
    ax.set_title(nama)
bilah_warna(fig, im, axes, "Porsi baris dalam kelas (%)")
judul(fig, "Seluruh serangan dikirim dari satu subnet",
      "Semua serangan dikirim dari 4 host 175.45.176.x ke subnet 149.171.126.0/24, dan tidak ada baris Benign dari sana.\nIP akan menjadi jalan pintas sempurna, sehingga kolom IP dibuang.")
simpan(fig, "subnet_per_kelas")
''')

code(r'''
waktu = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms")
celah = waktu.sort_values().diff() > pd.Timedelta(hours=6)
batas_sesi = [waktu.min()] + waktu.sort_values()[celah].tolist()
sesi = np.searchsorted(np.array(batas_sesi, dtype="datetime64[ns]"), waktu.to_numpy(), side="right") - 1
jendela = "10min"

hitung = []
for s in range(len(batas_sesi)):
    pilih = sesi == s
    h = pd.crosstab(waktu[pilih].dt.floor(jendela), df.loc[pilih, TARGET]).reindex(columns=KELAS, fill_value=0)
    h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq=jendela), fill_value=0)
    hitung.append(h)
lebar = [max(len(h), 12) for h in hitung]

fig, axes = plt.subplots(len(KELAS), len(hitung), figsize=(15, 9.5), sharex="col", gridspec_kw={"width_ratios": lebar, "hspace": 0.12, "wspace": 0.04})
fig.subplots_adjust(left=0.1, right=0.93, top=0.95, bottom=0.05)
axes = np.atleast_2d(axes)
for j, h in enumerate(hitung):
    for i, k in enumerate(KELAS):
        ax = axes[i, j]
        ax.fill_between(h.index, h[k].values, step="post", color=WARNA_KELAS[k], alpha=0.9, linewidth=0)
        ax.set_ylim(0, max(hitung[q][k].max() for q in range(len(hitung))) * 1.15 + 1)
        ax.set_yticks([])
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(ABU_MUDA)
        ax.grid(axis="x", color=ABU_MUDA)
        if j == 0:
            ax.set_ylabel(k, rotation=0, ha="right", va="center", fontsize=9, color=TINTA, labelpad=8)
        if j == len(hitung) - 1:
            ax.text(1.005, 0.35, f"puncak {angka(max(hitung[q][k].max() for q in range(len(hitung))))}", transform=ax.transAxes, fontsize=7, color=TINTA_2)
    axes[0, j].set_title(f"Sesi {j + 1}: {h.index.min():%d %b %Y}", fontsize=9.5)
    axes[-1, j].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[-1, j].tick_params(axis="x", labelsize=7.5, labelrotation=0)
judul(fig, "Kapan tiap kelas muncul selama rekaman",
      f"Jumlah aliran per {jendela.replace('min', ' menit')}, skala tiap baris berbeda. Di sesi 1 serangan hanya muncul pada dua jam pertama, Backdoor hampir seluruhnya terjadi dalam 30 menit di awal sesi 2, dan Analysis datang berkala.")
catatan(fig, "Waktu dalam UTC, dihitung dari FLOW_START_MILLISECONDS seluruh baris (termasuk duplikat). Karena pola waktu ini khas rekaman, stempel waktu dibuang dari fitur.")
simpan(fig, "pola_waktu_per_kelas")
''')

md("""
**11. Korelasi antar fitur**

Korelasi Spearman dihitung pada 200.000 baris unik acak. Spearman dipakai karena berbasis peringkat, sehingga tahan terhadap sebaran yang menceng. Urutan fitur disusun dengan hierarchical clustering (jarak 1 - |r|), sehingga fitur yang saling berkorelasi berkumpul membentuk blok.
""")

code(r'''
KORELASI = [c for c in FITUR if kualitas.loc[c, "status"] == ""]
sampel_kor = du[KORELASI].sample(n=min(200_000, len(du)), random_state=SEED).astype("float64")
sampel_kor = sampel_kor.fillna(sampel_kor.median())
r = pd.DataFrame(spearmanr(sampel_kor.to_numpy()).statistic, index=KORELASI, columns=KORELASI)
jarak = squareform(1 - r.abs().to_numpy(), checks=False).clip(min=0)
urutan = [KORELASI[i] for i in leaves_list(linkage(jarak, method="average"))]
r = r.loc[urutan, urutan]

pasangan_kuat = (r.where(np.triu(np.ones(r.shape, dtype=bool), k=1)).stack().rename("spearman").reset_index()
                 .rename(columns={"level_0": "fitur_1", "level_1": "fitur_2"}))
pasangan_kuat = pasangan_kuat[pasangan_kuat["spearman"].abs() >= 0.95].sort_values("spearman", key=abs, ascending=False)
pasangan_kuat.to_csv(RESULT_DIR / "00_korelasi_tinggi.csv", index=False)
print(f"{len(pasangan_kuat)} pasangan fitur punya |Spearman| >= 0,95")
display(pasangan_kuat.head(20).round(3))

bawah = r.where(np.tril(np.ones(r.shape, dtype=bool), k=0))
fig, ax = plt.subplots(figsize=(12.5, 11), layout="constrained")
im = peta_panas(ax, bawah, cmap=CMAP_DIV, vmin=-1, vmax=1, rotasi=90)
ax.set_xticks(range(len(urutan)), urutan, rotation=90, ha="center", fontsize=7)
ax.set_yticks(range(len(urutan)), urutan, fontsize=7)
for i, c in enumerate(urutan):
    if "_IAT_" in c:
        ax.get_xticklabels()[i].set_color(MERAH)
        ax.get_yticklabels()[i].set_color(MERAH)
bilah_warna(fig, im, ax, "Korelasi Spearman", lambda v, _: angka(v, 1))
judul(fig, "Fitur NetFlow membentuk beberapa blok yang saling berkorelasi kuat",
      f"{len(pasangan_kuat)} pasangan punya |r| >= 0,95. Nama merah adalah fitur IAT yang baru di v3.")
simpan(fig, "korelasi_spearman")
''')

md("""
**12. Fitur IAT, tambahan utama di versi 3**

Versi 3 menambahkan 8 fitur inter-packet arrival time (IAT). Bagian ini memeriksa apakah fitur tersebut membawa informasi baru: seberapa sering bernilai nol, dan seberapa kuat korelasinya dengan fitur lama.
""")

code(r'''
IAT = KELOMPOK["IAT (baru di v3)"]
nol_iat = (du[IAT] == 0).groupby(du[TARGET], observed=True).mean().reindex(KELAS).T
lama = [c for c in KORELASI if c not in IAT]
redundansi = pd.DataFrame({
    "pasangan_lama_terkuat": [r.loc[c, lama].abs().idxmax() if c in KORELASI else "(hampir konstan)" for c in IAT],
    "abs_spearman": [r.loc[c, lama].abs().max() if c in KORELASI else np.nan for c in IAT],
}, index=pd.Index(IAT, name="fitur_IAT"))
display(redundansi.round(3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
im = peta_panas(ax1, 100 * nol_iat, vmin=0, vmax=100, rotasi=30, teks=lambda v: angka(v, 0), ukuran=7.5)
ax1.set_title("Baris bernilai nol (%)")
bilah_warna(fig, im, ax1, "%")
y = np.arange(len(IAT))[::-1]
nilai = redundansi["abs_spearman"].fillna(0).values
ax2.barh(y, nilai, color=[MERAH if v >= 0.9 else SLATE for v in nilai], height=0.62)
for yi, v, p in zip(y, nilai, redundansi["pasangan_lama_terkuat"]):
    ax2.text(v + 0.01, yi, f"{angka(v, 2)}  dengan {p}" if v > 0 else "hampir selalu 0", va="center", fontsize=7.6, color=TINTA_2)
ax2.set_yticks(y, IAT, fontsize=8)
ax2.set_xlim(0, 1.75)
ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 2)))
ax2.grid(axis="x")
ax2.set_title("Korelasi terkuat dengan fitur lama (|Spearman|)")
judul(fig, "Fitur IAT sebagian besar mengulang informasi fitur lama",
      "IAT_MIN hampir selalu 0 dan IAT_MAX sangat berkorelasi dengan durasi aliran. Ini sejalan dengan ablation Tahap 8: membuang 8 fitur IAT tidak menurunkan skor secara signifikan.")
simpan(fig, "fitur_iat")
''')

md("""
**13. Seberapa terpisah kelas-kelasnya?**

Tiga sudut pandang dipakai pada sampel seimbang (maksimal 3.000 baris unik per kelas, fitur ditransformasi `log(1 + x)` lalu distandarkan):

1. **Mutual information**: seberapa banyak informasi tiap fitur tentang kelas, dihitung satu per satu.
2. **Proyeksi 2D dengan t-SNE**: gambaran kasar apakah tiap kelas membentuk gerombolan sendiri.
3. **Tetangga terdekat**: untuk setiap baris, kelas apa saja yang ada di antara 10 tetangga terdekatnya. Kalau tetangga sebuah kelas banyak berasal dari kelas lain, kedua kelas itu sulit dipisahkan oleh model apa pun.
""")

code(r'''
sampel = sampel_seimbang(du, 3_000)
FITUR_SEP = [c for c in FITUR if kualitas.loc[c, "status"] == ""]
mentah_sep = sampel[FITUR_SEP].astype("float64")
X_sep = StandardScaler().fit_transform(np.log1p(mentah_sep.fillna(mentah_sep.median())))
y_sep = np.asarray(sampel[TARGET])
print("Ukuran sampel per kelas:", sampel[TARGET].value_counts().reindex(KELAS).to_dict())

t0 = time.perf_counter()
mi = pd.Series(mutual_info_classif(X_sep, y_sep, discrete_features=[c in KATEGORI for c in FITUR_SEP], n_neighbors=5, random_state=SEED),
               index=FITUR_SEP, name="mutual_information").sort_values(ascending=False)
mi.to_frame().assign(kelompok=[KELOMPOK_KOLOM[c] for c in mi.index]).to_csv(RESULT_DIR / "00_mutual_information.csv")
print(f"Mutual information selesai dalam {angka(time.perf_counter() - t0, 1)} detik")

teratas = mi[::-1]
peringkat_iat = [i + 1 for i, c in enumerate(mi.index) if "_IAT_" in c]
fig, ax = plt.subplots(figsize=(10, 11), layout="constrained")
ax.barh(teratas.index, teratas.values, color=[MERAH if "_IAT_" in c else SLATE for c in teratas.index], height=0.66)
for i, (c, v) in enumerate(teratas.items()):
    ax.text(v + 0.01, i, f"{angka(v, 2)}   {KELOMPOK_KOLOM[c]}", va="center", fontsize=7.6, color=TINTA_2)
ax.set_xlim(0, teratas.max() * 1.45)
ax.set_xlabel("Mutual information dengan kelas (nat)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 1)))
ax.grid(axis="x")
ax.tick_params(axis="y", labelsize=7.8)
ax.margins(y=0.008)
ax.legend(handles=[Patch(color=MERAH, label="fitur IAT (baru di v3)"), Patch(color=SLATE, label="fitur lain")], loc="lower right")
judul(fig, f"Peringkat informasi tiap fitur tentang kelas: {mi.index[0]}, {mi.index[1]}, dan {mi.index[2]} teratas",
      f"Fitur IAT terbaik baru muncul di peringkat {min(peringkat_iat)} dari {len(mi)}. Dihitung pada sampel seimbang, jadi kelas kecil ikut berbobot sama.")
simpan(fig, "mutual_information")
''')

code(r'''
t0 = time.perf_counter()
pca = PCA(random_state=SEED).fit(X_sep)
kumulatif = np.cumsum(pca.explained_variance_ratio_)
print(f"PCA: 2 komponen pertama menjelaskan {persen(kumulatif[1], 1)} variasi, butuh {int(np.searchsorted(kumulatif, 0.9) + 1)} komponen untuk 90%")
Z = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", random_state=SEED, n_jobs=-1).fit_transform(X_sep)
print(f"t-SNE selesai dalam {angka(time.perf_counter() - t0, 1)} detik")

fig, axes = plt.subplots(2, 5, figsize=(16, 7), layout="constrained", sharex=True, sharey=True)
for ax, k in zip(axes.ravel(), KELAS):
    pilih = y_sep == k
    ax.scatter(Z[~pilih, 0], Z[~pilih, 1], s=1.2, color=ABU_MUDA, rasterized=True, linewidths=0)
    ax.scatter(Z[pilih, 0], Z[pilih, 1], s=3.5 if pilih.sum() > 500 else 9, color=WARNA_KELAS[k], rasterized=True, linewidths=0, alpha=0.85)
    ax.set_title(f"{k}  (n = {angka(pilih.sum())})", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_facecolor((0.985, 0.985, 0.985))
judul(fig, "Proyeksi t-SNE: tiap panel menyorot satu kelas di atas semua sampel",
      "Benign membentuk wilayah sendiri. Exploits, Fuzzers, Backdoor, DoS, dan Analysis tersebar di wilayah yang sama, sedangkan Generic dan Reconnaissance lebih mengelompok.")
catatan(fig, "t-SNE hanya menjaga kedekatan lokal: jarak antar gerombolan dan ukurannya tidak bermakna.")
simpan(fig, "tsne_per_kelas")
''')

code(r'''
nn = NearestNeighbors(n_neighbors=11, n_jobs=-1).fit(X_sep)
_, tetangga = nn.kneighbors(X_sep)
label_tetangga = y_sep[tetangga[:, 1:]]
kedekatan = pd.DataFrame([[np.mean(label_tetangga[y_sep == a] == b) for b in KELAS] for a in KELAS], index=KELAS, columns=KELAS)
kedekatan.index.name = "kelas_asal"
kedekatan.to_csv(RESULT_DIR / "00_tetangga_knn.csv")

cm_file = RESULT_DIR / "06_confusion_matrix_5_model.npz"
ada_cm = cm_file.exists()
if ada_cm:
    arsip = np.load(cm_file)
    nama_model = str(arsip["nama"][0])
    cm = pd.DataFrame(arsip["cm0"], index=arsip["kelas"], columns=arsip["kelas"]).reindex(index=KELAS, columns=KELAS)
    salah_model = cm.div(cm.sum(axis=1), axis=0)

fig, axes = plt.subplots(1, 2 if ada_cm else 1, figsize=(15.5 if ada_cm else 8.5, 6.4), layout="constrained")
axes = np.atleast_1d(axes)
im = peta_panas(axes[0], 100 * kedekatan, vmin=0, vmax=100, teks=lambda v: "" if v < 0.5 else angka(v, 0), ukuran=7.8)
axes[0].set_title("Kelas 10 tetangga terdekat di ruang fitur (EDA)")
axes[0].set_ylabel("Kelas asal")
axes[0].set_xlabel("Kelas tetangga")
if ada_cm:
    peta_panas(axes[1], 100 * salah_model, vmin=0, vmax=100, teks=lambda v: "" if v < 0.5 else angka(v, 0), ukuran=7.8)
    axes[1].set_title(f"Confusion matrix data uji, {nama_model} (Tahap 6)")
    axes[1].set_ylabel("Kelas sebenarnya")
    axes[1].set_xlabel("Kelas tebakan")
kemurnian = pd.Series(np.diag(kedekatan), index=KELAS, name="kemurnian_tetangga")
keterangan = "Kiri dihitung tanpa model apa pun. Diagonal menunjukkan seberapa murni lingkungan sebuah kelas."
if ada_cm:
    luar_diagonal = ~np.eye(len(KELAS), dtype=bool)
    rho = spearmanr(kedekatan.to_numpy()[luar_diagonal], salah_model.to_numpy()[luar_diagonal]).statistic
    keterangan += f" Korelasi Spearman sel luar diagonal kiri dan kanan: {angka(rho, 2)}."
    print(f"Korelasi Spearman antara kedekatan tetangga dan kesalahan model (sel luar diagonal): {angka(rho, 2)}")
bilah_warna(fig, im, axes, "Porsi baris (%)")
judul(fig, "Kelas yang bertetangga di ruang fitur adalah kelas yang nanti tertukar oleh model", keterangan)
simpan(fig, "tetangga_vs_confusion")

if ada_cm:
    display(pd.DataFrame({"kemurnian_tetangga": kemurnian, "recall_model": pd.Series(np.diag(salah_model), index=KELAS)}).round(3))
else:
    display(kemurnian.round(3).to_frame())
''')

md("""
**14. Ringkasan temuan EDA dan dampaknya ke tahap berikutnya**

| No | Temuan | Bukti di notebook ini | Dampak ke Tahap 1-9 |
|---|---|---|---|
| 1 | Data sangat timpang: Benign 94,6%, Worms hanya 158 baris (rasio 14.163 : 1) | Bagian 5 | Metrik utama macro-F1. Model yang selalu menebak Benign sudah mendapat akurasi 94,6% tetapi macro-F1 hanya 0,097. Data latih Benign dikurangi, dan `class_weight=balanced` diuji saat tuning. |
| 2 | 40,6% baris adalah duplikat (960.324 baris), hampir semuanya Benign | Bagian 6 | Duplikat dihapus sebelum data dibagi, supaya baris kembar tidak muncul di data latih dan data uji sekaligus. Data tersisa 1.405.100 baris. |
| 3 | Ada label ambigu (fitur sama, label berbeda), hanya antar jenis serangan dan paling banyak di Generic (71% barisnya) | Bagian 6 | Skor sempurna mustahil: batas atas akurasi 99,90% tanpa duplikat. Pasangan ambigu terbanyak adalah Fuzzers dan Exploits, pasangan yang juga paling sering tertukar di Tahap 7. |
| 4 | Tidak ada nilai negatif. Ada 181.561 nilai tak hingga di dua kolom laju byte | Bagian 4 | Nilai tak hingga diubah menjadi kosong lalu diisi median data latih. |
| 5 | `SRC_TO_DST_IAT_MIN` dan `DST_TO_SRC_IAT_MIN` hampir selalu 0 | Bagian 4 dan 12 | Kedua kolom hampir tidak membawa informasi. Kandidat untuk dibuang pada penelitian berikutnya. |
| 6 | Fitur hitungan sangat menceng (median skewness 9,3) | Bagian 7 | Transformasi `log(1 + x)` dipakai sebelum standardisasi dan menurunkan median skewness ke 0,59. |
| 7 | Semua serangan berasal dari 4 host 175.45.176.x, dan tidak ada Benign dari sana | Bagian 10 | IP dibuang. Kalau dipakai, model cukup menghafal alamat pengirim. |
| 8 | Tiap jenis serangan muncul pada jam tertentu selama rekaman | Bagian 10 | Stempel waktu dibuang supaya model tidak menghafal jadwal rekaman. |
| 9 | TTL hampir memisahkan Benign dan serangan dengan sendirinya (Benign 31/32, serangan 62/63 atau 254/255) | Bagian 8 | Menjelaskan kenapa TTL menjadi fitur terpenting di Tahap 8 dan FAR sangat kecil. Ini artefak testbed, jadi model perlu diuji di jaringan lain sebelum dipakai. |
| 10 | 18 pasangan fitur punya korelasi Spearman di atas 0,95 | Bagian 11 | Permutation importance di Tahap 8 dihitung per kelompok fitur yang berkorelasi. |
| 11 | Fitur IAT baru di v3 sangat berkorelasi dengan fitur durasi dan laju (sekitar 0,89 sampai 0,93), dan peringkat mutual information terbaiknya hanya 26 dari 45 | Bagian 12 dan 13 | Sejalan dengan ablation Tahap 8: membuang 8 fitur IAT tidak menurunkan macro-F1 secara signifikan. |
| 12 | Di ruang fitur, Benign 99,5% dikelilingi Benign, tetapi Exploits, DoS, dan Backdoor hanya 33-38% dikelilingi kelasnya sendiri | Bagian 13 | Pola tetangga ini berkorelasi 0,77 dengan confusion matrix model di Tahap 6. Kelas yang sulit (Backdoor, DoS) memang sudah tumpang tindih di data, sebelum model apa pun dilatih. |

Kesimpulan EDA: deteksi Benign lawan serangan relatif mudah (terbantu TTL), sedangkan membedakan jenis serangan sulit karena profil fiturnya tumpang tindih dan sebagian labelnya ambigu. Karena itu fokus perbaikan berikutnya adalah kelas serangan yang tumpang tindih, bukan akurasi keseluruhan.
""")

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
