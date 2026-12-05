"""Semua gambar paper. Satu fungsi per gambar, data dibaca dari data/ dan ../../results/.

Gaya mengikuti notebook EDA (Tahap 0): Benign abu kebiruan, serangan atau sorotan merah,
heatmap berurutan merah, divergen biru-abu-merah. Font Calibri agar menyatu dengan isi paper.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter

SKRIP = Path(__file__).resolve().parent
HASIL = SKRIP.parents[1] / "results"
DATA = SKRIP / "data"
FIG = SKRIP / "figures"
FIG.mkdir(exist_ok=True)

KELAS = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS", "Backdoor", "Shellcode", "Analysis", "Worms"]
LEBAR = 6.4

MERAH = (0.757, 0.016, 0.016)
MERAH_MUDA = (0.973, 0.808, 0.796)
SLATE = (0.357, 0.420, 0.498)
SLATE_MUDA = (0.812, 0.835, 0.863)
BIRU = (0.145, 0.490, 0.878)
ABU = (0.780, 0.780, 0.780)
ABU_MUDA = (0.925, 0.925, 0.925)
TINTA = (0.098, 0.098, 0.098)
TINTA_2 = (0.400, 0.400, 0.400)
CMAP_SEQ = LinearSegmentedColormap.from_list("merah", [(1, 1, 1), (0.988, 0.878, 0.863), (0.937, 0.541, 0.502), MERAH, (0.42, 0, 0)])
CMAP_DIV = LinearSegmentedColormap.from_list("bm", [(0.055, 0.239, 0.494), BIRU, (0.937, 0.937, 0.937), (0.925, 0.275, 0.278), (0.42, 0, 0)])

plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"], "font.size": 8.5, "text.color": TINTA,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.labelsize": 8.5, "axes.labelcolor": TINTA_2, "axes.edgecolor": ABU, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": (0.906, 0.906, 0.906), "grid.linewidth": 0.7,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "legend.frameon": False, "legend.fontsize": 7.8,
    "figure.facecolor": "white", "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})


def angka(v, d=0):
    return f"{v:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def koma(ax, sumbu="x", d=None):
    f = FuncFormatter(lambda v, _: angka(v, d if d is not None else (0 if float(v).is_integer() else 1)))
    (ax.xaxis if sumbu == "x" else ax.yaxis).set_major_formatter(f)


def tumpang_tindih(fig, toleransi=1.5):
    """Kembalikan pasangan teks yang kotaknya saling menimpa (dipakai checks.py)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    teks = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0]
    kotak = []
    for t in teks:
        try:
            kotak.append((t, t.get_window_extent(rend)))
        except Exception:
            continue
    masalah = []
    for i in range(len(kotak)):
        for j in range(i + 1, len(kotak)):
            a, b = kotak[i][1], kotak[j][1]
            lebar = min(a.x1, b.x1) - max(a.x0, b.x0)
            tinggi = min(a.y1, b.y1) - max(a.y0, b.y0)
            ra, rb = kotak[i][0].get_rotation() % 180, kotak[j][0].get_rotation() % 180
            if ra == rb and ra not in (0, 90):
                continue
            if lebar > toleransi and tinggi > toleransi:
                masalah.append((kotak[i][0].get_text()[:40], kotak[j][0].get_text()[:40]))
    return masalah


DAFTAR = []


def gambar(fungsi):
    DAFTAR.append(fungsi)
    return fungsi


def peta_panas(ax, data, cmap=CMAP_SEQ, vmin=0, vmax=1, fmt=None, ukuran=7, ambang=0.55, rotasi=0):
    nilai = data.to_numpy(dtype=float)
    im = ax.imshow(nilai, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(data.shape[1]), [str(c) for c in data.columns], rotation=rotasi, ha="right" if rotasi else "center")
    ax.set_yticks(range(data.shape[0]), [str(i) for i in data.index])
    ax.set_xticks(np.arange(data.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.add_patch(plt.Rectangle((-0.5, -0.5), data.shape[1], data.shape[0], fill=False, edgecolor="white", linewidth=2.4, clip_on=False))
    if fmt:
        norma = im.norm(np.ma.masked_invalid(nilai))
        for i in range(nilai.shape[0]):
            for j in range(nilai.shape[1]):
                s = fmt(nilai[i, j])
                if s:
                    terang = (not np.ma.is_masked(norma[i, j])) and norma[i, j] > ambang
                    ax.text(j, i, s, ha="center", va="center", fontsize=ukuran, color="white" if terang else TINTA)
    return im


def bilah(fig, im, ax, label, lokasi="right"):
    cb = fig.colorbar(im, ax=ax, location=lokasi, fraction=0.04, pad=0.02, aspect=28)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7, colors=TINTA_2)
    cb.set_label(label, fontsize=7.5, color=TINTA_2)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 0 if float(v).is_integer() else 1)))
    return cb


@gambar
def fig01_alur_penelitian():
    fig, ax = plt.subplots(figsize=(LEBAR, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")
    kotak = [
        ("1  Data mentah", "NF-UNSW-NB15-v3\n2.365.424 aliran, 55 kolom\n10 kelas"),
        ("2  EDA", "kualitas data, duplikat,\nlabel ambigu, jalan pintas\n(TTL, IP, waktu)"),
        ("3  Pembersihan & split", "buang 6 kolom identitas\nhapus 960.324 duplikat\nlatih/validasi/uji 70/15/15"),
        ("4  Preprocessing", "one-hot 2 kolom kategori\nlog(1 + x), standardisasi\n47 fitur menjadi 77 kolom"),
        ("8  Analisis", "kesalahan klasifikasi,\nSHAP, permutation imp.,\nablation IAT, waktu"),
        ("7  Evaluasi data uji", "16 model + 2 GCN\npaired bootstrap 10.000 kali\nkoreksi Holm"),
        ("6  Tuning 3 terbaik", "GridSearch vs TPE (Optuna)\n24 percobaan per metode\ndengan CV vs tanpa CV"),
        ("5  Uji 11 metode", "10 metode + GCN\n(termasuk 2 hybrid)\ndinilai di data validasi"),
    ]
    w, h = 22.2, 15.5
    xs = [1, 26, 51, 76]
    for i, (judul, isi) in enumerate(kotak):
        baris = 0 if i < 4 else 1
        x = xs[i % 4]
        y = 24.5 if baris == 0 else 3
        uji = judul.startswith("7")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    facecolor=MERAH_MUDA if uji else (0.965, 0.969, 0.976),
                                    edgecolor=MERAH if uji else SLATE, linewidth=1.1 if uji else 0.8))
        ax.text(x + 1.3, y + h - 3.2, judul, fontsize=7.4, fontweight="bold", va="center", color=TINTA)
        ax.text(x + 1.3, y + h - 6.8, isi, fontsize=6.3, va="top", color=TINTA_2, linespacing=1.4)

    def panah(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=SLATE, linewidth=1))

    for x in xs[:3]:
        panah(x + w + 0.2, 32.25, x + 25 - 0.2, 32.25)
    panah(87.1, 24.5, 87.1, 18.7)
    for x in xs[1:][::-1]:
        panah(x - 0.2, 10.75, x - 25 + w + 0.2, 10.75)
    ax.text(37.1, 0.4, "data uji baru dibuka di langkah 7", fontsize=6.8, color=MERAH, ha="center", style="italic")
    return fig


@gambar
def fig02_data_kelas():
    st = pd.read_csv(HASIL / "00_status_duplikat_per_kelas.csv", index_col=0).reindex(KELAS)
    jumlah = st[["unik", "duplikat", "ambigu"]].sum(axis=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 2.85), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1]})
    y = np.arange(len(KELAS))[::-1]
    a1.barh(y, jumlah.values, color=[SLATE if k == "Benign" else MERAH for k in KELAS], height=0.66)
    for yi, v in zip(y, jumlah.values):
        a1.text(v * 1.15, yi, angka(v), va="center", fontsize=7)
    a1.set_xscale("log")
    a1.set_xlim(80, 3e8)
    a1.set_xticks([1e2, 1e4, 1e6])
    koma(a1)
    a1.set_yticks(y, KELAS)
    a1.set_xlabel("Jumlah aliran (skala log)")
    a1.grid(axis="x")
    a1.set_title("(a) Jumlah aliran per kelas")
    porsi = st[["unik", "duplikat", "ambigu"]].div(jumlah, axis=0)
    kiri = np.zeros(len(KELAS))
    warna = {"unik": SLATE, "duplikat": SLATE_MUDA, "ambigu": MERAH}
    label = {"unik": "unik", "duplikat": "duplikat", "ambigu": "ambigu"}
    for s in ["unik", "duplikat", "ambigu"]:
        a2.barh(y, 100 * porsi[s].values, left=kiri, color=warna[s], height=0.66, edgecolor="white", linewidth=0.8, label=label[s])
        kiri += 100 * porsi[s].values
    for yi, a in zip(y, porsi["ambigu"].values):
        a2.text(101.5, yi, angka(100 * a, 1) + "%", va="center", fontsize=7, color=MERAH if a >= 0.05 else TINTA_2)
    a2.set_yticks(y, [])
    a2.set_xlim(0, 113)
    a2.set_xticks([0, 25, 50, 75, 100])
    a2.set_xlabel("Porsi aliran dalam kelas (%)")
    a2.set_title("(b) Status duplikat dan ambigu")
    a2.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.45, -0.2), handlelength=1.2, columnspacing=1)
    return fig


@gambar
def fig03_jalan_pintas():
    ttl = pd.read_csv(DATA / "min_ttl_per_kelas.csv", index_col=0).reindex(KELAS)
    sub = pd.read_csv(DATA / "subnet_asal_per_kelas.csv", index_col=0).reindex(KELAS)
    sub = sub[["175.45.176.0/24", "59.166.0.0/24", "149.171.126.0/24"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 2.9), layout="constrained")
    im = peta_panas(a1, 100 * ttl, vmax=100, fmt=lambda v: "" if v < 0.5 else angka(v, 0))
    a1.set_title("(a) Nilai MIN_TTL (%)")
    a1.set_xlabel("MIN_TTL")
    peta_panas(a2, 100 * sub, vmax=100, fmt=lambda v: "" if v < 0.5 else angka(v, 0))
    a2.tick_params(axis="x", labelsize=6.8)
    a2.set_yticks(range(len(KELAS)), [])
    a2.set_title("(b) Subnet asal (%)")
    bilah(fig, im, [a1, a2], "Porsi aliran dalam kelas (%)")
    return fig


@gambar
def fig04_validasi_11_metode():
    t3 = pd.read_csv(HASIL / "03_hasil_tahap3_validasi.csv")
    gcn = pd.read_csv(HASIL / "03b_hasil_gcn.csv")
    data = pd.concat([t3[["model", "kelompok", "macro_F1"]],
                      pd.DataFrame({"model": gcn["model"], "kelompok": "Graph", "macro_F1": gcn["macro_F1_validasi"]})])
    data = data.sort_values("macro_F1")
    warna = {"Hybrid": MERAH, "Graph": BIRU}
    fig, ax = plt.subplots(figsize=(LEBAR, 2.95), layout="constrained")
    y = np.arange(len(data))
    ax.barh(y, 100 * data["macro_F1"], color=[warna.get(k, SLATE) for k in data["kelompok"]], height=0.66)
    for yi, v in zip(y, data["macro_F1"]):
        ax.text(100 * v + 0.6, yi, angka(100 * v, 1), va="center", fontsize=7)
    ax.set_yticks(y, data["model"])
    ax.set_xlim(0, 72)
    ax.set_xlabel("Macro-F1 data validasi (%)")
    ax.grid(axis="x")
    ax.legend(handles=[Patch(color=MERAH, label="hybrid"), Patch(color=BIRU, label="graph-based (GCN)"), Patch(color=SLATE, label="metode lain")],
              loc="lower right")
    return fig


@gambar
def fig05_tuning():
    r = pd.read_csv(HASIL / "05_ringkasan_tuning.csv")
    fan = pd.read_csv(HASIL / "05_kepentingan_fanova.csv")
    model = ["Random Forest", "Extra Trees", "XGBoost"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 2.45), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})
    gaya = {"Sebelum tuning (nilai bawaan)": ("o", ABU, "bawaan"), "GridSearch terbaik": ("s", SLATE, "GridSearch"), "TPE terbaik": ("D", MERAH, "TPE")}
    for i, m in enumerate(model):
        s = r[r["model"] == m]
        nilai = {v: float(s.loc[s["versi"] == v, "macro_F1"].iloc[0]) for v in gaya}
        a1.hlines(i, min(nilai.values()) * 100, max(nilai.values()) * 100, color=ABU, linewidth=1.5, zorder=1)
        for v, (mk, wr, _) in gaya.items():
            a1.scatter(100 * nilai[v], i, marker=mk, color=wr, s=30, zorder=3, edgecolor="white", linewidth=0.6)
    a1.set_yticks(range(3), model)
    a1.invert_yaxis()
    a1.set_ylim(2.6, -0.6)
    a1.set_xlim(59.5, 64.5)
    koma(a1)
    a1.set_xlabel("Macro-F1 data validasi (%)")
    a1.grid(axis="x")
    a1.set_title("(a) Sebelum dan sesudah tuning")
    a1.legend(handles=[plt.Line2D([], [], marker=mk, color=wr, linestyle="", label=lb, markersize=5) for mk, wr, lb in gaya.values()],
              loc="upper center", bbox_to_anchor=(0.45, -0.28), ncols=3, handletextpad=0.2, columnspacing=0.8)
    hp = ["n_estimators", "max_features", "min_samples_leaf", "learning_rate", "max_depth", "class_weight"]
    tab = fan[fan["dari_percobaan"] == "TPE"].pivot(index="hyperparameter", columns="model", values="kepentingan").reindex(index=hp, columns=model)
    tab.columns = ["RF", "ET", "XGB"]
    im = peta_panas(a2, tab, fmt=lambda v: "" if np.isnan(v) else angka(v, 2), ukuran=6.8)
    a2.set_title("(b) Kepentingan fANOVA (TPE)")
    a2.tick_params(axis="y", labelsize=7.2)
    return fig


@gambar
def fig06_cv_vs_tanpa_cv():
    c = pd.read_csv(HASIL / "05c_ringkasan_cv_vs_tanpa_cv.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 2.25), layout="constrained")
    y = np.arange(len(c))
    lebar = 0.36
    for yi, a, b in zip(y, c["macro_F1_uji_tanpa_CV"], c["macro_F1_uji_CV"]):
        a1.hlines(yi, 100 * min(a, b), 100 * max(a, b), color=ABU, linewidth=1.5, zorder=1)
        a1.scatter(100 * a, yi, s=30, color=SLATE, zorder=3, edgecolor="white", linewidth=0.6)
        a1.scatter(100 * b, yi, s=30, color=MERAH, marker="D", zorder=3, edgecolor="white", linewidth=0.6)
        kiri, kanan = (a, b) if a <= b else (b, a)
        a1.text(100 * kiri - 0.05, yi + 0.3, angka(100 * kiri, 2), ha="right", fontsize=6.6, color=SLATE if kiri == a else MERAH)
        if abs(a - b) > 1e-9:
            a1.text(100 * kanan + 0.05, yi + 0.3, angka(100 * kanan, 2), ha="left", fontsize=6.6, color=SLATE if kanan == a else MERAH)
    a1.set_yticks(y, c["model"])
    a1.invert_yaxis()
    a1.set_ylim(2.6, -0.6)
    a1.set_xlim(63, 65.2)
    koma(a1)
    a1.set_xlabel("Macro-F1 data uji (%)")
    a1.grid(axis="x")
    a1.set_title("(a) Skor uji konfigurasi terpilih")
    a2.barh(y - lebar / 2, c["menit_tanpa_CV"], height=lebar, color=SLATE)
    a2.barh(y + lebar / 2, c["menit_CV"], height=lebar, color=MERAH)
    for yi, a, b in zip(y, c["menit_tanpa_CV"], c["menit_CV"]):
        a2.text(a + 3, yi - lebar / 2, angka(a, 0), va="center", fontsize=6.8)
        a2.text(b + 3, yi + lebar / 2, angka(b, 0), va="center", fontsize=6.8)
    a2.set_yticks(y, [])
    a2.invert_yaxis()
    a2.set_xlim(0, 235)
    a2.set_xlabel("Waktu GridSearch (menit)")
    a2.grid(axis="x")
    a2.set_title("(b) Biaya komputasi")
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=SLATE, linestyle="", label="tanpa CV (satu set validasi)"), plt.Line2D([], [], marker="D", color=MERAH, linestyle="", label="5-fold CV")],
               loc="outside lower center", ncols=2)
    return fig


@gambar
def fig07_hasil_uji():
    b = pd.read_csv(HASIL / "06_bootstrap_selisih.csv").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(LEBAR, 3.7), layout="constrained")
    y = np.arange(len(b))
    tuned = ~b["model"].str.contains("Tahap 3")
    seri = b["bisa_dibedakan"].isin(["belum", "model terbaik"])
    ax.axvspan(100 * b.loc[seri, "macro_F1_uji"].min() - 0.3, 100 * b["macro_F1_uji"].max() + 0.3, color=MERAH_MUDA, alpha=0.45, linewidth=0)
    ax.errorbar(100 * b["macro_F1_uji"], y, xerr=196 * b["sd_bootstrap_macro_F1"], fmt="none", ecolor=ABU, elinewidth=1.2, capsize=0)
    ax.scatter(100 * b["macro_F1_uji"], y, c=[MERAH if t else SLATE for t in tuned], s=26, zorder=3, edgecolor="white", linewidth=0.6)
    for yi, v in zip(y, b["macro_F1_uji"]):
        ax.text(100 * v, yi + 0.38, angka(100 * v, 1), ha="center", fontsize=6.4, color=TINTA_2)
    ax.set_yticks(y, [m.replace(" | Tahap 3 (bawaan)", " (bawaan)").replace(" | ", " · ") for m in b["model"]])
    ax.set_xlim(40, 69)
    ax.set_ylim(-0.7, len(b) - 0.3)
    ax.set_xlabel("Macro-F1 data uji (%), garis = interval 95% bootstrap")
    ax.grid(axis="x")
    ax.text(100 * b.loc[seri, "macro_F1_uji"].min() - 0.5, 1.5, "tidak berbeda signifikan\ndengan model terbaik", ha="right", fontsize=6.8, color=MERAH)
    ax.legend(handles=[Patch(color=MERAH, label="hasil tuning"), Patch(color=SLATE, label="pengaturan bawaan")], loc="lower right")
    return fig


@gambar
def fig08_f1_per_kelas():
    p = pd.read_csv(HASIL / "06_per_kelas_uji.csv")
    g = pd.read_csv(HASIL / "03b_f1_per_kelas_gcn.csv")
    pilih = [("Extra Trees", "GridSearch", "Extra Trees (GridSearch)"), ("Random Forest", "GridSearch", "Random Forest (GridSearch)"),
             ("XGBoost", "TPE", "XGBoost (TPE)"), ("kNN", "Tahap 3 (bawaan)", "kNN"), ("Autoencoder + XGBoost", "Tahap 3 (bawaan)", "Autoencoder + XGBoost"),
             ("Decision Tree", "Tahap 3 (bawaan)", "Decision Tree"), ("CNN-LSTM", "Tahap 3 (bawaan)", "CNN-LSTM"), ("MLP", "Tahap 3 (bawaan)", "MLP"),
             ("Logistic Regression", "Tahap 3 (bawaan)", "Logistic Regression")]
    baris = {lb: p[(p["model"] == m) & (p["versi"] == v)].set_index("kelas")["F1"] for m, v, lb in pilih}
    baris["GCN berbobot"] = g[g["model"] == "GCN berbobot"].set_index("kelas")["F1_uji"]
    tab = pd.DataFrame(baris).T[KELAS]
    urut = list(tab.index[:3]) + ["kNN", "Autoencoder + XGBoost", "Decision Tree", "CNN-LSTM", "MLP", "GCN berbobot", "Logistic Regression"]
    tab = tab.loc[urut]
    fig, ax = plt.subplots(figsize=(LEBAR, 3.25), layout="constrained")
    im = peta_panas(ax, tab, fmt=lambda v: angka(v, 2), rotasi=30, ukuran=6.6)
    bilah(fig, im, ax, "F1 data uji")
    return fig


@gambar
def fig09_confusion_matrix():
    cm = pd.read_csv(DATA / "cm_extra_trees_gridsearch.csv", index_col=0).reindex(index=KELAS, columns=KELAS)
    pr = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(LEBAR * 0.86, 3.6), layout="constrained")
    im = peta_panas(ax, 100 * pr, vmin=0, vmax=100, fmt=lambda v: "" if v < 0.5 else angka(v, 0), rotasi=35, ukuran=6.8)
    ax.set_xlabel("Kelas tebakan")
    ax.set_ylabel("Kelas sebenarnya")
    bilah(fig, im, ax, "Persen dari kelas sebenarnya")
    return fig


@gambar
def fig10_tetangga_vs_kesalahan():
    t = pd.read_csv(HASIL / "00_tetangga_knn.csv", index_col=0).reindex(index=KELAS, columns=KELAS)
    cm = pd.read_csv(DATA / "cm_extra_trees_gridsearch.csv", index_col=0).reindex(index=KELAS, columns=KELAS)
    pr = cm.div(cm.sum(axis=1), axis=0)
    rho = float(pd.read_csv(DATA / "spearman_tetangga_vs_cm.csv", index_col=0).iloc[0, 0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 3.05), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]})
    peta_panas(a1, 100 * t, vmin=0, vmax=100, fmt=lambda v: "" if v < 1 else angka(v, 0), rotasi=40, ukuran=6.2)
    a1.set_title("(a) Kelas 10 tetangga terdekat (%)")
    a1.set_ylabel("Kelas asal")
    luar = ~np.eye(len(KELAS), dtype=bool)
    x, yv = 100 * t.to_numpy()[luar], 100 * pr.to_numpy()[luar]
    pasangan = [(a, b) for a in KELAS for b in KELAS if a != b]
    a2.scatter(x, yv, s=14, color=SLATE, alpha=0.75, edgecolor="white", linewidth=0.4)
    sorot = np.argsort(-yv)[:4]
    a2.scatter(x[sorot], yv[sorot], s=22, color=MERAH, zorder=3)
    posisi = {("Analysis", "Exploits"): (6, -3, "left"), ("Backdoor", "Fuzzers"): (-9, 3, "right"),
              ("DoS", "Exploits"): (-6, -15, "right"), ("Backdoor", "Exploits"): (5, -12, "left")}
    for i in sorot:
        a, b = pasangan[i]
        dx, dy, ha = posisi.get((a, b), (5, 3, "left"))
        a2.annotate(f"{a} ke {b}", (x[i], yv[i]), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color=MERAH, ha=ha)
    a2.set_xlim(-1, 24)
    a2.set_xlabel("Porsi tetangga dari kelas lain (%)")
    a2.set_ylabel("Porsi tertukar oleh model (%)")
    a2.grid(True)
    a2.set_title("(b) Tetangga vs kesalahan model")
    a2.text(0.97, 0.45, f"Spearman ρ = {angka(rho, 2)}", transform=a2.transAxes, ha="right", va="top", fontsize=7.2, color=TINTA)
    return fig


@gambar
def fig11_fitur():
    pk = pd.read_csv(HASIL / "08_permutation_importance_per_kelompok.csv")
    sh = pd.read_csv(HASIL / "08_shap_exploits_ke_fuzzers.csv").head(8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LEBAR, 2.95), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    top = pk.sort_values("rata2", ascending=False).head(8).iloc[::-1]
    nama = {"MIN_TTL + MAX_TTL + MIN_IP_PKT_LEN": "TTL + MIN_IP_PKT_LEN", "OUT_BYTES + RETRANSMITTED_OUT_BYTES": "OUT_BYTES (+retrans.)",
            "LONGEST_FLOW_PKT + MAX_IP_PKT_LEN": "paket terpanjang", "IN_BYTES + RETRANSMITTED_IN_BYTES": "IN_BYTES (+retrans.)",
            "ICMP_TYPE + ICMP_IPV4_TYPE": "tipe ICMP", "TCP_FLAGS + CLIENT_TCP_FLAGS": "TCP flags (klien)"}
    y = np.arange(len(top))
    a1.barh(y, top["rata2"], color=SLATE, height=0.62, label="rata-rata 3 model")
    for m, mk in [("Random Forest", "o"), ("Extra Trees", "s"), ("XGBoost", "D")]:
        a1.scatter(top[m], y, marker=mk, s=12, color=MERAH, zorder=3, label=m)
    a1.set_yticks(y, [nama.get(u, u) for u in top["unit"]])
    a1.set_xlabel("Penurunan macro-F1 saat diacak")
    koma(a1, d=1)
    a1.grid(axis="x")
    a1.set_title("(a) Permutation importance per kelompok")
    a1.legend(loc="lower right", fontsize=6.8, handletextpad=0.3)
    s = sh.iloc[::-1]
    y2 = np.arange(len(s))
    a2.barh(y2, s["selisih_ke_Fuzzers"], color=MERAH, height=0.62)
    a2.set_yticks(y2, s["fitur"])
    a2.set_xlabel("Selisih SHAP ke arah Fuzzers")
    a2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 2)))
    a2.set_xticks([0, 0.05, 0.1])
    a2.grid(axis="x")
    a2.set_title("(b) Pendorong Exploits ke Fuzzers")
    return fig


@gambar
def fig12_hybrid():
    h = pd.read_csv(HASIL / "07_f1_per_kelas_hybrid.csv").set_index("kelas").reindex(KELAS)
    fig, ax = plt.subplots(figsize=(LEBAR, 2.6), layout="constrained")
    x = np.arange(len(KELAS))
    w = 0.38
    ax.bar(x - w / 2, h["selisih_AE"], width=w, color=MERAH, label="Autoencoder + XGBoost dikurangi XGBoost bawaan")
    ax.bar(x + w / 2, h["selisih_CNN_LSTM"], width=w, color=SLATE, label="CNN-LSTM dikurangi MLP")
    ax.axhline(0, color=TINTA_2, linewidth=0.7)
    ax.set_xticks(x, KELAS, rotation=25, ha="right")
    ax.set_ylabel("Selisih F1 data uji")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: angka(v, 2)))
    ax.grid(axis="y")
    ax.set_ylim(-0.2, 0.42)
    ax.legend(loc="lower left", ncols=1)
    return fig


@gambar
def fig13_waktu_vs_skor():
    w = pd.read_csv(HASIL / "09_waktu_prediksi.csv")
    g = pd.read_csv(HASIL / "03b_waktu_prediksi_gcn.csv")
    gh = pd.read_csv(HASIL / "03b_hasil_gcn.csv")
    g = g.merge(gh[["model", "macro_F1_uji"]], on="model")
    fig, ax = plt.subplots(figsize=(LEBAR, 3.0), layout="constrained")
    tuned = w["versi"] != "Tahap 3 (bawaan)"
    ukuran = 12 + 1.3 * w["ukuran_file_MB"]
    ax.scatter(w["min_ms_1_thread"], 100 * w["macro_F1_uji"], s=ukuran, c=[MERAH if t else SLATE for t in tuned], alpha=0.8, edgecolor="white", linewidth=0.6)
    ax.scatter(g["min_ms_1_thread"], 100 * g["macro_F1_uji"], s=12 + 1.3 * g["ukuran_file_MB"], color=BIRU, alpha=0.8, edgecolor="white", linewidth=0.6)
    label = {("XGBoost", "TPE"): (-10, 14), ("Extra Trees", "GridSearch"): (8, 4),
             ("kNN", "Tahap 3 (bawaan)"): (-6, 8), ("Logistic Regression", "Tahap 3 (bawaan)"): (6, 2), ("MLP", "Tahap 3 (bawaan)"): (6, -3),
             ("CNN-LSTM", "Tahap 3 (bawaan)"): (7, -2)}
    for _, r in w.iterrows():
        k = (r["model"], r["versi"])
        if k in label:
            teks = r["model"] if r["versi"] == "Tahap 3 (bawaan)" else f"{r['model']} ({r['versi']}), {angka(r['ukuran_file_MB'], 1)} MB"
            panah = {"arrowstyle": "-", "color": TINTA_2, "linewidth": 0.5} if k == ("XGBoost", "TPE") else None
            ax.annotate(teks, (r["min_ms_1_thread"], 100 * r["macro_F1_uji"]), xytext=label[k], textcoords="offset points", fontsize=6.6,
                        ha="left" if label[k][0] > 0 else "right", color=TINTA, arrowprops=panah)
    gb = g[g["model"] == "GCN berbobot"].iloc[0]
    ax.annotate("GCN berbobot", (gb["min_ms_1_thread"], 100 * gb["macro_F1_uji"]), xytext=(8, -2), textcoords="offset points", fontsize=6.6, color=BIRU)
    ax.set_xscale("log")
    ax.set_xlim(10, 1500)
    koma(ax)
    ax.set_xlabel("Waktu prediksi 100 aliran, 1 thread (ms, skala log)")
    ax.set_ylabel("Macro-F1 data uji (%)")
    ax.set_ylim(40, 68)
    ax.grid(True)
    ax.legend(handles=[Patch(color=MERAH, label="hasil tuning"), Patch(color=SLATE, label="bawaan"), Patch(color=BIRU, label="GCN")],
              loc="lower right", title="luas titik = ukuran file", title_fontsize=6.8)
    return fig


def buat_semua(cek=True):
    laporan = {}
    for f in DAFTAR:
        fig = f()
        masalah = tumpang_tindih(fig) if cek else []
        fig.savefig(FIG / f"{f.__name__}.png")
        plt.close(fig)
        laporan[f.__name__] = masalah
    return laporan


if __name__ == "__main__":
    for nama, masalah in buat_semua().items():
        print(nama, "OK" if not masalah else f"TUMPANG TINDIH: {masalah}")
