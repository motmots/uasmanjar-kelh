"""Merangkum bahan paper dari results/ dan CSV mentah ke paper/script/data/.

Dijalankan sekali (atau kalau hasil eksperimen berubah). figures.py dan content.py
hanya membaca folder data/, jadi build paper tidak butuh CSV mentah 577 MB.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SKRIP = Path(__file__).resolve().parent
ROOT = SKRIP.parents[1]
HASIL = ROOT / "results"
DATA = SKRIP / "data"
CSV_MENTAH = ROOT / "data" / "NF-UNSW-NB15-v3.csv"
INDEKS = ROOT / "data" / "split" / "indeks_split.npz"
DATA.mkdir(exist_ok=True)

KELAS = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS", "Backdoor", "Shellcode", "Analysis", "Worms"]
FITUR_DIBUANG = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]


def dari_csv_mentah():
    """Agregat yang hanya bisa dihitung dari CSV mentah: split per kelas, TTL, dan subnet."""
    if not CSV_MENTAH.exists():
        print("CSV mentah tidak ada, bagian ini dilewati (pakai file data/ yang sudah ada).")
        return
    df = pd.read_csv(CSV_MENTAH, engine="pyarrow")
    df.columns = df.columns.str.strip()
    fitur = [c for c in df.columns if c not in FITUR_DIBUANG + ["Label", "Attack"]]
    duplikat = pd.DataFrame({"h": pd.util.hash_pandas_object(df[fitur + ["Attack"]], index=False).to_numpy()}).duplicated().to_numpy()

    idx = np.load(INDEKS)
    target = df["Attack"].to_numpy()
    split = pd.DataFrame({b: pd.Series(target[idx[b]]).value_counts() for b in ["latih", "validasi", "uji"]}).reindex(KELAS)
    split.insert(0, "asli", pd.Series(target).value_counts().reindex(KELAS))
    split.insert(1, "tanpa_duplikat", pd.Series(target[~duplikat]).value_counts().reindex(KELAS))
    split.index.name = "kelas"
    split.to_csv(DATA / "split_per_kelas.csv")

    du = df.loc[~duplikat]
    ttl = pd.crosstab(du["Attack"], du["MIN_TTL"], normalize="index").reindex(KELAS)
    tampil = [c for c in ttl.columns if ttl[c].max() >= 0.005]
    ttl = ttl[tampil]
    ttl.index.name = "kelas"
    ttl.to_csv(DATA / "min_ttl_per_kelas.csv")

    subnet = df["IPV4_SRC_ADDR"].astype(str).str.rsplit(".", n=1).str[0] + ".0/24"
    tab = pd.crosstab(df["Attack"], subnet, normalize="index").reindex(KELAS)
    tab = tab[[c for c in tab.columns if tab[c].max() >= 0.005]]
    tab.index.name = "kelas"
    tab.to_csv(DATA / "subnet_asal_per_kelas.csv")
    print("Agregat CSV mentah selesai.")


def dari_results():
    """Confusion matrix model terbaik dan hubungan tetangga EDA dengan kesalahan model."""
    arsip = np.load(HASIL / "06_prediksi_uji.npz", allow_pickle=True)
    nama = list(arsip["nama"])
    y = arsip["y_uji"]
    kelas_urut = sorted(KELAS)
    terbaik = "Extra Trees | GridSearch"
    pred = arsip[f"p{nama.index(terbaik):02d}"]
    cm = pd.crosstab(pd.Series(y).map(dict(enumerate(kelas_urut))), pd.Series(pred).map(dict(enumerate(kelas_urut)))).reindex(index=KELAS, columns=KELAS, fill_value=0)
    cm.index.name = "kelas_sebenarnya"
    cm.to_csv(DATA / "cm_extra_trees_gridsearch.csv")

    tetangga = pd.read_csv(HASIL / "00_tetangga_knn.csv", index_col=0).reindex(index=KELAS, columns=KELAS)
    salah = cm.div(cm.sum(axis=1), axis=0)
    luar = ~np.eye(len(KELAS), dtype=bool)
    rho = spearmanr(tetangga.to_numpy()[luar], salah.to_numpy()[luar]).statistic
    pd.DataFrame({
        "kemurnian_tetangga": np.diag(tetangga),
        "recall_model": np.diag(salah),
    }, index=pd.Index(KELAS, name="kelas")).to_csv(DATA / "kemurnian_vs_recall.csv")
    pd.Series({"spearman_luar_diagonal": rho}).to_csv(DATA / "spearman_tetangga_vs_cm.csv", header=["nilai"])
    print(f"Spearman tetangga EDA vs confusion matrix {terbaik}: {rho:.3f}")


if __name__ == "__main__":
    dari_csv_mentah()
    dari_results()
