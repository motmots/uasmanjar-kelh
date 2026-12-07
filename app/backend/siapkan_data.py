"""Dijalankan sekali: menandai baris berlabel ambigu dari CSV mentah.

Ambigu = 47 fiturnya sama persis, labelnya berbeda (definisi Tahap 1).
Hasilnya data/ambigu.npz, cukup kecil untuk ikut repo.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from inti import AKAR, hash_fitur

KELUARAN = Path(__file__).resolve().parent / "data" / "ambigu.npz"
POTONGAN = 250_000


def main() -> None:
    info = joblib.load(AKAR / "models" / "tahap3" / "preprocessor.joblib")
    fitur, kelas = list(info["fitur_input"]), list(info["kelas"])
    nomor_uji = np.sort(np.load(AKAR / "data" / "split" / "indeks_split.npz")["uji"])
    uji = pd.read_parquet(AKAR / "data" / "split" / "uji.parquet")

    sidik, label, uji_dari_csv = [], [], []
    posisi = 0
    for df in pd.read_csv(AKAR / "data" / "NF-UNSW-NB15-v3.csv", chunksize=POTONGAN,
                          usecols=fitur + ["Attack"], low_memory=False):
        sidik.append(hash_fitur(df, fitur))
        label.append(df["Attack"].map({k: i for i, k in enumerate(kelas)}).to_numpy())
        a, b = np.searchsorted(nomor_uji, [posisi, posisi + len(df)])
        uji_dari_csv.append(df.iloc[nomor_uji[a:b] - posisi][fitur + ["Attack"]])
        posisi += len(df)
        print(f"{posisi:,} baris dibaca", flush=True)

    cocok = pd.concat(uji_dari_csv, ignore_index=True)
    if len(cocok) != len(uji) or not (cocok["Attack"].to_numpy() == uji["Attack"].to_numpy()).all():
        raise SystemExit("Urutan baris uji tidak cocok dengan uji.parquet (label berbeda).")
    if not np.array_equal(cocok[fitur].to_numpy("float32"), uji[fitur].to_numpy("float32"), equal_nan=True):
        raise SystemExit("Urutan baris uji tidak cocok dengan uji.parquet (fitur berbeda).")

    semua = pd.DataFrame({"h": np.concatenate(sidik), "y": np.concatenate(label)})
    unik = semua.drop_duplicates()
    jumlah_label = unik.groupby("h").size()
    sidik_ambigu = jumlah_label.index[jumlah_label > 1]
    pasangan = unik[unik["h"].isin(sidik_ambigu)]
    mask = pasangan.assign(bit=1 << pasangan["y"].to_numpy()).groupby("h")["bit"].sum().sort_index()

    np.savez_compressed(
        KELUARAN,
        uji_hash=semua["h"].to_numpy()[nomor_uji],
        hash_ambigu=mask.index.to_numpy("uint64"),
        mask_ambigu=mask.to_numpy("uint16"),
        jumlah_baris_ambigu=int(semua["h"].isin(sidik_ambigu).sum()),
    )
    print(f"Selesai: {len(mask):,} sidik ambigu -> {KELUARAN}")


if __name__ == "__main__":
    main()
