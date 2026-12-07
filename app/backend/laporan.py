"""Merapikan file di results/ menjadi data untuk halaman Hasil dan Analisis."""

from pathlib import Path

import numpy as np
import pandas as pd

TERBAIK = ("Extra Trees", "GridSearch")
BAWAAN = "Tahap 3 (bawaan)"
# Nama di file Tahap 7 tidak menyebut versi; ini model yang dipakai di sana (build_notebook_tahap7.py).
VERSI_TAHAP7 = {"Random Forest": "Random Forest GridSearch", "Extra Trees": "Extra Trees TPE", "XGBoost": "XGBoost TPE"}


def _baca(akar: Path, nama: str, **opsi) -> pd.DataFrame:
    return pd.read_csv(akar / "results" / f"{nama}.csv", **opsi)


def _catatan(df: pd.DataFrame) -> list:
    """Baris tabel sebagai daftar dict, sel kosong menjadi None."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def _skor_uji(uji: pd.DataFrame, model: str, versi: str) -> pd.Series:
    return uji[(uji["model"] == model) & (uji["versi"] == versi)].iloc[0]


def hasil(akar: Path) -> dict:
    uji = _baca(akar, "06_hasil_uji")
    validasi = _baca(akar, "03_hasil_tahap3_validasi")
    gcn = _baca(akar, "03b_hasil_gcn").set_index("model").loc["GCN berbobot"]
    tuning = _baca(akar, "05_ringkasan_tuning")
    cv = _baca(akar, "05c_ringkasan_cv_vs_tanpa_cv")

    metode = [{"model": r.model, "kelompok": r.kelompok, "f1_validasi": float(r.macro_F1),
               "f1_uji": float(_skor_uji(uji, r.model, BAWAAN)["macro_F1"])} for r in validasi.itertuples()]
    metode.append({"model": "GCN berbobot", "kelompok": "Graph", "f1_validasi": float(gcn["macro_F1_validasi"]),
                   "f1_uji": float(gcn["macro_F1_uji"])})

    baris_tuning = []
    for model in ["Random Forest", "Extra Trees", "XGBoost"]:
        milik = tuning[tuning["model"] == model].set_index("versi")
        baris_tuning.append({
            "model": model,
            "bawaan": {"validasi": float(milik["macro_F1_tahap3"].iloc[0]),
                       "uji": float(_skor_uji(uji, model, BAWAAN)["macro_F1"])},
            "gridsearch": {"validasi": float(milik.loc["GridSearch terbaik", "macro_F1"]),
                           "uji": float(_skor_uji(uji, model, "GridSearch")["macro_F1"])},
            "tpe": {"validasi": float(milik.loc["TPE terbaik", "macro_F1"]),
                    "uji": float(_skor_uji(uji, model, "TPE")["macro_F1"])},
        })

    baris_cv = cv.rename(columns={"macro_F1_uji_CV": "uji_cv", "macro_F1_uji_tanpa_CV": "uji_tanpa_cv",
                                  "menit_CV": "menit_cv", "menit_tanpa_CV": "menit_tanpa_cv"})
    baris_cv = baris_cv[["model", "uji_cv", "uji_tanpa_cv", "menit_cv", "menit_tanpa_cv", "p_holm", "sama"]]

    tersimpan = np.load(akar / "results" / "06_prediksi_uji.npz")
    kelas = [str(k) for k in np.load(akar / "results" / "06_confusion_matrix_5_model.npz")["kelas"]]
    urutan = [str(n) for n in tersimpan["nama"]].index(" | ".join(TERBAIK))
    pasangan = tersimpan["y_uji"].astype(int) * len(kelas) + tersimpan[f"p{urutan:02d}"].astype(int)
    matriks = np.bincount(pasangan, minlength=len(kelas) ** 2).reshape(len(kelas), len(kelas))

    juara = _skor_uji(uji, *TERBAIK)
    return {
        "terbaik": {"model": TERBAIK[0], "versi": TERBAIK[1], "macro_f1": float(juara["macro_F1"]),
                    "akurasi": float(juara["akurasi"]), "far": float(juara["FAR"])},
        "metode": metode,
        "tuning": baris_tuning,
        "cv": _catatan(baris_cv),
        "confusion": {"model": " ".join(TERBAIK), "kelas": kelas, "matriks": matriks.tolist()},
    }


def _porsi(akar: Path, nama: str) -> dict:
    df = pd.read_csv(akar / "paper" / "script" / "data" / f"{nama}.csv", index_col="kelas")
    return {"kolom": [str(c) for c in df.columns],
            "baris": [{"kelas": k, "nilai": [float(v) for v in r]} for k, r in zip(df.index, df.to_numpy())]}


def analisis(akar: Path) -> dict:
    per_kelas = _baca(akar, "06_per_kelas_uji")
    f1 = []
    for model, versi in [TERBAIK, ("XGBoost", "TPE")]:
        milik = per_kelas[(per_kelas["model"] == model) & (per_kelas["versi"] == versi)]
        milik = milik.rename(columns={"F1": "f1", "jumlah_baris": "jumlah"})
        f1.append({"model": f"{model} {versi}", "baris": _catatan(milik[["kelas", "precision", "recall", "f1", "jumlah"]])})

    tertukar = _baca(akar, "07_pasangan_tertukar").replace({"model": VERSI_TAHAP7})
    kesalahan = _baca(akar, "07_kesalahan_label_ambigu").replace({"model": VERSI_TAHAP7})
    pasangan = _baca(akar, "00_pasangan_ambigu", index_col=0)
    ringkasan = _baca(akar, "01_ringkasan_data").set_index("item")["nilai"]

    shap = _baca(akar, "08_shap_kepentingan_per_kelas").sort_values("rata2_kelas_serangan", ascending=False)
    kelas = [c for c in shap.columns if c not in ("fitur", "rata2_kelas_serangan")]
    return {
        "f1_per_kelas": f1,
        "tertukar": _catatan(tertukar),
        "ambigu": {
            "pasangan": {"kelas": list(pasangan.columns), "matriks": pasangan.loc[pasangan.columns].to_numpy().tolist()},
            "kesalahan": _catatan(kesalahan),
            "ringkasan": {"baris_ambigu": int(ringkasan["baris_ambigu_data_asli"]),
                          "persen": float(ringkasan["persen_ambigu_data_asli"]),
                          "batas_akurasi": float(ringkasan["batas_atas_akurasi_setelah_hapus_duplikat_persen"])},
        },
        "ttl": _porsi(akar, "min_ttl_per_kelas"),
        "subnet": _porsi(akar, "subnet_asal_per_kelas"),
        "shap_global": {"model": "Random Forest GridSearch", "kelas": kelas,
                        "baris": [{"fitur": r["fitur"], "per_kelas": [float(r[k]) for k in kelas],
                                   "rata_serangan": float(r["rata2_kelas_serangan"])} for r in shap.to_dict("records")]},
    }
