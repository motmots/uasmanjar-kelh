"""Pemuatan model dan data, prediksi, dan penjelasan satu sampel."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

AKAR = Path(__file__).resolve().parents[2]
NAMA_PREDIKSI_TERSIMPAN = "XGBoost | TPE"
AMBANG_RAGU = 0.60
JUMLAH_SHAP = 8


@dataclass
class Mesin:
    kelas: list
    fitur: list
    uji: pd.DataFrame
    pred_uji: np.ndarray
    pra: object
    model: object
    uji_hash: np.ndarray
    hash_ambigu: np.ndarray
    mask_ambigu: np.ndarray
    kolom_ke_fitur: np.ndarray
    tetangga_X: np.ndarray
    tetangga_y: np.ndarray


def _peta_kolom(pra, fitur: list) -> np.ndarray:
    """Untuk tiap kolom hasil preprocessing, nomor fitur asalnya (kolom one-hot digabung)."""
    peta = []
    for nama in pra.get_feature_names_out():
        kelompok, sisa = nama.split("__", 1)
        asal = sisa if kelompok == "numerik" else next(f for f in ("PROTOCOL", "L7_PROTO") if sisa.startswith(f + "_"))
        peta.append(fitur.index(asal))
    return np.array(peta)


def hash_fitur(df: pd.DataFrame, fitur: list) -> np.ndarray:
    """Sidik baris atas 47 fitur. Semua dijadikan float64 supaya CSV mentah dan upload sebanding."""
    return pd.util.hash_pandas_object(df[fitur].astype("float64"), index=False).to_numpy()


def label_ambigu(m: Mesin, h) -> list:
    """Daftar label yang berbagi 47 fitur identik dengan sidik ini; kosong kalau tidak ambigu."""
    h = np.uint64(h)
    i = int(np.searchsorted(m.hash_ambigu, h))
    if i >= len(m.hash_ambigu) or m.hash_ambigu[i] != h:
        return []
    return [k for bit, k in enumerate(m.kelas) if int(m.mask_ambigu[i]) >> bit & 1]


def muat(akar: Path = AKAR) -> Mesin:
    ambigu = np.load(Path(__file__).resolve().parent / "data" / "ambigu.npz")
    info = joblib.load(akar / "models" / "tahap3" / "preprocessor.joblib")
    isi = joblib.load(akar / "models" / "tahap5" / "06_xgboost_tpe.joblib")
    tersimpan = np.load(akar / "results" / "06_prediksi_uji.npz")
    urutan = [str(n) for n in tersimpan["nama"]].index(NAMA_PREDIKSI_TERSIMPAN)
    knn = joblib.load(akar / "models" / "tahap3" / "02_knn.joblib")
    return Mesin(
        kelas=list(info["kelas"]),
        fitur=list(info["fitur_input"]),
        uji=pd.read_parquet(akar / "data" / "split" / "uji.parquet"),
        pred_uji=tersimpan[f"p{urutan:02d}"].astype(int),
        pra=info["preprocessor"],
        model=isi["model"],
        uji_hash=ambigu["uji_hash"],
        hash_ambigu=ambigu["hash_ambigu"],
        mask_ambigu=ambigu["mask_ambigu"],
        kolom_ke_fitur=_peta_kolom(info["preprocessor"], list(info["fitur_input"])),
        tetangga_X=np.asarray(knn._fit_X, dtype="float32"),
        tetangga_y=np.asarray(knn._y),
    )


def _siapkan(m: Mesin, df: pd.DataFrame) -> np.ndarray:
    mentah = df[m.fitur].astype("float32").replace([np.inf, -np.inf], np.nan)
    return m.pra.transform(mentah).astype("float32")


def prediksi(m: Mesin, df: pd.DataFrame) -> np.ndarray:
    return m.model.predict_proba(_siapkan(m, df))


def kontribusi(m: Mesin, df1: pd.DataFrame) -> tuple:
    """SHAP bawaan XGBoost untuk satu baris: (kelas x fitur asli) dan bias per kelas."""
    mentah = m.model.get_booster().predict(xgboost.DMatrix(_siapkan(m, df1)), pred_contribs=True)[0]
    per_fitur = np.zeros((len(m.kelas), len(m.fitur)))
    np.add.at(per_fitur, (slice(None), m.kolom_ke_fitur), mentah[:, :-1])
    return per_fitur, mentah[:, -1]


def tetangga(m: Mesin, df1: pd.DataFrame, k: int = 10) -> list:
    """Label k data latih terdekat (Euclidean), dari yang paling dekat."""
    selisih = m.tetangga_X - _siapkan(m, df1)[0]
    jarak = np.einsum("ij,ij->i", selisih, selisih)
    dekat = np.argpartition(jarak, k)[:k]
    return [m.kelas[int(m.tetangga_y[i])] for i in dekat[np.argsort(jarak[dekat])]]


def ragu(prob: np.ndarray) -> bool:
    return bool(np.max(prob) < AMBANG_RAGU)


def _angka(x):
    x = float(x)
    return x if np.isfinite(x) else None


def jelaskan(m: Mesin, df1: pd.DataFrame, label_asli, nomor=None, sidik=None) -> dict:
    prob = prediksi(m, df1)[0]
    juara = int(prob.argmax())
    sumbangan = kontribusi(m, df1)[0][juara]
    nilai = {f: _angka(df1[f].iloc[0]) for f in m.fitur}
    teratas = np.argsort(-np.abs(sumbangan))[:JUMLAH_SHAP]
    if sidik is None:
        sidik = m.uji_hash[nomor] if nomor is not None else hash_fitur(df1, m.fitur)[0]
    return {
        "nomor": nomor,
        "label_asli": label_asli,
        "prediksi": m.kelas[juara],
        "benar": None if label_asli not in m.kelas else label_asli == m.kelas[juara],
        "probabilitas": [{"kelas": m.kelas[i], "p": float(prob[i])} for i in np.argsort(-prob, kind="stable")],
        "shap": [{"fitur": m.fitur[i], "nilai": nilai[m.fitur[i]], "kontribusi": float(sumbangan[i])} for i in teratas],
        "tetangga": tetangga(m, df1),
        "ragu": ragu(prob),
        "ambigu": label_ambigu(m, sidik),
        "fitur": nilai,
    }
