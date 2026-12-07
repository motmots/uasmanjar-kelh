"""Server lokal: /api/* untuk data, / untuk hasil build React.

Jalankan: python app\\backend\\main.py, lalu buka http://127.0.0.1:8000
"""

import io
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.formparsers import MultiPartParser

import inti
import laporan

MAKS_BYTE = 5 * 1024 * 1024
MAKS_BARIS = 1000
DIST = inti.AKAR / "app" / "frontend" / "dist"
NAMA_MODEL = "XGBoost TPE"

# Upload harus tetap di memori: batas spool dibuat lebih besar daripada ukuran yang diterima.
MultiPartParser.spool_max_size = MAKS_BYTE + 128 * 1024

keadaan: dict = {}


@asynccontextmanager
async def hidup(_app):
    m = inti.muat()
    skor = pd.read_csv(inti.AKAR / "results" / "06_hasil_uji.csv")
    baris = skor[(skor["model"] == "XGBoost") & (skor["versi"] == "TPE")].iloc[0]
    keadaan.update(m=m, label=m.uji["Attack"].to_numpy(), rng=np.random.default_rng(),
                   salah=np.flatnonzero(m.pred_uji != m.uji["Attack"].map({k: i for i, k in enumerate(m.kelas)})),
                   macro_f1=float(baris["macro_F1"]))
    yield
    keadaan.clear()


app = FastAPI(lifespan=hidup, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def batasi_ukuran(request: Request, lanjut):
    if request.method == "POST":
        panjang = request.headers.get("content-length", "")
        if not panjang.isdigit() or int(panjang) > MAKS_BYTE + 64 * 1024:
            return JSONResponse({"detail": "Ukuran file maksimal 5 MB."}, status_code=413)
    return await lanjut(request)


app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.exception_handler(RequestValidationError)
async def permintaan_salah(_request, _exc):
    return JSONResponse({"detail": "Permintaan tidak lengkap atau bentuknya salah."}, status_code=400)


def tolak(pesan: str, status: int = 400):
    raise HTTPException(status_code=status, detail=pesan)


@app.get("/api/info")
def info():
    m = keadaan["m"]
    return {"kelas": m.kelas, "fitur": m.fitur, "jumlah_uji": len(m.uji),
            "porsi_benign": float((keadaan["label"] == "Benign").mean()),
            "jumlah_latih": len(m.tetangga_y), "ambang_ragu": inti.AMBANG_RAGU,
            "model": {"nama": NAMA_MODEL, "macro_f1_uji": keadaan["macro_f1"]}}


@app.get("/api/hasil")
def hasil():
    return laporan.hasil(inti.AKAR)


@app.get("/api/analisis")
def analisis():
    return laporan.analisis(inti.AKAR)


@app.get("/api/sampel")
def sampel(cara: str, kelas: str | None = None):
    m, rng = keadaan["m"], keadaan["rng"]
    if cara == "acak":
        nomor = rng.integers(len(m.uji))
    elif cara == "salah":
        nomor = rng.choice(keadaan["salah"])
    elif cara == "kelas":
        if kelas not in m.kelas:
            tolak("Pilih salah satu dari 10 kelas.")
        nomor = rng.choice(np.flatnonzero(keadaan["label"] == kelas))
    else:
        tolak("Cara mengambil sampel tidak dikenal.")
    nomor = int(nomor)
    return inti.jelaskan(m, m.uji.iloc[[nomor]], str(keadaan["label"][nomor]), nomor)


def baca_csv(isi: bytes, fitur: list) -> pd.DataFrame:
    try:
        teks = isi.decode("utf-8-sig")
        # index_col=False: koma ekstra di akhir baris tidak boleh menggeser kolom.
        df = pd.read_csv(io.StringIO(teks), nrows=MAKS_BARIS + 1, skipinitialspace=True, index_col=False)
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        tolak("File tidak bisa dibaca sebagai CSV (UTF-8, dipisah koma).")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        tolak("Ada nama kolom yang sama dua kali.")
    kurang = [f for f in fitur if f not in df.columns]
    if kurang:
        sisa = f" dan {len(kurang) - 8} lainnya" if len(kurang) > 8 else ""
        tolak(f"Kolom fitur kurang: {', '.join(kurang[:8])}{sisa}.")
    if len(df) == 0:
        tolak("CSV tidak berisi baris data.")
    if len(df) > MAKS_BARIS:
        tolak("Maksimal 1.000 baris per file.")
    return df


def angka_fitur(df: pd.DataFrame, fitur: list) -> pd.DataFrame:
    kolom = {}
    for f in fitur:
        nilai = pd.to_numeric(df[f], errors="coerce")
        rusak = nilai.isna() & df[f].notna() & ~df[f].astype(str).str.strip().str.lower().isin(["", "nan"])
        if rusak.any():
            tolak(f"Kolom {f} baris data ke-{int(np.argmax(rusak.to_numpy())) + 1} bukan angka.")
        if (nilai < 0).any():
            tolak(f"Kolom {f} berisi angka negatif; semua fitur NetFlow bernilai nol atau positif.")
        kolom[f] = nilai.astype("float64")
    return pd.DataFrame(kolom)


def bersih(x):
    return float(x) if np.isfinite(x) else None


@app.post("/api/upload")
def upload(berkas: UploadFile = File(...)):
    m = keadaan["m"]
    isi = berkas.file.read(MAKS_BYTE + 1)
    if len(isi) > MAKS_BYTE:
        tolak("Ukuran file maksimal 5 MB.", 413)
    df = baca_csv(isi, m.fitur)
    angka = angka_fitur(df, m.fitur)
    prob = inti.prediksi(m, angka)
    sidik = inti.hash_fitur(angka, m.fitur)
    if "Attack" in df.columns:
        label = [None if pd.isna(x) else str(x).strip() for x in df["Attack"]]
    else:
        label = [None] * len(df)

    baris = []
    for i, nilai in enumerate(angka.to_numpy()):
        juara = int(prob[i].argmax())
        baris.append({"no": i + 1, "prediksi": m.kelas[juara], "p": float(prob[i, juara]), "label_asli": label[i],
                      "benar": label[i] == m.kelas[juara] if label[i] in m.kelas else None,
                      "fitur": {f: bersih(v) for f, v in zip(m.fitur, nilai)}, "sidik": str(int(sidik[i]))})

    asing = sorted({x for x in label if x and x not in m.kelas})
    peringatan = []
    if asing:
        peringatan.append(f"Label di kolom Attack tidak dikenal: {', '.join(asing[:5])}. "
                          "Baris itu diprediksi tanpa tanda benar atau salah.")
    return {"baris": baris, "peringatan": peringatan}


class Permintaan(BaseModel):
    fitur: dict[str, float | None]
    label_asli: str | None = None
    sidik: str | None = None


@app.post("/api/jelaskan")
def jelaskan(p: Permintaan):
    m = keadaan["m"]
    kurang = [f for f in m.fitur if f not in p.fitur]
    if kurang:
        tolak(f"Fitur kurang: {', '.join(kurang[:8])}.")
    df1 = pd.DataFrame([{f: np.nan if p.fitur[f] is None else p.fitur[f] for f in m.fitur}], dtype="float64")
    if (df1 < 0).any().any():
        tolak("Fitur tidak boleh negatif.")
    sidik = None
    if p.sidik is not None:
        if not (p.sidik.isdigit() and int(p.sidik) < 2**64):
            tolak("Sidik baris tidak sah.")
        sidik = int(p.sidik)
    return inti.jelaskan(m, df1, p.label_asli, sidik=sidik)


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    print("Buka http://127.0.0.1:8000  (Ctrl+C untuk berhenti)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
