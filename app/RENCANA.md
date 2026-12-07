# Website Demo IDS Kelompok H: Rencana Pengerjaan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Website lokal untuk mencoba model XGBoost TPE, melihat alasan prediksinya, dan membaca hasil penelitian.

**Architecture:** FastAPI memuat model dan file hasil, lalu menyediakan `/api/*` dan menyajikan hasil build React. Tanpa database, tanpa penyimpanan upload.

**Tech Stack:** Python 3.11, FastAPI, uvicorn, pytest; React 19, Vite 8, JavaScript, CSS biasa (grafik dibuat dengan CSS/SVG, tanpa pustaka grafik), `@fontsource-variable/geist`.

**Spec:** `app/RANCANGAN.md`

Semua path relatif terhadap `UAS\FP`.

## Global Constraints

- Jangan commit atau push tanpa izin pengguna. Setiap tugas ditutup dengan tes yang lulus, bukan commit.
- `models/`, `data/`, `results/`, `notebook/`, `src/`, `paper/` hanya dibaca. Satu-satunya perubahan di luar `app/`: `.gitignore` dan `.claude/launch.json` di folder kerja.
- Versi: numpy==2.2.6, pandas==3.0.3, pyarrow==24.0.0, scikit-learn==1.8.0, scipy==1.17.1, xgboost==3.0.0, joblib==1.5.3. Versi FastAPI dkk dikunci setelah terpasang.
- Server hanya di `127.0.0.1:8000`. Halaman tidak meminta apa pun ke host lain.
- `joblib.load` hanya untuk file di `models/`. Upload tidak ditulis ke disk.
- Semua angka di layar berasal dari file atau model. Setiap angka model disertai nama modelnya.
- Akurasi tidak pernah ditampilkan tanpa macro-F1 di sebelahnya.
- Teks antarmuka berbahasa Indonesia. Angka desimal memakai koma.
- Warna: latar `#F7F7F7`, biru aktif `#1668E3`, tombol utama `#111111`; merah salah, hijau benar, kuning peringatan. Font Geist.
- Upload: maksimal 5 MB dan 1.000 baris. "Model ragu": probabilitas teratas < 0,60.

## Review Focus

1. CSV asli dataset (ada kolom IP dan lainnya), header berspasi, atau ber-BOM: tetap diproses (Tugas 4).
2. Sel teks atau negatif di kolom fitur: ditolak dengan menyebut nama kolom, bukan error 500 (Tugas 4).
3. Sel kosong atau tak hingga (dataset punya 181.561 sel tak hingga): tetap diprediksi, JSON berisi `null` (Tugas 4).
4. `Attack` berisi label di luar 10 kelas: prediksi tampil, tanda benar/salah tidak, ada peringatan (Tugas 4).
5. Tombol sampel diklik cepat berturut-turut: yang tampil hasil klik terakhir (Tugas 6).

## Berkas

```
app/backend/  requirements.txt  inti.py  siapkan_data.py  laporan.py  main.py
              data/ambigu.npz   tests/{test_inti,test_ambigu,test_api,test_laporan}.py
app/frontend/ index.html  package.json  vite.config.js
              src/{main.jsx,App.jsx,api.js,format.js,gaya.css}
              src/halaman/{Demo,Hasil,Analisis}.jsx
              src/komponen/{PilihSampel,HasilPrediksi,Penjelasan,Upload,Batang,Tabel,Matriks}.jsx
app/README.md
```

Perintah tes (dipakai semua tugas backend):
`.\.venv\Scripts\python -m pytest app\backend\tests -v`

---

### Tugas 1: Environment, pemuatan, dan prediksi

**Files:** Create `app/backend/requirements.txt`, `inti.py`, `tests/test_inti.py`. Modify `.gitignore` (tambah `.venv/`, `node_modules/`).

**Interfaces (produces, di `inti.py`):**
- `AKAR: Path` (folder `UAS\FP`)
- `muat(akar: Path = AKAR) -> Mesin`. Atribut: `kelas: list[str]`, `fitur: list[str]`, `uji: pd.DataFrame` (47 fitur + `Attack`), `pred_uji: np.ndarray[int]` (kolom `XGBoost | TPE` dari `06_prediksi_uji.npz`, dicari lewat `nama`), `pra`, `model` (`isi["model"]` dari file `06_xgboost_tpe.joblib`).
- `prediksi(m: Mesin, df: pd.DataFrame) -> np.ndarray` bentuk `(n, 10)`; inf diganti NaN sebelum preprocessing, hasil preprocessing `float32`.

- [ ] Buat `.venv` dengan `python -m venv .venv`, pasang requirements (versi di atas + fastapi, uvicorn, python-multipart, pytest, httpx), lalu tulis versi terpasang ke `requirements.txt`.
- [ ] Tulis tes:

```python
def test_seratus_sampel_sama_dengan_tahap_9(m):
    rng = np.random.default_rng(42)
    y = m.uji["Attack"].values
    idx = np.concatenate([rng.choice(np.where(y == k)[0], 10, replace=False) for k in m.kelas])
    p = prediksi(m, m.uji.iloc[idx])
    assert (np.array(m.kelas)[p.argmax(1)] == y[idx]).sum() == 68

def test_seluruh_uji_sama_dengan_prediksi_tersimpan(m):
    assert (prediksi(m, m.uji).argmax(1) == m.pred_uji).all()
```

- [ ] Jalankan, pastikan gagal karena `inti` belum ada.
- [ ] Implementasikan `muat` dan `prediksi`. Fixture `m` di `tests/conftest.py`, cakupan sesi.
- [ ] Jalankan, harus lulus. Kalau versi library tidak bisa terpasang di Python 3.11 atau tes kedua gagal, berhenti dan laporkan.

### Tugas 2: Tanda label ambigu

**Files:** Create `app/backend/siapkan_data.py`, `data/ambigu.npz`, `tests/test_ambigu.py`. Modify `inti.py`.

**Interfaces:**
- `inti.hash_fitur(df, fitur) -> np.ndarray[uint64]`: `pd.util.hash_pandas_object(df[fitur].astype("float64"), index=False)`.
- `inti.label_ambigu(m, h: int) -> list[str]`: kosong kalau tidak ambigu.
- `inti.Mesin.uji_hash: np.ndarray[uint64]`, sejajar dengan `m.uji`.
- `ambigu.npz`: `uji_hash`, `hash_ambigu` (terurut, unik), `mask_ambigu` (uint16, bit ke-i = `kelas[i]`), `jumlah_baris_ambigu`.

- [ ] Tulis tes:

```python
def test_jumlah_baris_ambigu_sama_dengan_tahap_1(m):
    assert int(np.load(BERKAS)["jumlah_baris_ambigu"]) == 30907

def test_tanda_sejajar_dengan_uji(m):
    assert len(m.uji_hash) == len(m.uji) == 210765
    ambigu = [h for h in m.uji_hash if label_ambigu(m, h)]
    assert ambigu and all(len(label_ambigu(m, h)) >= 2 for h in ambigu[:50])
```

- [ ] Jalankan, harus gagal.
- [ ] Implementasikan `siapkan_data.py`: baca CSV per 250.000 baris, hash tiap baris, kumpulkan label per hash. `uji_hash` diambil pada nomor baris `np.sort(indeks_split["uji"])`. Skrip berhenti dengan error kalau `Attack` atau fitur (`float32`) pada baris itu tidak sama dengan `uji.parquet`.
- [ ] Jalankan skrip sekali, lalu tes harus lulus.

### Tugas 3: Penjelasan satu sampel

**Files:** Modify `inti.py`, `tests/test_inti.py`.

**Interfaces:**
- `kontribusi(m, df1) -> tuple[np.ndarray, np.ndarray]`: `(10, 47)` kontribusi per fitur asli dan `(10,)` bias.
- `tetangga(m, df1, k: int = 10) -> list[str]`
- `ragu(prob: np.ndarray) -> bool`
- `jelaskan(m, df1, label_asli: str | None, nomor: int | None = None) -> dict` berbentuk **Hasil**:

```
{nomor, label_asli, prediksi, benar: bool|null,
 probabilitas: [{kelas, p}] (10, menurun),
 shap: [{fitur, nilai: float|null, kontribusi}] (8, menurut |kontribusi|, untuk kelas prediksi),
 tetangga: [str] (10), ragu: bool, ambigu: [str], fitur: {nama: float|null}}
```

- [ ] Tulis tes:

```python
def test_kontribusi_menjumlah_ke_skor_mentah(m):
    df = m.uji.iloc[:5]
    for i in range(5):
        k, bias = kontribusi(m, df.iloc[[i]])
        e = np.exp(k.sum(1) + bias)
        np.testing.assert_allclose(e / e.sum(), prediksi(m, df.iloc[[i]])[0], atol=1e-4)

def test_ambang_ragu():
    assert ragu(np.array([0.59, 0.41] + [0.0] * 8))
    assert not ragu(np.array([0.60, 0.40] + [0.0] * 8))

def test_bentuk_hasil(m):
    h = jelaskan(m, m.uji.iloc[[0]], m.uji["Attack"].iloc[0], 0)
    assert len(h["probabilitas"]) == 10 and len(h["shap"]) == 8 and len(h["tetangga"]) == 10
    assert h["benar"] == (h["prediksi"] == h["label_asli"])
    json.dumps(h, allow_nan=False)
```

- [ ] Jalankan, harus gagal.
- [ ] Implementasikan. Kontribusi: `get_booster().predict(DMatrix(X), pred_contribs=True)`; kolom `kategori__PROTOCOL_*` dan `kategori__L7_PROTO_*` dijumlahkan ke fitur asalnya, `numerik__X` ke `X`. Tetangga: jarak kuadrat NumPy ke `_fit_X` dari `02_knn.joblib`, label dari `_y`.
- [ ] Jalankan, harus lulus.

### Tugas 4: API demo

**Files:** Create `app/backend/main.py`, `tests/test_api.py`.

**Interfaces:**
- `GET /api/info` -> `{kelas, fitur, jumlah_uji, porsi_benign, model: {nama: "XGBoost TPE", macro_f1_uji}}`
- `GET /api/sampel?cara=acak|kelas|salah&kelas=<nama>` -> Hasil. `kelas` hanya dipakai `cara=kelas`.
- `POST /api/upload` (multipart, field `berkas`) -> `{baris: [{no, prediksi, p, label_asli, benar, fitur}], peringatan: [str]}`
- `POST /api/jelaskan` `{fitur, label_asli}` -> Hasil
- Error: `{detail: str}` berbahasa Indonesia, status 400, atau 413 untuk ukuran.
- `app/frontend/dist` disajikan di `/` kalau ada. Dijalankan dengan `python app\backend\main.py`.

- [ ] Tulis tes dengan `TestClient`. `csv(baris)` membuat bytes dari baris `m.uji`:

| Tes | Harapan |
|---|---|
| `test_sampel_per_kelas` (`Worms`) | 200, `label_asli == "Worms"` |
| `test_sampel_salah` | 200, `benar is False` |
| `test_kelas_tak_dikenal` | 400 |
| `test_upload_kolom_tambahan_spasi_bom` | 200, jumlah baris sama |
| `test_upload_tanpa_attack` | `label_asli` dan `benar` `None` |
| `test_upload_kolom_kurang` (buang `MIN_TTL`) | 400, `"MIN_TTL" in detail` |
| `test_upload_teks_di_fitur` (`IN_BYTES="abc"`) | 400, `"IN_BYTES" in detail` |
| `test_upload_negatif` (`IN_PKTS=-5`) | 400, `"IN_PKTS" in detail` |
| `test_upload_inf_dan_kosong` | 200, `fitur` berisi `None` |
| `test_upload_label_asing` (`"Lainnya"`) | 200, `benar is None`, `peringatan` tidak kosong |
| `test_upload_kosong` | 400 |
| `test_upload_1001_baris` | 400 |
| `test_upload_lebih_5mb` | 413 |
| `test_jelaskan_baris_upload` | prediksi sama dengan hasil upload |

- [ ] Jalankan, harus gagal.
- [ ] Implementasikan. CSV dibaca `utf-8-sig`, nama kolom di-`strip()`.
- [ ] Jalankan, harus lulus.

### Tugas 5: API hasil dan analisis

**Files:** Create `app/backend/laporan.py`, `tests/test_laporan.py`. Modify `main.py`. Sumber per bagian: RANCANGAN 4.2 dan 4.3.

**Interfaces:**
- `laporan.hasil(akar) -> dict` (`GET /api/hasil`): `terbaik {model, versi, macro_f1, akurasi, far}`, `metode [{model, kelompok, f1_validasi, f1_uji}]`, `tuning [{model, bawaan, gridsearch, tpe}]` (tiap isi `{validasi, uji}`), `cv [{model, uji_cv, uji_tanpa_cv, menit_cv, menit_tanpa_cv, p_holm, sama}]`, `confusion {model, kelas, matriks}`.
- `laporan.analisis(akar) -> dict` (`GET /api/analisis`): `f1_per_kelas` (Extra Trees GridSearch dan XGBoost TPE, berlabel), `tertukar`, `ambigu {pasangan, kesalahan}`, `ttl`, `subnet`, `shap_global {model: "Random Forest GridSearch", baris}`.
- Baris ke-11 di `metode` adalah `GCN berbobot` (dari `03b_hasil_gcn.csv`).

- [ ] Tulis tes:

```python
def test_hasil():
    h = hasil(AKAR)
    assert (h["terbaik"]["model"], h["terbaik"]["versi"]) == ("Extra Trees", "GridSearch")
    assert round(h["terbaik"]["macro_f1"], 4) == 0.6463
    assert len(h["metode"]) == 11 and len(h["tuning"]) == 3 and len(h["cv"]) == 3
    c = np.array(h["confusion"]["matriks"])
    assert c.sum() == 210765
    f1 = 2 * np.diag(c) / (c.sum(0) + c.sum(1))
    assert round(float(f1.mean()), 4) == 0.6463
    json.dumps(h, allow_nan=False)

def test_analisis():
    a = analisis(AKAR)
    assert a["shap_global"]["model"] == "Random Forest GridSearch"
    assert len(a["shap_global"]["baris"]) == 47
    json.dumps(a, allow_nan=False)
```

- [ ] Jalankan (gagal), implementasikan, jalankan (lulus). Sel kosong CSV menjadi `null`.

### Tugas 6: Kerangka React dan halaman Demo

**Files:** Create isi `app/frontend/` untuk halaman Demo; `.claude/launch.json` di folder kerja (nama `ids-demo`, port 8000).

**Interfaces:**
- `api.js`: `info()`, `sampel(cara, kelas)`, `upload(file)`, `jelaskan(fitur, label_asli)`, `hasil()`, `analisis()`; melempar `Error(detail)`.
- `format.js`: `desimal(x, n)`, `persen(x)` (koma desimal).
- `Batang({data: [{label, nilai, warna}], format})` dipakai juga di Tugas 7.
- Navigasi tiga halaman dengan hash (`#demo`, `#hasil`, `#analisis`), tanpa pustaka router.

- [ ] Pasang Vite, React, `@fontsource-variable/geist`; proxy `/api` ke port 8000 untuk pengembangan.
- [ ] Buat gaya dan halaman Demo sesuai RANCANGAN 3 dan 4.1, termasuk keadaan memuat, error, dan belum ada sampel.
- [ ] Hanya jawaban dari permintaan terakhir yang boleh ditampilkan (nomor urut permintaan).
- [ ] `npm run build` harus selesai tanpa error.
- [ ] Di browser: keempat cara mengambil sampel menampilkan hasil; klik cepat lima kali menampilkan hasil terakhir; CSV tanpa `MIN_TTL` menampilkan pesan yang menyebut kolomnya; tidak ada error di console.

### Tugas 7: Halaman Hasil penelitian dan Analisis model

**Files:** Create `halaman/Hasil.jsx`, `halaman/Analisis.jsx`, `komponen/Tabel.jsx`, `komponen/Matriks.jsx`.

- [ ] Hasil: semua bagian RANCANGAN 4.2. Tabel bisa diurutkan; sel matriks menampilkan jumlah dan persen baris saat disorot atau difokus keyboard.
- [ ] Analisis: semua bagian RANCANGAN 4.3. Judul SHAP global menyebut "Random Forest GridSearch, bukan model demo".
- [ ] Kalimat kesimpulan tiap bagian disarikan dari `paper/script/content.py`, tanpa klaim baru.
- [ ] `npm run build` selesai; di browser, angka yang tampil cocok dengan CSV (periksa minimal satu per bagian).

### Tugas 8: Verifikasi akhir dan petunjuk

**Files:** Create `app/README.md`.

- [ ] Seluruh tes backend lulus.
- [ ] Jalankan hasil build lewat `main.py`; di browser, semua permintaan jaringan hanya ke `127.0.0.1` atau `localhost`.
- [ ] Cek tampilan pada lebar 1366 dan 1920 px, dan dengan *reduced motion*.
- [ ] README: cara memasang, menjalankan, build ulang, dan menjalankan tes. Sebutkan bahwa `dist/` dan `data/ambigu.npz` ikut repo.
- [ ] Laporkan `git status`; tanyakan pengguna soal commit.
- [ ] Uji tanpa internet dilakukan pengguna (matikan Wi-Fi, buka website).
