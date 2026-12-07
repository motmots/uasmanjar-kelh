import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def klien():
    import main

    with TestClient(main.app, base_url="http://127.0.0.1:8000") as c:
        yield c


def contoh(m, n=3):
    return m.uji.iloc[:n][m.fitur + ["Attack"]].astype({f: "float64" for f in m.fitur}).copy()


def unggah(klien, isi):
    data = isi if isinstance(isi, bytes) else isi.to_csv(index=False).encode()
    return klien.post("/api/upload", files={"berkas": ("x.csv", data, "text/csv")})


def test_info(klien):
    r = klien.get("/api/info").json()
    assert r["jumlah_uji"] == 210765 and len(r["kelas"]) == 10 and len(r["fitur"]) == 47
    assert r["model"]["nama"] == "XGBoost TPE" and round(r["model"]["macro_f1_uji"], 4) == 0.6366
    assert round(r["porsi_benign"], 2) == 0.93
    assert r["jumlah_latih"] == 268424 and r["ambang_ragu"] == 0.60


def test_sampel_per_kelas(klien):
    r = klien.get("/api/sampel", params={"cara": "kelas", "kelas": "Worms"})
    assert r.status_code == 200 and r.json()["label_asli"] == "Worms"


def test_sampel_acak(klien):
    assert klien.get("/api/sampel", params={"cara": "acak"}).status_code == 200


def test_sampel_salah(klien):
    r = klien.get("/api/sampel", params={"cara": "salah"})
    assert r.status_code == 200 and r.json()["benar"] is False


@pytest.mark.parametrize("params", [{"cara": "kelas", "kelas": "Lainnya"}, {"cara": "kelas"}, {"cara": "ngawur"}])
def test_permintaan_sampel_salah_bentuk(klien, params):
    r = klien.get("/api/sampel", params=params)
    assert r.status_code == 400 and r.json()["detail"]


def test_upload_kolom_tambahan_spasi_bom(klien, m):
    df = contoh(m)
    df.insert(0, "IPV4_SRC_ADDR", "10.0.0.1")
    df.columns = [f" {c} " for c in df.columns]
    r = unggah(klien, df.to_csv(index=False).encode("utf-8-sig"))
    assert r.status_code == 200 and len(r.json()["baris"]) == 3


def test_upload_koma_di_akhir_baris_tidak_menggeser_kolom(klien, m):
    teks = contoh(m, 5).to_csv(index=False).splitlines()
    rapi = unggah(klien, "\n".join(teks).encode()).json()["baris"]
    berkoma = "\n".join([teks[0]] + [b + "," for b in teks[1:]]).encode()
    r = unggah(klien, berkoma)
    assert r.status_code == 200
    assert [b["fitur"] for b in r.json()["baris"]] == [b["fitur"] for b in rapi]


def test_upload_tanpa_attack(klien, m):
    b = unggah(klien, contoh(m).drop(columns="Attack")).json()["baris"][0]
    assert b["label_asli"] is None and b["benar"] is None


def test_upload_kolom_kurang(klien, m):
    r = unggah(klien, contoh(m).drop(columns="MIN_TTL"))
    assert r.status_code == 400 and "MIN_TTL" in r.json()["detail"]


def test_upload_teks_di_fitur(klien, m):
    df = contoh(m).astype({"IN_BYTES": "object"})
    df.loc[df.index[1], "IN_BYTES"] = "abc"
    r = unggah(klien, df)
    assert r.status_code == 400 and "IN_BYTES" in r.json()["detail"]


def test_upload_negatif(klien, m):
    df = contoh(m)
    df.loc[df.index[0], "IN_PKTS"] = -5
    r = unggah(klien, df)
    assert r.status_code == 400 and "IN_PKTS" in r.json()["detail"]


def test_upload_inf_dan_kosong(klien, m):
    df = contoh(m)
    df.loc[df.index[0], "IN_BYTES"] = np.inf
    df.loc[df.index[0], "OUT_BYTES"] = np.nan
    r = unggah(klien, df)
    assert r.status_code == 200
    fitur = r.json()["baris"][0]["fitur"]
    assert fitur["IN_BYTES"] is None and fitur["OUT_BYTES"] is None
    j = klien.post("/api/jelaskan", json={"fitur": fitur, "label_asli": None})
    assert j.status_code == 200


def test_upload_label_asing(klien, m):
    df = contoh(m)
    df["Attack"] = "Lainnya"
    r = unggah(klien, df).json()
    assert r["baris"][0]["benar"] is None and r["peringatan"]


@pytest.mark.parametrize("isi", [b"", b"a,b\n", b"\xff\xfe\x00\x81"])
def test_upload_kosong_atau_bukan_csv(klien, isi):
    r = unggah(klien, isi)
    assert r.status_code == 400 and r.json()["detail"]


def test_upload_hanya_header(klien, m):
    assert unggah(klien, contoh(m).iloc[:0]).status_code == 400


def test_upload_1001_baris(klien, m):
    r = unggah(klien, contoh(m, 1001))
    assert r.status_code == 400 and "1.000" in r.json()["detail"]


def test_upload_lebih_5mb(klien):
    assert unggah(klien, b"x" * (5 * 1024 * 1024 + 1)).status_code == 413


def test_jelaskan_baris_upload(klien, m):
    for b in unggah(klien, contoh(m, 20)).json()["baris"]:
        j = klien.post("/api/jelaskan", json={"fitur": b["fitur"], "label_asli": b["label_asli"]}).json()
        assert j["prediksi"] == b["prediksi"]


def test_jelaskan_fitur_kurang(klien):
    assert klien.post("/api/jelaskan", json={"fitur": {"IN_BYTES": 1}, "label_asli": None}).status_code == 400


def test_upload_3mb_tidak_ditulis_ke_disk(klien, monkeypatch):
    def tulis_ke_disk(self):
        raise AssertionError("upload ditulis ke disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", tulis_ke_disk)
    assert unggah(klien, b"a,b\n" + b"1,2\n" * 700_000).status_code == 400


def test_upload_inf_tetap_dikenali_ambigu(klien, m):
    baris = unggah(klien, contoh(m, 1)).json()["baris"][0]
    assert baris["sidik"].isdigit()
    j = klien.post("/api/jelaskan", json={"fitur": baris["fitur"], "label_asli": None, "sidik": str(int(m.hash_ambigu[0]))})
    assert len(j.json()["ambigu"]) >= 2


def test_host_asing_ditolak(klien):
    assert klien.get("/api/info", headers={"host": "jahat.example"}).status_code == 400
