import json

import numpy as np

from inti import jelaskan, kontribusi, prediksi, ragu, tetangga


def test_kontribusi_menjumlah_ke_skor_mentah(m):
    for i in range(5):
        df1 = m.uji.iloc[[i]]
        k, bias = kontribusi(m, df1)
        assert k.shape == (10, 47) and bias.shape == (10,)
        e = np.exp(k.sum(1) + bias)
        np.testing.assert_allclose(e / e.sum(), prediksi(m, df1)[0], atol=1e-4)


def test_tetangga_dari_titik_latih_sendiri(m):
    jarak_nol = m.tetangga_X[0]
    d = ((m.tetangga_X - jarak_nol) ** 2).sum(1)
    assert d.min() == 0
    assert len(tetangga(m, m.uji.iloc[[0]])) == 10
    assert set(tetangga(m, m.uji.iloc[[0]])) <= set(m.kelas)


def test_ambang_ragu():
    assert ragu(np.array([0.59, 0.41] + [0.0] * 8))
    assert not ragu(np.array([0.60, 0.40] + [0.0] * 8))


def test_bentuk_hasil(m):
    h = jelaskan(m, m.uji.iloc[[0]], m.uji["Attack"].iloc[0], 0)
    assert len(h["probabilitas"]) == 10 and len(h["shap"]) == 8 and len(h["tetangga"]) == 10
    assert h["probabilitas"][0]["kelas"] == h["prediksi"]
    assert h["benar"] == (h["prediksi"] == h["label_asli"])
    assert len(h["fitur"]) == 47
    json.dumps(h, allow_nan=False)


def test_tanpa_label_asli(m):
    assert jelaskan(m, m.uji.iloc[[0]], None)["benar"] is None
