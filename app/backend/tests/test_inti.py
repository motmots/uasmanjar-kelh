import numpy as np

from inti import prediksi


def test_seratus_sampel_sama_dengan_tahap_9(m):
    rng = np.random.default_rng(42)
    y = m.uji["Attack"].values
    idx = np.concatenate([rng.choice(np.where(y == k)[0], 10, replace=False) for k in m.kelas])
    p = prediksi(m, m.uji.iloc[idx])
    assert (np.array(m.kelas)[p.argmax(1)] == y[idx]).sum() == 68


def test_seluruh_uji_sama_dengan_prediksi_tersimpan(m):
    assert (prediksi(m, m.uji).argmax(1) == m.pred_uji).all()
