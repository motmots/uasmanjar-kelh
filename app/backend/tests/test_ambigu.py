import numpy as np

from inti import AKAR, label_ambigu

BERKAS = AKAR / "app" / "backend" / "data" / "ambigu.npz"


def test_jumlah_baris_ambigu_sama_dengan_tahap_1():
    assert int(np.load(BERKAS)["jumlah_baris_ambigu"]) == 30907


def test_tanda_sejajar_dengan_uji(m):
    assert len(m.uji_hash) == len(m.uji) == 210765
    ambigu = [h for h in m.uji_hash if label_ambigu(m, h)]
    assert ambigu and all(len(label_ambigu(m, h)) >= 2 for h in ambigu[:50])


def test_label_asli_baris_ambigu_ada_di_daftarnya(m):
    pasangan = [(h, y) for h, y in zip(m.uji_hash, m.uji["Attack"]) if label_ambigu(m, h)]
    assert all(y in label_ambigu(m, h) for h, y in pasangan)
