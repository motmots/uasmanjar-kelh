import json

import numpy as np

from inti import AKAR
from laporan import analisis, hasil


def test_hasil():
    h = hasil(AKAR)
    assert (h["terbaik"]["model"], h["terbaik"]["versi"]) == ("Extra Trees", "GridSearch")
    assert round(h["terbaik"]["macro_f1"], 4) == 0.6463
    assert len(h["metode"]) == 11 and len(h["tuning"]) == 3 and len(h["cv"]) == 3
    assert h["metode"][-1]["model"] == "GCN berbobot"
    c = np.array(h["confusion"]["matriks"])
    assert c.sum() == 210765
    f1 = 2 * np.diag(c) / (c.sum(0) + c.sum(1))
    assert round(float(f1.mean()), 4) == 0.6463
    xgb = next(t for t in h["tuning"] if t["model"] == "XGBoost")
    assert round(xgb["tpe"]["uji"], 4) == 0.6366 and round(xgb["tpe"]["validasi"], 4) == 0.6375
    assert next(c for c in h["cv"] if c["model"] == "Extra Trees")["p_holm"] is None
    json.dumps(h, allow_nan=False)


def test_analisis():
    a = analisis(AKAR)
    assert a["shap_global"]["model"] == "Random Forest GridSearch"
    assert len(a["shap_global"]["baris"]) == 47
    assert [x["model"] for x in a["f1_per_kelas"]] == ["Extra Trees GridSearch", "XGBoost TPE"]
    assert all(len(x["baris"]) == 10 for x in a["f1_per_kelas"])
    assert len(a["ttl"]["baris"]) == 10 and len(a["subnet"]["baris"]) == 10
    assert len(a["ambigu"]["pasangan"]["matriks"]) == 10 and a["tertukar"]
    nama = {x["model"] for x in a["tertukar"]} | {x["model"] for x in a["ambigu"]["kesalahan"]}
    assert {"Random Forest GridSearch", "Extra Trees TPE", "XGBoost TPE"} <= nama
    assert not nama & {"Random Forest", "Extra Trees", "XGBoost"}
    assert a["ambigu"]["ringkasan"]["baris_ambigu"] == 30907
    json.dumps(a, allow_nan=False)
