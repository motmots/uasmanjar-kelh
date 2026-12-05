"""Daftar pustaka gaya APA 7 (sesuai template UAS).

Metadata setiap DOI diambil dari Crossref/DataCite (data/referensi_meta.json), jadi judul,
penulis, venue, volume, dan halaman tidak diketik manual. Di content.py, sitasi ditulis
sebagai [@kunci] atau [@kunci1; @kunci2], lalu build.py mengubahnya menjadi (Penulis, tahun).
"""
import html
import json
from pathlib import Path

META = json.loads((Path(__file__).resolve().parent / "data" / "referensi_meta.json").read_text(encoding="utf-8"))

KUNCI = {
    "luay2026": "10.1109/access.2026.3688204",
    "luay2025": "10.48550/arXiv.2503.04404",
    "sarhan2022": "10.1016/j.bdr.2022.100359",
    "sarhan2024": "10.1016/j.dcan.2022.08.012",
    "fraihat2023": "10.1016/j.iot.2023.100819",
    "fosic2023": "10.1016/j.jii.2023.100466",
    "sarhan2023": "10.1007/s10207-023-00676-0",
    "arp2024": "10.1145/3643456",
    "apruzzese2023sok": "10.1109/eurosp57164.2023.00042",
    "apruzzese2023role": "10.1145/3545574",
    "kapoor2023": "10.1016/j.patter.2023.100804",
    "flood2024": "10.1109/eurosp60621.2024.00042",
    "lanvin2023": "10.1007/978-3-031-31108-6_2",
    "cantone2024": "10.1109/access.2024.3472907",
    "layeghy2023xai": "10.1016/j.compeleceng.2023.108692",
    "layeghy2023di": "10.1016/j.knosys.2023.110626",
    "bacevicius2023": "10.3390/app13127328",
    "more2024": "10.3390/a17020064",
    "alzaher2025": "10.14569/ijacsa.2025.0160844",
    "yang2023": "10.3390/electronics12183911",
    "abdelkhalek2023": "10.1007/s11227-023-05073-x",
    "gupta2022": "10.1016/j.cose.2021.102499",
    "ren2023": "10.1016/j.eswa.2023.120420",
    "shanmugam2024": "10.3390/electronics14010069",
    "thakkar2023": "10.1016/j.inffus.2022.09.026",
    "halbouni2022": "10.1109/access.2022.3206425",
    "thaljaoui2025": "10.1007/s41870-025-02416-0",
    "hussein2026": "10.3390/ai7020039",
    "lo2022": "10.1109/noms54207.2022.9789878",
    "caville2022": "10.1016/j.knosys.2022.110030",
    "pujolperich2022": "10.1145/3543146.3543171",
    "bilot2023": "10.1109/access.2023.3275789",
    "zhong2024": "10.1016/j.cose.2024.103821",
    "altaf2023": "10.1016/j.cose.2023.103285",
    "lo2023": "10.1016/j.iot.2023.100747",
    "xu2024": "10.1016/j.comnet.2024.110495",
    "tran2024": "10.3390/app14166932",
    "deng2025": "10.1016/j.cose.2024.104132",
    "wu2025": "10.1109/tifs.2025.3530702",
    "dai2026": "10.48550/arXiv.2606.17109",
    "iqbal2026": "10.48550/arXiv.2611.04660",
    "shwartzziv2022": "10.1016/j.inffus.2021.11.011",
    "grinsztajn2022": "10.52202/068431-0037",
    "bischl2023": "10.1002/widm.1484",
    "watanabe2023": "10.48550/arXiv.2304.11127",
    "kilichev2023": "10.3390/math11173724",
    "bates2023": "10.1080/01621459.2023.2197686",
    "gaspar2024": "10.1109/access.2024.3368377",
    "arreche2024": "10.1109/access.2024.3365140",
    "barnard2022": "10.1109/lnet.2022.3186589",
    "mohale2025": "10.3389/frai.2025.1526221",
    "moustafa2015": "10.1109/milcis.2015.7348942",
    "sarhan2021": "10.1007/s11036-021-01843-0",
    "thakkar2021": "10.1007/s10462-021-10037-9",
    "akiba2019": "10.1145/3292500.3330701",
    "chen2016": "10.1145/2939672.2939785",
    "lundberg2020": "10.1038/s42256-019-0138-9",
}

JUDUL_TETAP = {
    "wu2025": "TCG-IDS: Robust network intrusion detection via temporal contrastive graph learning",
    "akiba2019": "Optuna: A next-generation hyperparameter optimization framework",
    "chen2016": "XGBoost: A scalable tree boosting system",
    "moustafa2015": "UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)",
}

MANUAL = {
    "bergkirkpatrick2012": {
        "penulis": [("Taylor", "Berg-Kirkpatrick"), ("David", "Burkett"), ("Dan", "Klein")], "tahun": 2012,
        "judul": "An empirical investigation of statistical significance in NLP",
        "venue": "Proceedings of the 2012 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning",
        "hal": "995-1005", "tipe": "proceedings-article", "url": "https://aclanthology.org/D12-1091/", "vol": None, "no": None,
    },
}


def data(kunci):
    if kunci in MANUAL:
        return MANUAL[kunci]
    m = dict(META[KUNCI[kunci]])
    m["doi"] = KUNCI[kunci]
    m["judul"] = html.unescape(html.unescape(m["judul"]))
    m["venue"] = html.unescape(html.unescape(m.get("venue") or ""))
    if kunci in JUDUL_TETAP:
        m["judul"] = JUDUL_TETAP[kunci]
    return m


def tahun(kunci):
    return int(data(kunci)["tahun"])


SUFIKS = {}


def siapkan_sufiks(dipakai):
    """APA: entri dengan label sitasi sama (Nama et al., tahun) diberi akhiran a, b, ... urut judul."""
    SUFIKS.clear()
    grup = {}
    for k in dipakai:
        grup.setdefault((_label(k), tahun(k)), []).append(k)
    for anggota in grup.values():
        if len(anggota) > 1:
            for huruf, k in zip("abcdefgh", sorted(anggota, key=lambda x: data(x)["judul"].lower())):
                SUFIKS[k] = huruf


def tahun_tampil(kunci):
    return f"{tahun(kunci)}{SUFIKS.get(kunci, '')}"


def _label(kunci):
    p = data(kunci)["penulis"]
    f = [x[1] for x in p]
    if len(f) == 1:
        return f[0]
    if len(f) == 2:
        return f"{f[0]} & {f[1]}"
    return f"{f[0]} et al."


def dalam_teks(kunci, hanya_tahun=False):
    """Sitasi dalam teks APA 7: (Nama, 2024), (Nama & Nama, 2024), (Nama et al., 2024)."""
    if hanya_tahun:
        return tahun_tampil(kunci)
    return f"{_label(kunci)}, {tahun_tampil(kunci)}"


def _inisial(given):
    bagian = given.replace(".", " ").split()
    keluar = []
    for b in bagian:
        if "-" in b:
            keluar.append("-".join(x[0] + "." for x in b.split("-") if x))
        else:
            keluar.append(b[0] + ".")
    return " ".join(keluar)


def _penulis_apa(p):
    nama = [f"{f}, {_inisial(g)}" if g else f for g, f in p]
    if len(nama) == 1:
        return nama[0]
    if len(nama) <= 20:
        return ", ".join(nama[:-1]) + ", & " + nama[-1]
    return ", ".join(nama[:19]) + ", ... " + nama[-1]


def daftar_pustaka(kunci):
    """Kembalikan daftar run (teks, miring) untuk satu entri APA 7."""
    m = data(kunci)
    judul = m["judul"].rstrip(".")
    titik = "" if judul.endswith(("?", "!")) else "."
    runs = [(f"{_penulis_apa(m['penulis'])} ({tahun_tampil(kunci)}). ", False)]
    tipe = m.get("tipe")
    if tipe == "preprint":
        runs += [(judul, True), (f"{titik} ", False), ("arXiv", False), (". ", False)]
    elif tipe == "proceedings-article" or (m.get("venue") or "").lower().startswith(("proceedings", "2023 ieee", "2024 ieee", "noms", "advances in neural")):
        runs += [(f"{judul}{titik} In ", False), (m["venue"], True)]
        if m.get("vol") and "Advances" in m["venue"]:
            runs += [(f" (Vol. {m['vol']}", False), (f", pp. {m['hal']})" if m.get("hal") else ")", False)]
        elif m.get("hal"):
            runs += [(f" (pp. {m['hal']})", False)]
        runs += [(". ", False)]
    else:
        runs += [(f"{judul}{titik} ", False), (m["venue"], True)]
        if m.get("vol"):
            runs += [(", ", False), (str(m["vol"]), True)]
            if m.get("no"):
                runs += [(f"({m['no']})", False)]
        if m.get("hal"):
            runs += [(f", {m['hal']}", False)]
        runs += [(". ", False)]
    if m.get("doi"):
        runs.append((f"https://doi.org/{m['doi']}", False))
    elif m.get("url"):
        runs.append((m["url"], False))
    return runs


def kunci_urut_apa(daftar):
    return sorted(daftar, key=lambda k: (data(k)["penulis"][0][1].lower(), tahun(k), data(k)["judul"].lower()))
