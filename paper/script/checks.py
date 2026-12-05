"""Pemeriksaan otomatis sebelum DOCX dibangun. build.py berhenti kalau ada yang gagal."""
import re

import content as C
import references as R

POLA_SITASI = re.compile(r"\[(-?@[\w]+(?:;\s*-?@[\w]+)*)\]")
POLA_RUJUKAN = re.compile(r"\{(fig|tab):([\w]+)\}")


def semua_teks():
    teks = [C.JUDUL, C.PENULIS, C.KATA_KUNCI] + [a + " " + b for a, b in C.ABSTRAK]
    for blok in C.ISI:
        jenis = blok[0]
        if jenis in ("h1", "h2", "h3", "p", "eq"):
            teks.append(blok[1])
        elif jenis == "list":
            teks.extend(blok[1])
        elif jenis == "fig":
            teks.append(blok[2])
        elif jenis == "tab":
            teks.append(blok[2])
            teks.extend(blok[3])
            teks.extend(sel for baris in blok[4] for sel in baris)
            if blok[6]:
                teks.append(blok[6])
    return teks


def kunci_dipakai():
    dipakai = []
    for t in semua_teks():
        for grup in POLA_SITASI.findall(t):
            for k in re.findall(r"-?@([\w]+)", grup):
                if k not in dipakai:
                    dipakai.append(k)
    return dipakai


def periksa(laporan_gambar=None):
    gagal = []
    teks = semua_teks()

    em = [t[:60] for t in teks if "—" in t]
    if em:
        gagal.append(f"Em dash ditemukan di {len(em)} teks, contoh: {em[0]}")

    dipakai = kunci_dipakai()
    tidak_dikenal = [k for k in dipakai if k not in R.KUNCI and k not in R.MANUAL]
    if tidak_dikenal:
        gagal.append(f"Sitasi tanpa entri referensi: {tidak_dikenal}")
    tidak_dikutip = [k for k in list(R.KUNCI) + list(R.MANUAL) if k not in dipakai]
    if tidak_dikutip:
        gagal.append(f"Referensi tidak pernah dikutip: {tidak_dikutip}")

    baru = [k for k in dipakai if R.tahun(k) >= 2021]
    lama = [k for k in dipakai if R.tahun(k) < 2021]
    if len(baru) < 30:
        gagal.append(f"Referensi 5 tahun terakhir hanya {len(baru)} (minimal 30)")
    if len(lama) > 5:
        gagal.append(f"Referensi lebih dari 5 tahun ada {len(lama)} (template menyarankan maksimal 5): {lama}")

    gambar = [b[1] for b in C.ISI if b[0] == "fig"]
    tabel = [b[1] for b in C.ISI if b[0] == "tab"]
    dirujuk = {(j, n) for t in teks for j, n in POLA_RUJUKAN.findall(t)}
    for g in gambar:
        if ("fig", g) not in dirujuk:
            gagal.append(f"Gambar {g} tidak dirujuk di teks")
    for t in tabel:
        if ("tab", t) not in dirujuk:
            gagal.append(f"Tabel {t} tidak dirujuk di teks")
    for j, n in dirujuk:
        if (j == "fig" and n not in gambar) or (j == "tab" and n not in tabel):
            gagal.append(f"Rujukan {j}:{n} tidak punya gambar/tabel")

    if laporan_gambar:
        for nama, masalah in laporan_gambar.items():
            if masalah:
                gagal.append(f"Teks tumpang tindih di {nama}: {masalah[:3]}")

    info = {"referensi_dikutip": len(dipakai), "referensi_5_tahun": len(baru), "referensi_lama": lama,
            "gambar": len(gambar), "tabel": len(tabel)}
    return gagal, info


if __name__ == "__main__":
    g, i = periksa()
    print(i)
    print("\n".join(g) if g else "Semua cek lolos.")
