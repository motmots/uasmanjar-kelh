"""Satu perintah untuk membangun ulang paper: python build.py

Urutan: gambar -> cek -> DOCX (diisi di atas template dosen) -> PDF (dikonversi dari DOCX
oleh Microsoft Word lewat docx2pdf) -> render tiap halaman PDF ke PNG untuk dicek.
Opsi: --tanpa-gambar (pakai PNG yang sudah ada), --tanpa-pdf.
"""
import copy
import re
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

import checks
import content as C
import figures
import references as R

SKRIP = Path(__file__).resolve().parent
OUTPUT = SKRIP.parent / "output"
TEMPLATE = SKRIP / "template" / "template.docx"
NAMA = "Paper_UAS_Kelompok_H_NF-UNSW-NB15-v3"
OUTPUT.mkdir(exist_ok=True)

POLA = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[-?@[\w]+(?:;\s*-?@[\w]+)*\])")


def ganti_rujukan(teks, nomor):
    return re.sub(r"\{(fig|tab):([\w]+)\}", lambda m: str(nomor[(m.group(1), m.group(2))]), teks)


def sitasi(token):
    bagian = []
    for k in re.findall(r"-?@[\w]+", token):
        bagian.append(R.dalam_teks(k[2:], hanya_tahun=True) if k.startswith("-") else R.dalam_teks(k[1:]))
    return "(" + "; ".join(bagian) + ")"


def tulis_runs(par, teks, nomor, ukuran=None, miring=False):
    teks = ganti_rujukan(teks, nomor)
    for potong in POLA.split(teks):
        if not potong:
            continue
        tebal = it = kode = False
        if potong.startswith("**"):
            potong, tebal = potong[2:-2], True
        elif potong.startswith("*") and potong.endswith("*"):
            potong, it = potong[1:-1], True
        elif potong.startswith("`"):
            potong, kode = potong[1:-1], True
        elif potong.startswith("[") and "@" in potong:
            potong = sitasi(potong)
        r = par.add_run(potong)
        r.bold = tebal or None
        r.italic = (it or miring) or None
        if kode:
            r.font.name = "Consolas"
            r.font.size = Pt((ukuran or 12) - 1.5)
        elif ukuran:
            r.font.size = Pt(ukuran)
    return par


def baru_setelah(prototipe, induk_akhir):
    """Salin paragraf prototipe template, kosongkan isinya, tempel sebelum sectPr."""
    el = copy.deepcopy(prototipe)
    for r in el.findall(qn("w:r")):
        el.remove(r)
    induk_akhir.addprevious(el)
    return el


def atur_spasi(par, sebelum=0, sesudah=6, rapat=False):
    pf = par.paragraph_format
    pf.space_before = Pt(sebelum)
    pf.space_after = Pt(sesudah)
    if rapat:
        pf.line_spacing = 1.0


def jaga_bersama(par):
    par.paragraph_format.keep_with_next = True


def sel_teks(sel, teks, nomor, tebal=False, ukuran=9, rata=None):
    p = sel.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    if rata:
        p.alignment = rata
    tulis_runs(p, teks, nomor, ukuran=ukuran)
    if tebal:
        for r in p.runs:
            r.bold = True


def batas_tabel(tabel):
    tblPr = tabel._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)


def bangun_docx():
    doc = Document(str(TEMPLATE))
    body = doc.element.body
    sect = body.find(qn("w:sectPr"))
    P = doc.paragraphs

    proto_h1 = copy.deepcopy(P[20]._p)
    proto_h2 = copy.deepcopy(P[28]._p)
    proto_caption = copy.deepcopy(P[35]._p)
    proto_kosong = copy.deepcopy(P[22]._p)
    for np_ in proto_h2.findall(".//" + qn("w:numPr")):
        np_.getparent().remove(np_)

    def isi_teks(par, teks):
        runs = par.runs
        runs[0].text = teks
        for r in runs[1:]:
            r._r.getparent().remove(r._r)

    isi_teks(P[0], C.JUDUL)
    isi_teks(P[2], C.PENULIS)
    P[3]._p.getparent().remove(P[3]._p)

    for idx, (label, teks) in zip([7, 9, 11, 13, 15], C.ABSTRAK):
        par = P[idx]
        par.runs[0].text = label
        for r in par.runs[1:]:
            r._r.getparent().remove(r._r)
        par.add_run(" " + teks)
    kw = P[17]
    for r in kw.runs[1:]:
        r._r.getparent().remove(r._r)
    kw.add_run(" " + C.KATA_KUNCI)

    awal = P[20]._p
    hapus = []
    el = awal
    while el is not None and el is not sect:
        hapus.append(el)
        el = el.getnext()
    for el in hapus:
        body.remove(el)

    nomor = {}
    n_fig = n_tab = 0
    for blok in C.ISI:
        if blok[0] == "fig":
            n_fig += 1
            nomor[("fig", blok[1])] = n_fig
        elif blok[0] == "tab":
            n_tab += 1
            nomor[("tab", blok[1])] = n_tab

    R.siapkan_sufiks(checks.kunci_dipakai())
    from docx.text.paragraph import Paragraph

    def par_dari(el):
        return Paragraph(el, doc._body)

    h2 = h3 = 0
    pertama = True
    for blok in C.ISI:
        jenis = blok[0]
        if jenis == "h1":
            if not pertama:
                baru_setelah(proto_kosong, sect)
            pertama = False
            p = par_dari(baru_setelah(proto_h1, sect))
            r = p.add_run(blok[1])
            r.bold = True
            r.font.size = Pt(14)
            jaga_bersama(p)
            h2 = h3 = 0
        elif jenis == "h2":
            h2 += 1
            h3 = 0
            p = par_dari(baru_setelah(proto_h2, sect))
            r = p.add_run(f"{h2}. {blok[1]}")
            r.bold = True
            r.font.size = Pt(14)
            atur_spasi(p, sebelum=6, sesudah=2)
            jaga_bersama(p)
        elif jenis == "h3":
            h3 += 1
            p = par_dari(baru_setelah(proto_h2, sect))
            r = p.add_run(f"{h2}.{h3} {blok[1]}")
            r.bold = True
            r.font.size = Pt(12)
            atur_spasi(p, sebelum=6, sesudah=2)
            jaga_bersama(p)
        elif jenis == "p":
            p = par_dari(baru_setelah(proto_kosong, sect))
            tulis_runs(p, blok[1], nomor)
            atur_spasi(p, sesudah=6)
        elif jenis == "list":
            for i, item in enumerate(blok[1], 1):
                p = par_dari(baru_setelah(proto_kosong, sect))
                p.paragraph_format.left_indent = Cm(0.75)
                p.paragraph_format.first_line_indent = Cm(-0.5)
                tulis_runs(p, f"{i}.  {item}", nomor)
                atur_spasi(p, sesudah=3)
            p.paragraph_format.space_after = Pt(6)
        elif jenis == "eq":
            p = par_dari(baru_setelah(proto_kosong, sect))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(blok[1])
            r.font.name = "Cambria Math"
            r.font.size = Pt(11.5)
            atur_spasi(p, sebelum=3, sesudah=6)
        elif jenis == "fig":
            _, nama, caption, lebar = blok
            p = par_dari(baru_setelah(proto_kosong, sect))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(figures.FIG / f"{nama}.png"), width=Cm(lebar))
            atur_spasi(p, sebelum=6, sesudah=2)
            jaga_bersama(p)
            c = par_dari(baru_setelah(proto_caption, sect))
            r = c.add_run(f"Gambar {nomor[('fig', nama)]}. ")
            r.bold = True
            r.font.size = Pt(10)
            tulis_runs(c, caption, nomor, ukuran=10)
            atur_spasi(c, sesudah=10)
        elif jenis == "tab":
            _, tid, caption, header, baris, lebar, catatan = blok
            c = par_dari(baru_setelah(proto_caption, sect))
            r = c.add_run(f"Tabel {nomor[('tab', tid)]}. ")
            r.bold = True
            r.font.size = Pt(10)
            tulis_runs(c, caption, nomor, ukuran=10)
            atur_spasi(c, sebelum=6, sesudah=3)
            jaga_bersama(c)
            t = doc.add_table(rows=1 + len(baris), cols=len(header))
            t.style = doc.styles["Table Grid"]
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            batas_tabel(t)
            angka_kanan = lambda s: bool(re.fullmatch(r"[≈+\-]?[\d.]+(,\d+)?\*?( / [\d.]+)?", s.strip()))
            for j, h in enumerate(header):
                sel_teks(t.rows[0].cells[j], h, nomor, tebal=True)
            for i, b in enumerate(baris, 1):
                for j, v in enumerate(b):
                    sel_teks(t.rows[i].cells[j], v, nomor, rata=WD_ALIGN_PARAGRAPH.RIGHT if (j > 0 and angka_kanan(v)) else None,
                             tebal=(v == "Total" or b[0] == "Penelitian ini"))
            for row in t.rows:
                row.cells[0]._tc.get_or_add_tcPr()
                trPr = row._tr.get_or_add_trPr()
                cs = OxmlElement("w:cantSplit")
                trPr.append(cs)
                for j, w in enumerate(lebar):
                    row.cells[j].width = Cm(w)
            hdr = t.rows[0]._tr.get_or_add_trPr()
            th = OxmlElement("w:tblHeader")
            hdr.append(th)
            for row in t.rows[:-1]:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        par.paragraph_format.keep_with_next = True
            sect.addprevious(t._tbl)
            if catatan:
                n = par_dari(baru_setelah(proto_kosong, sect))
                tulis_runs(n, catatan, nomor, ukuran=8.5, miring=True)
                atur_spasi(n, sebelum=2, sesudah=10)
            else:
                n = par_dari(baru_setelah(proto_kosong, sect))
                atur_spasi(n, sebelum=0, sesudah=4)

    baru_setelah(proto_kosong, sect)
    p = par_dari(baru_setelah(proto_h1, sect))
    r = p.add_run("References")
    r.bold = True
    r.font.size = Pt(14)
    jaga_bersama(p)
    for k in R.kunci_urut_apa(checks.kunci_dipakai()):
        p = par_dari(baru_setelah(proto_kosong, sect))
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        atur_spasi(p, sesudah=4)
        for teks, miring in R.daftar_pustaka(k):
            run = p.add_run(teks)
            run.font.size = Pt(10.5)
            if miring:
                run.italic = True

    tujuan = OUTPUT / f"{NAMA}.docx"
    doc.save(str(tujuan))
    return tujuan


def ke_pdf(docx):
    from docx2pdf import convert
    pdf = docx.with_suffix(".pdf")
    convert(str(docx), str(pdf))
    return pdf


def render(pdf):
    import fitz
    folder = Path(tempfile.gettempdir()) / "great_paper_render"
    folder.mkdir(exist_ok=True)
    for f in folder.glob("*.png"):
        f.unlink()
    d = fitz.open(str(pdf))
    for i, hal in enumerate(d, 1):
        hal.get_pixmap(dpi=110).save(str(folder / f"hal_{i:02d}.png"))
    return folder, len(d)


if __name__ == "__main__":
    laporan = None
    if "--tanpa-gambar" not in sys.argv:
        print("Membuat gambar ...")
        laporan = figures.buat_semua()
    gagal, info = checks.periksa(laporan)
    print("Cek:", info)
    if gagal:
        print("GAGAL:\n- " + "\n- ".join(gagal))
        sys.exit(1)
    docx = bangun_docx()
    print("DOCX:", docx)
    if "--tanpa-pdf" not in sys.argv:
        pdf = ke_pdf(docx)
        folder, n = render(pdf)
        print(f"PDF: {pdf} ({n} halaman). Render halaman: {folder}")
