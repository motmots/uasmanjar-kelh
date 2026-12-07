import { useEffect, useRef, useState } from "react";

import * as api from "../api.js";
import { angka, desimal } from "../format.js";
import HasilPrediksi from "../komponen/HasilPrediksi.jsx";
import Ikon from "../komponen/Ikon.jsx";
import Penjelasan from "../komponen/Penjelasan.jsx";
import PilihSampel from "../komponen/PilihSampel.jsx";
import Upload from "../komponen/Upload.jsx";
import { hanyaTerakhir } from "../terakhir.js";

const AWAL = { memuat: false, data: null, galat: null };

export default function Demo() {
  const [info, setInfo] = useState(null);
  const [galatInfo, setGalatInfo] = useState(null);
  const [cara, setCara] = useState("kelas");
  const [kelas, setKelas] = useState("");
  const [jawaban, setJawaban] = useState(AWAL);
  const [unggahan, setUnggahan] = useState(null);
  const [terpilih, setTerpilih] = useState(null);
  const urutan = useRef(hanyaTerakhir());
  const panel = useRef(null);

  useEffect(() => {
    api.info().then(
      (i) => {
        setInfo(i);
        setKelas(i.kelas.find((k) => k !== "Benign"));
      },
      (e) => setGalatInfo(e.message),
    );
  }, []);

  // Satu pintu untuk semua permintaan, supaya jawaban lama tidak menimpa yang baru.
  const kirim = (minta, terima) => {
    setJawaban((j) => ({ ...j, memuat: true, galat: null }));
    urutan.current(minta, (nilai, e) => {
      if (e) setJawaban({ memuat: false, data: null, galat: e.message });
      else terima(nilai);
    });
  };
  const tampilkan = (data) => setJawaban({ memuat: false, data, galat: null });

  const ambil = (c, k) => kirim(() => api.sampel(c, c === "kelas" ? k : undefined), tampilkan);

  const gantiCara = (c) => {
    setCara(c);
    urutan.current.batalkan();
    setJawaban(AWAL);
    setUnggahan(null);
    setTerpilih(null);
    if (c === "acak" || c === "salah") ambil(c);
  };

  const gantiKelas = (k) => {
    setKelas(k);
    ambil("kelas", k);
  };

  const unggah = (berkas) => {
    setUnggahan(null);
    setTerpilih(null);
    setJawaban(AWAL);
    kirim(
      () => api.upload(berkas),
      (u) => {
        setUnggahan({ ...u, nama: berkas.name });
        setJawaban(AWAL);
      },
    );
  };

  const pilihBaris = (b) => {
    setTerpilih(b.no);
    kirim(() => api.jelaskan(b.fitur, b.label_asli, b.sidik), tampilkan);
  };

  const tombolAtas = () => {
    if (cara !== "upload") ambil(cara, kelas);
    panel.current?.scrollIntoView({ block: "start" });
  };

  return (
    <>
      <section className="sampul">
        {info && <p className="pil">{angka(info.jumlah_uji)} aliran data uji, {info.kelas.length} kelas</p>}
        <h1>Kenali serangan jaringan, pahami alasannya.</h1>
        <p className="sampul-sub">
          Coba model klasifikasi serangan pada data NF-UNSW-NB15-v3, lalu lihat kenapa ia menebak begitu.
        </p>
        <button type="button" className="tombol tombol-utama" onClick={tombolAtas} disabled={!info}>
          Ambil sampel
        </button>
      </section>

      <div className="isi">
        {galatInfo && <p className="catatan catatan-merah" role="alert">{galatInfo}</p>}
        {!info && !galatInfo && <p className="keterangan">Memuat model…</p>}

        {info && (
          <div className="panel" ref={panel}>
            <nav className="rel" aria-label="Pintasan halaman">
              <a href="#demo" title="Demo" aria-label="Demo" aria-current="page"><Ikon nama="demo" /></a>
              <a href="#hasil" title="Hasil penelitian" aria-label="Hasil penelitian"><Ikon nama="hasil" /></a>
              <a href="#analisis" title="Analisis model" aria-label="Analisis model"><Ikon nama="analisis" /></a>
            </nav>
            <div className="panel-isi">
              <h2 className="panel-judul">Mau uji sampel yang mana?</h2>
              <p className="keterangan tengah">
                Model: <strong>{info.model.nama}</strong>, macro-F1 uji {desimal(info.model.macro_f1_uji, 4)}. Kelas
                serangan lebih sering salah ditebak daripada Benign, <a href="#analisis">lihat rinciannya</a>.
              </p>
              <PilihSampel info={info} cara={cara} kelas={kelas} onCara={gantiCara} onKelas={gantiKelas} />
              {cara === "upload" && (
                <Upload info={info} unggahan={unggahan} terpilih={terpilih} onBerkas={unggah} onPilih={pilihBaris} />
              )}
              {cara !== "upload" && (
                <p className="tengah">
                  <button type="button" className="tombol tombol-utama" onClick={() => ambil(cara, kelas)}>
                    {jawaban.data ? "Ambil sampel lain" : "Ambil sampel"}
                  </button>
                </p>
              )}
            </div>
          </div>
        )}

        <div aria-live="polite" aria-busy={jawaban.memuat}>
          {jawaban.memuat && <p className="keterangan tengah">Memproses…</p>}
          {jawaban.galat && <p className="catatan catatan-merah" role="alert">{jawaban.galat}</p>}
          {info && !jawaban.data && !jawaban.memuat && !jawaban.galat && (
            <p className="kosong">
              {cara === "upload"
                ? "Upload CSV, lalu klik satu baris untuk melihat prediksi dan alasannya."
                : "Belum ada sampel. Pilih cara di atas untuk melihat prediksi dan alasannya."}
            </p>
          )}
          {info && jawaban.data && (
            <div className={jawaban.memuat ? "hasil-grid lama" : "hasil-grid"}>
              <HasilPrediksi data={jawaban.data} model={info.model.nama} />
              <Penjelasan data={jawaban.data} info={info} />
            </div>
          )}
        </div>
      </div>
    </>
  );
}
