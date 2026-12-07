import { angka, persen } from "../format.js";
import Ikon from "./Ikon.jsx";

export default function PilihSampel({ info, cara, kelas, onCara, onKelas }) {
  const pilihan = [
    { id: "kelas", nama: "Per kelas", isi: "Satu baris acak dari kelas yang kamu pilih." },
    { id: "acak", nama: "Acak", isi: `Dari ${angka(info.jumlah_uji)} baris uji, ${persen(info.porsi_benign)} Benign.` },
    { id: "salah", nama: "Salah diprediksi", isi: `Baris yang ditebak keliru oleh ${info.model.nama}.` },
    { id: "upload", nama: "Upload CSV", isi: `Berisi ${info.fitur.length} kolom fitur, maksimal 1.000 baris.` },
  ];
  return (
    <>
      <div className="pilihan">
        {pilihan.map((p) => (
          <button key={p.id} type="button" className="pilihan-kartu" aria-pressed={cara === p.id} onClick={() => onCara(p.id)}>
            <span className="pilihan-ikon">
              <Ikon nama={p.id} />
            </span>
            <strong>{p.nama}</strong>
            <span>{p.isi}</span>
          </button>
        ))}
      </div>
      {cara === "kelas" && (
        <div className="kelas-pilihan" role="group" aria-label="Pilih kelas">
          {info.kelas.map((k) => (
            <button key={k} type="button" aria-pressed={kelas === k} onClick={() => onKelas(k)}>
              {k}
            </button>
          ))}
        </div>
      )}
    </>
  );
}
