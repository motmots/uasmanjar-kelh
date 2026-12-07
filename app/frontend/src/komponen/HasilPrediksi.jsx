import { angka, persen } from "../format.js";
import Batang from "./Batang.jsx";

export function Tanda({ benar }) {
  if (benar === null) return null;
  return <span className={benar ? "tanda tanda-benar" : "tanda tanda-salah"}>{benar ? "✓ Benar" : "✕ Salah"}</span>;
}

export default function HasilPrediksi({ data, model }) {
  return (
    <section className="kartu" aria-labelledby="judul-prediksi">
      <div className="kartu-kepala">
        <h2 id="judul-prediksi">Hasil prediksi</h2>
        <span className="keterangan">
          {data.nomor === null ? "Baris dari CSV" : `Baris uji nomor ${angka(data.nomor)}`}
        </span>
      </div>
      <dl className="ringkas">
        {data.label_asli && (
          <div>
            <dt>Label asli</dt>
            <dd>{data.label_asli}</dd>
          </div>
        )}
        <div>
          <dt>Prediksi {model}</dt>
          <dd>{data.prediksi}</dd>
        </div>
        <Tanda benar={data.benar} />
      </dl>
      <h3>Probabilitas 10 kelas</h3>
      <Batang
        maks={1}
        format={persen}
        data={data.probabilitas.map((p) => ({
          label: p.kelas,
          nilai: p.p,
          warna: p.kelas === data.prediksi ? "var(--biru)" : "var(--abu-batang)",
        }))}
      />
    </section>
  );
}
