import { angka, desimal, persen } from "../format.js";
import Batang from "./Batang.jsx";

const bertanda = (x) => `${x > 0 ? "+" : ""}${desimal(x, 2)}`;

function hitung(daftar) {
  const jumlah = new Map();
  for (const x of daftar) jumlah.set(x, (jumlah.get(x) ?? 0) + 1);
  return [...jumlah].sort((a, b) => b[1] - a[1]);
}

export default function Penjelasan({ data, info }) {
  const teratas = data.probabilitas[0];
  return (
    <section className="kartu" aria-labelledby="judul-kenapa">
      <h2 id="judul-kenapa">Kenapa model memprediksi ini?</h2>

      {data.ragu && (
        <p className="catatan catatan-kuning">
          <strong>Model ragu.</strong> Probabilitas tertinggi hanya {persen(teratas.p)}, di bawah ambang{" "}
          {persen(info.ambang_ragu)}.
        </p>
      )}
      {data.ambigu.length > 0 && (
        <p className="catatan catatan-kuning">
          <strong>Label ambigu.</strong> Di dataset ada baris dengan {info.fitur.length} fitur yang sama persis tetapi
          berlabel: {data.ambigu.join(", ")}. Dari fitur ini saja, label-label itu tidak bisa dibedakan.
        </p>
      )}

      <h3>Fitur yang paling berpengaruh (SHAP)</h3>
      <p className="keterangan">
        Untuk kelas <strong>{data.prediksi}</strong>. Biru mendorong ke kelas itu, oranye menjauhkan. Satuannya skor
        mentah model (log-odds), bukan persen.
      </p>
      <Batang
        format={bertanda}
        data={data.shap.map((s) => ({
          label: s.fitur,
          catatan: `nilai ${s.nilai === null ? "kosong atau tak hingga" : angka(s.nilai)}`,
          nilai: s.kontribusi,
          warna: s.kontribusi < 0 ? "var(--oranye)" : "var(--biru)",
        }))}
      />

      <h3>10 tetangga terdekat di data latih</h3>
      <ul className="tetangga">
        {hitung(data.tetangga).map(([kelas, n]) => (
          <li key={kelas} className={kelas === data.prediksi ? "sama" : undefined}>
            {kelas} <strong>{n}</strong>
          </li>
        ))}
      </ul>
      <p className="keterangan">
        Dicari dari {angka(info.jumlah_latih)} baris latih. Benign di data latih sudah dikurangi, jadi tetangga Benign
        lebih jarang muncul daripada di data asli. Ini hanya pembanding: {info.model.nama} tidak memakai tetangga untuk
        memutuskan.
      </p>
    </section>
  );
}
