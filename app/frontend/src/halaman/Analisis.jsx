import { useState } from "react";

import * as api from "../api.js";
import { angka, desimal, persen } from "../format.js";
import Batang from "../komponen/Batang.jsx";
import Halaman, { Bagian } from "../komponen/Halaman.jsx";
import Matriks from "../komponen/Matriks.jsx";
import Tabel from "../komponen/Tabel.jsx";

const WARNA = ["var(--biru)", "var(--oranye)", "var(--hijau-aqua)"];
const RATA = "Rata-rata kelas serangan";

function Pilihan({ label, daftar, nilai, onGanti }) {
  return (
    <div className="kelas-pilihan kiri" role="group" aria-label={label}>
      {daftar.map((x) => (
        <button key={x} type="button" aria-pressed={x === nilai} onClick={() => onGanti(x)}>
          {x}
        </button>
      ))}
    </div>
  );
}

function Tertukar({ data }) {
  const model = [...new Set(data.map((d) => d.model))];
  const [pilih, setPilih] = useState("XGBoost TPE");
  return (
    <>
      <Pilihan label="Pilih model" daftar={model} nilai={pilih} onGanti={setPilih} />
      <Tabel key={pilih} baris={data.filter((d) => d.model === pilih)} kunci={(b) => `${b.sebenarnya}-${b.ditebak}`}
        kolom={[
          { nama: "Label asli", nilai: (b) => b.sebenarnya },
          { nama: "Ditebak", nilai: (b) => b.ditebak },
          { nama: "Jumlah baris", nilai: (b) => b.jumlah, tampil: (b) => angka(b.jumlah), angka: true },
          { nama: "Dari kelas asli", nilai: (b) => b.persen_dari_kelas, tampil: (b) => `${desimal(b.persen_dari_kelas, 1)}%`, angka: true },
          { nama: "Di antaranya ambigu", nilai: (b) => b.porsi_ambigu, tampil: (b) => `${desimal(b.porsi_ambigu, 1)}%`, angka: true },
        ]} />
    </>
  );
}

// Porsi tiga nilai per kelas sebagai batang bertumpuk, angkanya ditulis di samping.
function Tumpuk({ data, nama }) {
  return (
    <table className="tumpuk" aria-label={nama}>
      <thead>
        <tr>
          <th>Kelas</th>
          <th aria-hidden="true" />
          {data.kolom.map((k, i) => (
            <th key={k} className="kanan">
              <span className="kunci-warna" style={{ background: WARNA[i] }} aria-hidden="true" />
              {k}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {data.baris.map((b) => (
          <tr key={b.kelas}>
            <th scope="row">{b.kelas}</th>
            <td className="tumpuk-jalur" aria-hidden="true">
              <span>
                {b.nilai.map((v, i) => (
                  v > 0.001 && <i key={data.kolom[i]} style={{ width: `${v * 100}%`, background: WARNA[i] }}
                    title={`${b.kelas}, ${data.kolom[i]}: ${persen(v)}`} />
                ))}
              </span>
            </td>
            {b.nilai.map((v, i) => (
              <td key={data.kolom[i]} className="kanan">{persen(v)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ShapGlobal({ data }) {
  const [kelas, setKelas] = useState(RATA);
  const i = data.kelas.indexOf(kelas);
  const teratas = data.baris
    .map((b) => ({ label: b.fitur, nilai: i < 0 ? b.rata_serangan : b.per_kelas[i], warna: "var(--biru)" }))
    .sort((a, b) => b.nilai - a.nilai)
    .slice(0, 10);
  return (
    <>
      <Pilihan label="Pilih kelas" daftar={[RATA, ...data.kelas]} nilai={kelas} onGanti={setKelas} />
      <Batang data={teratas} format={(x) => desimal(x, 3)} />
    </>
  );
}

export default function Analisis() {
  return (
    <Halaman muat={api.analisis} judul="Analisis model"
      sub="Di mana model salah, kenapa, dan seberapa jauh skornya bisa dipercaya.">
      {(d) => (
        <>
          <Bagian judul="F1 per kelas di data uji"
            kesimpulan="Benign dikenali hampir sempurna, sedangkan F1 jenis serangan jauh lebih bervariasi. Pada model terbaik, serangan dengan F1 tertinggi adalah Worms (0,87), Exploits (0,79), dan Fuzzers (0,76); terendah DoS (0,46), Analysis (0,36), dan Backdoor (0,19).">
            <div className="dua-kolom">
              {d.f1_per_kelas.map((m) => (
                <div key={m.model}>
                  <h3>{m.model}</h3>
                  <Batang maks={1} format={(x) => desimal(x, 2)}
                    data={m.baris.map((b) => ({ label: b.kelas, catatan: `${angka(b.jumlah)} baris`, nilai: b.f1, warna: "var(--biru)" }))} />
                </div>
              ))}
            </div>
          </Bagian>

          <Bagian judul="Kelas yang sering tertukar"
            kesimpulan="Penyebab utamanya tumpang tindih fitur: Exploits, Fuzzers, DoS, dan Backdoor memakai protokol aplikasi, port, dan pola TCP yang mirip. Hanya sekitar 6% kesalahan yang jatuh di baris berlabel ambigu.">
            <Tertukar data={d.tertukar} />
          </Bagian>

          <Bagian judul="Label ambigu"
            kesimpulan="Baris ambigu punya fitur yang identik tetapi label berbeda. Ini hanya terjadi antar jenis serangan, tidak pernah melibatkan Benign, dan paling sering antara Fuzzers dan Exploits. Model sempurna pun tidak bisa memisahkannya.">
            <p>
              <strong>{angka(d.ambigu.ringkasan.baris_ambigu)}</strong> baris ({desimal(d.ambigu.ringkasan.persen, 2)}% data
              asli) berlabel ambigu. Setelah duplikat dihapus, batas atas akurasi model apa pun adalah{" "}
              {desimal(d.ambigu.ringkasan.batas_akurasi, 2)}%. Ini batas dari data, bukan skor model.
            </p>
            <h3>Jumlah vektor fitur unik yang muncul di dua kelas</h3>
            <Matriks kelas={d.ambigu.pasangan.kelas} matriks={d.ambigu.pasangan.matriks} judul="Pasangan kelas ambigu"
              kalimat={(a, b, x) => `${a} dan ${b}: ${angka(x)} vektor fitur yang sama.`} />
            <h3>Kesalahan di data uji yang jatuh pada baris ambigu</h3>
            <Tabel baris={d.ambigu.kesalahan} kunci={(b) => b.model}
              kolom={[
                { nama: "Model", nilai: (b) => b.model },
                { nama: "Jumlah salah", nilai: (b) => b.jumlah_salah, tampil: (b) => angka(b.jumlah_salah), angka: true },
                { nama: "Di baris ambigu", nilai: (b) => b.salah_di_baris_ambigu, tampil: (b) => angka(b.salah_di_baris_ambigu), angka: true },
                { nama: "Porsi", nilai: (b) => b.persen_salah_dari_ambigu, tampil: (b) => `${desimal(b.persen_salah_dari_ambigu, 1)}%`, angka: true },
              ]} />
          </Bagian>

          <Bagian judul="Jalan pintas: TTL dan alamat IP"
            kesimpulan="TTL hampir memisahkan Benign dari serangan dengan sendirinya, dan seluruh serangan datang dari empat host 175.45.176.0 sampai 175.45.176.3. IP dan waktu sudah dibuang sebelum pelatihan, tetapi TTL tetap dipakai. Model yang bergantung pada TTL kemungkinan besar gagal di jaringan dengan topologi lain.">
            <h3>Nilai MIN_TTL per kelas (persen aliran dalam kelas)</h3>
            <Tumpuk data={d.ttl} nama="Nilai MIN_TTL per kelas" />
            <h3>Subnet asal per kelas (tidak dipakai model)</h3>
            <Tumpuk data={d.subnet} nama="Subnet asal per kelas" />
          </Bagian>

          <Bagian judul={`SHAP global: ${d.shap_global.model}, bukan model demo`}
            kesimpulan="Untuk pasangan kesalahan terbesar, Exploits yang ditebak Fuzzers, paper mencatat L7_PROTO, port tujuan, dan TCP flags klien sebagai pendorong utama ke arah Fuzzers.">
            <p className="keterangan">Rata-rata besar kontribusi SHAP (tanpa arah), 10 fitur teratas.</p>
            <ShapGlobal data={d.shap_global} />
          </Bagian>
        </>
      )}
    </Halaman>
  );
}
