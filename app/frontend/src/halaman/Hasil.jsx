import * as api from "../api.js";
import { angka, desimal } from "../format.js";
import Batang from "../komponen/Batang.jsx";
import Halaman, { Bagian } from "../komponen/Halaman.jsx";
import Matriks, { kalimatConfusion } from "../komponen/Matriks.jsx";
import Tabel from "../komponen/Tabel.jsx";

const f1 = (x) => desimal(x, 4);
const VERSI = [
  { kunci: "bawaan", nama: "Bawaan", warna: "var(--abu-batang)" },
  { kunci: "gridsearch", nama: "GridSearch", warna: "var(--biru)" },
  { kunci: "tpe", nama: "TPE", warna: "var(--oranye)" },
];

export default function Hasil() {
  return (
    <Halaman muat={api.hasil} judul="Hasil penelitian"
      sub="Metrik utama adalah macro-F1, rata-rata F1 sepuluh kelas dengan bobot sama.">
      {(d) => (
        <>
          <Bagian judul={`Model terbaik: ${d.terbaik.model} ${d.terbaik.versi}`}
            kesimpulan="Skornya tertinggi, tetapi menurut paper lima model hasil tuning lainnya (0,634 sampai 0,640) tidak berbeda signifikan darinya (p Holm ≥ 0,23). Model bawaan semuanya lebih rendah secara signifikan.">
            <dl className="angka-besar">
              <div className="utama">
                <dt>Macro-F1 uji</dt>
                <dd>{f1(d.terbaik.macro_f1)}</dd>
              </div>
              <div>
                <dt>Akurasi uji</dt>
                <dd>{desimal(d.terbaik.akurasi * 100, 2)}%</dd>
              </div>
              <div>
                <dt>False alarm rate</dt>
                <dd>{desimal(d.terbaik.far * 100, 3)}%</dd>
              </div>
            </dl>
          </Bagian>

          <Bagian judul="Perbandingan 11 metode (pengaturan bawaan)"
            kesimpulan="Tiga ensemble pohon, yaitu Random Forest, Extra Trees, dan XGBoost, teratas di data validasi. Kedua metode hybrid berada di tengah, dan GCN pada graf kemiripan fitur kalah dari kNN biasa.">
            <p className="keterangan">Klik judul kolom untuk mengurutkan.</p>
            <Tabel baris={d.metode} kunci={(b) => b.model} awal={{ kolom: 2, naik: false }}
              kolom={[
                { nama: "Metode", nilai: (b) => b.model },
                { nama: "Kelompok", nilai: (b) => b.kelompok },
                { nama: "Macro-F1 validasi", nilai: (b) => b.f1_validasi, tampil: (b) => f1(b.f1_validasi), angka: true },
                { nama: "Macro-F1 uji", nilai: (b) => b.f1_uji, tampil: (b) => f1(b.f1_uji), angka: true },
              ]} />
          </Bagian>

          <Bagian judul="Bawaan, GridSearch, dan TPE"
            kesimpulan="Versi tuning terbaik tiap model menaikkan macro-F1 uji sekitar 0,02 sampai 0,04, dan menurut paper kenaikannya signifikan. GridSearch dan TPE memberi hasil setara pada ruang pencarian empat dimensi dengan 24 percobaan.">
            <p className="keterangan">Grafik memakai skor data uji. Skala 0 sampai 0,7.</p>
            <div className="tiga-kolom">
              {d.tuning.map((t) => (
                <div key={t.model}>
                  <h3>{t.model}</h3>
                  <Batang maks={0.7} format={f1}
                    data={VERSI.map((v) => ({ label: v.nama, nilai: t[v.kunci].uji, warna: v.warna }))} />
                </div>
              ))}
            </div>
            <Tabel baris={d.tuning} kunci={(b) => b.model}
              kolom={[
                { nama: "Model", nilai: (b) => b.model },
                ...VERSI.flatMap((v) => [
                  { nama: `${v.nama} validasi`, nilai: (b) => b[v.kunci].validasi, tampil: (b) => f1(b[v.kunci].validasi), angka: true },
                  { nama: `${v.nama} uji`, nilai: (b) => b[v.kunci].uji, tampil: (b) => f1(b[v.kunci].uji), angka: true },
                ]),
              ]} />
          </Bagian>

          <Bagian judul="GridSearch dengan dan tanpa cross-validation"
            kesimpulan="Cross-validation tidak memperbaiki skor uji secara signifikan, padahal sekitar 5 sampai 6 kali lebih lama. Menurut paper, satu set validasi berisi 210.765 baris sudah cukup stabil untuk memilih konfigurasi.">
            <Tabel baris={d.cv} kunci={(b) => b.model}
              kolom={[
                { nama: "Model", nilai: (b) => b.model },
                { nama: "Konfigurasi terpilih", nilai: (b) => (b.sama ? "Sama" : "Berbeda") },
                { nama: "Macro-F1 uji tanpa CV", nilai: (b) => b.uji_tanpa_cv, tampil: (b) => f1(b.uji_tanpa_cv), angka: true },
                { nama: "Macro-F1 uji CV", nilai: (b) => b.uji_cv, tampil: (b) => f1(b.uji_cv), angka: true },
                { nama: "Menit tanpa CV", nilai: (b) => b.menit_tanpa_cv, tampil: (b) => angka(Math.round(b.menit_tanpa_cv)), angka: true },
                { nama: "Menit CV", nilai: (b) => b.menit_cv, tampil: (b) => angka(Math.round(b.menit_cv)), angka: true },
                { nama: "p (Holm)", nilai: (b) => b.p_holm, tampil: (b) => (b.p_holm === null ? "– (konfigurasi sama)" : desimal(b.p_holm, 2)), angka: true },
              ]} />
          </Bagian>

          <Bagian judul={`Confusion matrix ${d.confusion.model} di data uji`}
            kesimpulan="Sekitar 35% Backdoor ditebak Fuzzers dan 35% lagi ditebak Exploits, 39% DoS ditebak Exploits, dan 56% Analysis ditebak Exploits. Kesalahan hampir seluruhnya antar jenis serangan; di matriks ini tidak ada serangan yang lolos sebagai Benign.">
            <p className="keterangan">Baris: label asli. Kolom: tebakan model.</p>
            <Matriks kelas={d.confusion.kelas} matriks={d.confusion.matriks} perBaris
              judul={`Confusion matrix ${d.confusion.model}`} kalimat={kalimatConfusion} />
          </Bagian>
        </>
      )}
    </Halaman>
  );
}
