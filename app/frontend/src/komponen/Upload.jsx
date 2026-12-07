import { angka, persen } from "../format.js";
import { Tanda } from "./HasilPrediksi.jsx";

export default function Upload({ info, unggahan, terpilih, onBerkas, onPilih }) {
  return (
    <div className="unggah">
      <label className="unggah-kotak">
        <span>
          <strong>Pilih file CSV</strong> berisi {info.fitur.length} kolom fitur. Kolom <code>Attack</code> boleh ada,
          kolom lain diabaikan. Maksimal 5 MB dan 1.000 baris.
        </span>
        <input
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => {
            const berkas = e.target.files[0];
            e.target.value = "";
            if (berkas) onBerkas(berkas);
          }}
        />
      </label>

      {unggahan && (
        <>
          {unggahan.peringatan.map((p) => (
            <p key={p} className="catatan catatan-kuning">
              {p}
            </p>
          ))}
          <p className="keterangan">
            {unggahan.nama}: {angka(unggahan.baris.length)} baris. Klik satu baris untuk melihat penjelasannya.
          </p>
          <div className="gulir">
            <table>
              <thead>
                <tr>
                  <th>Baris</th>
                  <th>Prediksi</th>
                  <th className="kanan">Probabilitas</th>
                  <th>Label asli</th>
                  <th>Tanda</th>
                </tr>
              </thead>
              <tbody>
                {unggahan.baris.map((b) => (
                  <tr key={b.no} className={terpilih === b.no ? "terpilih" : undefined} onClick={() => onPilih(b)}>
                    <td>
                      <button type="button" className="tautan" aria-label={`Jelaskan baris ${b.no}`}>
                        {angka(b.no)}
                      </button>
                    </td>
                    <td>{b.prediksi}</td>
                    <td className="kanan">{persen(b.p)}</td>
                    <td>{b.label_asli ?? "–"}</td>
                    <td>
                      <Tanda benar={b.benar} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
