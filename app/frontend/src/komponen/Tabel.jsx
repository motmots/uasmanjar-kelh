import { useState } from "react";

import { urutkan } from "../urutkan.js";

// kolom: [{ nama, nilai(baris), tampil?(baris), angka? }]
export default function Tabel({ kolom, baris, kunci, awal, sorot }) {
  const [urut, setUrut] = useState(awal ?? null);
  const tampil = urut ? urutkan(baris, kolom[urut.kolom].nilai, urut.naik) : baris;
  const ganti = (i) =>
    setUrut((u) => ({ kolom: i, naik: u?.kolom === i ? !u.naik : !kolom[i].angka }));

  return (
    <div className="gulir">
      <table>
        <thead>
          <tr>
            {kolom.map((k, i) => (
              <th key={k.nama} className={k.angka ? "kanan" : undefined}
                aria-sort={urut?.kolom === i ? (urut.naik ? "ascending" : "descending") : undefined}>
                <button type="button" className="judul-kolom" onClick={() => ganti(i)}>
                  {k.nama}
                  <span aria-hidden="true">{urut?.kolom === i ? (urut.naik ? " ↑" : " ↓") : ""}</span>
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {tampil.map((b) => (
            <tr key={kunci(b)} className={sorot?.(b) ? "terpilih" : undefined}>
              {kolom.map((k) => (
                <td key={k.nama} className={k.angka ? "kanan" : undefined}>
                  {k.tampil ? k.tampil(b) : k.nilai(b)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
