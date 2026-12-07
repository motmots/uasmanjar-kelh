import { useState } from "react";

import { angka, persen } from "../format.js";

// perBaris: warna dan isi sel berupa persen terhadap jumlah baris; kalau tidak, berupa jumlah.
export default function Matriks({ kelas, matriks, perBaris, judul, kalimat }) {
  const [sorot, setSorot] = useState(null);
  const total = matriks.map((b) => b.reduce((a, x) => a + x, 0));
  const maks = Math.max(...matriks.flat()) || 1;

  return (
    <>
      <div className="matriks-gulir">
        <table className="matriks" aria-label={judul} onMouseLeave={() => setSorot(null)}>
          <thead>
            <tr>
              <td />
              {kelas.map((k) => (
                <th key={k} scope="col">
                  <span>{k}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matriks.map((baris, i) => (
              <tr key={kelas[i]}>
                <th scope="row">{kelas[i]}</th>
                {baris.map((x, j) => {
                  const porsi = perBaris ? x / (total[i] || 1) : x / maks;
                  const pilih = () => setSorot([i, j]);
                  return (
                    <td key={kelas[j]} tabIndex={0} onMouseEnter={pilih} onFocus={pilih}
                      aria-label={kalimat(kelas[i], kelas[j], x, total[i])}
                      style={{
                        background: `rgba(22, 104, 227, ${x ? 0.08 + 0.92 * porsi : 0})`,
                        color: porsi > 0.45 ? "#ffffff" : "var(--tinta)",
                      }}>
                      {x === 0 ? "" : perBaris ? (porsi < 0.01 ? "<1" : Math.round(porsi * 100)) : angka(x)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="matriks-baca" aria-live="polite">
        {sorot
          ? kalimat(kelas[sorot[0]], kelas[sorot[1]], matriks[sorot[0]][sorot[1]], total[sorot[0]])
          : perBaris
            ? "Angka di sel adalah persen dari baris. Sorot atau fokuskan satu sel untuk jumlahnya."
            : "Sorot atau fokuskan satu sel untuk keterangannya."}
      </p>
    </>
  );
}

export const kalimatConfusion = (asli, tebak, x, total) =>
  `${asli} ditebak ${tebak}: ${angka(x)} dari ${angka(total)} baris (${persen(x / (total || 1))}).`;
