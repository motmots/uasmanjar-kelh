import { useEffect, useState } from "react";

// Kerangka halaman laporan: judul, lalu isi setelah data selesai dimuat.
export default function Halaman({ judul, sub, muat, children }) {
  const [keadaan, setKeadaan] = useState({ data: null, galat: null });

  useEffect(() => {
    let masih = true;
    muat().then(
      (data) => masih && setKeadaan({ data, galat: null }),
      (e) => masih && setKeadaan({ data: null, galat: e.message }),
    );
    return () => {
      masih = false;
    };
  }, [muat]);

  return (
    <div className="isi laporan">
      <h1>{judul}</h1>
      <p className="keterangan">{sub}</p>
      {keadaan.galat && <p className="catatan catatan-merah" role="alert">{keadaan.galat}</p>}
      {!keadaan.data && !keadaan.galat && <p className="keterangan">Memuat data…</p>}
      {keadaan.data && children(keadaan.data)}
    </div>
  );
}

export function Bagian({ judul, kesimpulan, children }) {
  return (
    <section className="kartu">
      <h2>{judul}</h2>
      {kesimpulan && <p className="kesimpulan">{kesimpulan}</p>}
      {children}
    </section>
  );
}
