import { useEffect, useState } from "react";

import Analisis from "./halaman/Analisis.jsx";
import Demo from "./halaman/Demo.jsx";
import Hasil from "./halaman/Hasil.jsx";

const HALAMAN = [
  { id: "demo", nama: "Demo", isi: Demo },
  { id: "hasil", nama: "Hasil penelitian", isi: Hasil },
  { id: "analisis", nama: "Analisis model", isi: Analisis },
];

const halamanDariAlamat = () => HALAMAN.find((h) => `#${h.id}` === window.location.hash) ?? HALAMAN[0];

export default function App() {
  const [halaman, setHalaman] = useState(halamanDariAlamat);

  useEffect(() => {
    const ganti = () => {
      setHalaman(halamanDariAlamat());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", ganti);
    return () => window.removeEventListener("hashchange", ganti);
  }, []);

  const Isi = halaman.isi;
  return (
    <>
      <header className="atas">
        <a className="merek" href="#demo">
          <span className="merek-titik" aria-hidden="true" />
          IDS Kelompok H
        </a>
        <nav aria-label="Halaman">
          {HALAMAN.map((h) => (
            <a key={h.id} href={`#${h.id}`} aria-current={h.id === halaman.id ? "page" : undefined}>
              {h.nama}
            </a>
          ))}
        </nav>
        {/* Di halaman demo alamatnya tidak berubah, jadi panelnya digulirkan sendiri. */}
        <a className="tombol tombol-utama" href="#demo" onClick={() => document.querySelector(".panel")?.scrollIntoView()}>
          Coba demo
        </a>
      </header>
      <main>
        <Isi />
      </main>
    </>
  );
}
