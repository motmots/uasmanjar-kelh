// Grafik batang mendatar. Kalau ada nilai negatif, sumbu nol diletakkan di tengah.
export default function Batang({ data, format, maks }) {
  const batas = maks ?? (Math.max(...data.map((d) => Math.abs(d.nilai))) || 1);
  const duaArah = data.some((d) => d.nilai < 0);
  return (
    <ul className={duaArah ? "batang batang-dua-arah" : "batang"}>
      {data.map((d) => {
        const lebar = (Math.min(Math.abs(d.nilai) / batas, 1) * (duaArah ? 50 : 100)).toFixed(2);
        const posisi = duaArah ? (d.nilai < 0 ? { right: "50%" } : { left: "50%" }) : { left: 0 };
        return (
          <li key={d.label} title={`${d.label}: ${format(d.nilai)}`}>
            <span className="batang-label">
              {d.label}
              {d.catatan && <small>{d.catatan}</small>}
            </span>
            <span className="batang-jalur">
              <span
                className={d.nilai < 0 ? "batang-isi ke-kiri" : "batang-isi"}
                style={{ ...posisi, width: `${lebar}%`, background: d.warna }}
              />
            </span>
            <span className="batang-nilai">{format(d.nilai)}</span>
          </li>
        );
      })}
    </ul>
  );
}
