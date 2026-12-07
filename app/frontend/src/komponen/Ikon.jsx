const BENTUK = {
  kelas: "M4 4h7v7H4z M13 4h7v7h-7z M4 13h7v7H4z M13 13h7v7h-7z",
  acak: "M16 3h5v5 M4 20 21 3 M21 16v5h-5 M15 15l6 6 M4 4l5 5",
  salah: "M12 3 2 20h20L12 3z M12 10v4 M12 17h.01",
  upload: "M12 16V4 M7 9l5-5 5 5 M4 16v4h16v-4",
  demo: "M6 4l14 8-14 8z",
  hasil: "M3 4h18v16H3z M3 10h18 M9 4v16",
  analisis: "M4 20V10 M10 20V4 M16 20v-7 M2 20h20",
};

export default function Ikon({ nama }) {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.7"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={BENTUK[nama]} />
    </svg>
  );
}
