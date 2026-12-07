const MAKS_BYTE = 5 * 1024 * 1024;

async function minta(url, opsi) {
  let jawaban;
  try {
    jawaban = await fetch(url, opsi);
  } catch {
    throw new Error("Server tidak bisa dihubungi. Pastikan main.py masih berjalan.");
  }
  const isi = await jawaban.json().catch(() => null);
  if (!jawaban.ok || isi === null) throw new Error(isi?.detail ?? `Permintaan gagal (${jawaban.status}).`);
  return isi;
}

export const info = () => minta("/api/info");
export const hasil = () => minta("/api/hasil");
export const analisis = () => minta("/api/analisis");

export const sampel = (cara, kelas) => minta(`/api/sampel?${new URLSearchParams(kelas ? { cara, kelas } : { cara })}`);

export async function upload(berkas) {
  if (berkas.size > MAKS_BYTE) throw new Error("Ukuran file maksimal 5 MB.");
  const isian = new FormData();
  isian.append("berkas", berkas);
  return minta("/api/upload", { method: "POST", body: isian });
}

export const jelaskan = (fitur, label_asli, sidik) =>
  minta("/api/jelaskan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fitur, label_asli, sidik }),
  });
