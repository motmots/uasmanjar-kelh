// Hanya jawaban dari permintaan paling baru yang dipakai; yang lebih lama diabaikan.
export function hanyaTerakhir() {
  let nomor = 0;
  const jalankan = async (minta, pakai) => {
    const ini = ++nomor;
    let jawaban;
    try {
      jawaban = await minta();
    } catch (galat) {
      if (ini === nomor) pakai(null, galat);
      return;
    }
    if (ini === nomor) pakai(jawaban, null);
  };
  jalankan.batalkan = () => {
    nomor += 1;
  };
  return jalankan;
}
