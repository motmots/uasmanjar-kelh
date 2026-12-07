// Salinan terurut; sel kosong selalu di bawah.
export function urutkan(baris, nilai, naik) {
  return [...baris].sort((a, b) => {
    const x = nilai(a);
    const y = nilai(b);
    if (x === null || y === null) return (x === null) - (y === null);
    const selisih = typeof x === "string" ? x.localeCompare(y, "id") : x - y;
    return naik ? selisih : -selisih;
  });
}
