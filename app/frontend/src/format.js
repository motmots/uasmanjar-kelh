const kosong = (x) => x === null || x === undefined;

export const desimal = (x, n = 4) => (kosong(x) ? "–" : x.toFixed(n).replace(".", ","));

export const persen = (x) => {
  if (kosong(x)) return "–";
  if (x > 0 && x < 0.001) return "<0,1%";
  return `${desimal(x * 100, 1)}%`;
};

export const angka = (x) => (kosong(x) ? "–" : x.toLocaleString("id-ID", { maximumFractionDigits: 4 }));
