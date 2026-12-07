import assert from "node:assert/strict";
import test from "node:test";

import { urutkan } from "../src/urutkan.js";

const baris = [{ m: "b", x: 2 }, { m: "a", x: 10 }, { m: "c", x: null }];
const nama = (b) => b.map((r) => r.m).join("");

test("angka diurutkan sebagai angka, bukan teks", () => {
  assert.equal(nama(urutkan(baris, (r) => r.x, true)), "bac");
  assert.equal(nama(urutkan(baris, (r) => r.x, false)), "abc");
});

test("teks diurutkan menurut abjad", () => {
  assert.equal(nama(urutkan(baris, (r) => r.m, true)), "abc");
});

test("daftar asli tidak berubah", () => {
  urutkan(baris, (r) => r.m, true);
  assert.equal(nama(baris), "bac");
});
