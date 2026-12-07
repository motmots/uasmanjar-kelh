import assert from "node:assert/strict";
import test from "node:test";

import { angka, desimal, persen } from "../src/format.js";
import { hanyaTerakhir } from "../src/terakhir.js";

test("desimal memakai koma", () => {
  assert.equal(desimal(0.63664, 4), "0,6366");
  assert.equal(desimal(-1.25, 1), "-1,3");
});

test("persen dengan satu angka di belakang koma", () => {
  assert.equal(persen(0.9312), "93,1%");
});

test("angka kecil tapi bukan nol tidak ditampilkan sebagai 0,0%", () => {
  assert.equal(persen(0.00001), "<0,1%");
  assert.equal(persen(0), "0,0%");
});

test("nilai kosong tampil sebagai tanda strip", () => {
  assert.equal(desimal(null, 2), "–");
  assert.equal(persen(undefined), "–");
  assert.equal(angka(null), "–");
});

test("nilai fitur: ribuan pakai titik, desimal pakai koma", () => {
  assert.equal(angka(1234567), "1.234.567");
  assert.equal(angka(2.5), "2,5");
});

test("hanya jawaban permintaan terakhir yang dipakai", async () => {
  const jalankan = hanyaTerakhir();
  const dipakai = [];
  let selesaikanLama;
  const lama = jalankan(() => new Promise((r) => (selesaikanLama = r)), (v, e) => dipakai.push(v ?? e));
  const baru = jalankan(async () => "baru", (v, e) => dipakai.push(v ?? e));
  await baru;
  selesaikanLama("lama");
  await lama;
  assert.deepEqual(dipakai, ["baru"]);
});

test("setelah dibatalkan, jawaban yang masih ditunggu diabaikan", async () => {
  const jalankan = hanyaTerakhir();
  const dipakai = [];
  let selesaikan;
  const lama = jalankan(() => new Promise((r) => (selesaikan = r)), (v) => dipakai.push(v));
  jalankan.batalkan();
  selesaikan("lama");
  await lama;
  assert.deepEqual(dipakai, []);
});

test("error permintaan lama juga diabaikan, error terakhir diteruskan", async () => {
  const jalankan = hanyaTerakhir();
  const dipakai = [];
  let gagalkanLama;
  const lama = jalankan(() => new Promise((_, r) => (gagalkanLama = r)), (v, e) => dipakai.push(e?.message ?? v));
  await jalankan(async () => {
    throw new Error("baru gagal");
  }, (v, e) => dipakai.push(e?.message ?? v));
  gagalkanLama(new Error("lama gagal"));
  await lama;
  assert.deepEqual(dipakai, ["baru gagal"]);
});
