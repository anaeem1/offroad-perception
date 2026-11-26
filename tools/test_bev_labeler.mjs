// Tests the DOM-free core of tools/bev_labeler.html (between "core:begin" and "core:end").
//   node tools/test_bev_labeler.mjs                                   unit tests on synthetic grids
//   node tools/test_bev_labeler.mjs <bundle> <labels_gt> <effort> <out_labels>
// The second form also checks the tool's prefill against pipeline/bev_label_export.py (--effort-out numbers) and
// writes <out_labels>: what the tool saves for a labeller who accepts the 1.0 m prefill on every scan, for
// `python -m pipeline.bev_labels compare` (browser-side encoding read back by Python).
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";

const html = readFileSync(new URL("./bev_labeler.html", import.meta.url), "utf8");
const core = html.split("// core:begin")[1].split("// core:end")[0];
const T = new Function(core + `; return { UNOBSERVED, OVERHEAD, LABEL, b64ToBytes, bytesToB64, decodeLayer, prefillFrom,
  diskCells, lineCells, rectCells, floodCells, applyCells, undoRecord, countChanged, cellToMetres };`)();

// ---- unit tests ----
const n = 10;
assert.deepEqual([...T.b64ToBytes(T.bytesToB64(new Uint8Array([0, 1, 254, 255])))], [0, 1, 254, 255]);
const i16 = new Int16Array([-32768, 0, 300, 1001]);
assert.deepEqual([...T.decodeLayer(Buffer.from(i16.buffer).toString("base64"), "i2")], [...i16]);
assert.deepEqual([...T.prefillFrom(i16, 0.3)], [0, 1, 1, 2]);  // strictly above the threshold
assert.deepEqual([...T.prefillFrom(i16, null)], [0, 1, 1, 1]);
assert.deepEqual([...T.prefillFrom(new Int16Array([T.OVERHEAD]), 2.0)], [2]);  // canopy-only cells: lethal
assert.equal(T.diskCells(n, 5, 5, 0).length, 1);
assert.equal(T.diskCells(n, 0, 0, 1).length, 4);  // radius 1 is the full 3x3, clipped at the corner to 2x2
assert.deepEqual(T.lineCells(0, 0, 0, 3), [[0, 0], [0, 1], [0, 2], [0, 3]]);
assert.equal(T.rectCells(n, 8, 8, 20, 20).length, 4);
const lab = new Uint8Array(n * n).fill(1);
for (let r = 0; r < n; r++) lab[r * n + 4] = 2;  // a lethal wall in column 4 splits the grid
assert.equal(T.floodCells(lab, n, 0, null).length, 40);
assert.equal(T.floodCells(lab, n, 4, null).length, 10);
const mask = new Uint8Array(n * n).fill(1); mask[1] = 0;
assert.equal(T.floodCells(lab, n, 0, mask).length, 39);
const before = lab.slice(), rec = T.applyCells(lab, T.rectCells(n, 0, 0, 2, 2), 3, mask);
assert.equal(rec.idx.length, 8);
assert.equal(T.countChanged(lab, before), 8);
T.undoRecord(lab, rec);
assert.equal(T.countChanged(lab, before), 0);
const g = { extent_m: 40, resolution_m: 0.2 };
assert.deepEqual(T.cellToMetres(g, 0, 0), { x: 19.9, y: 19.9 });  // top-left = front-left corner
const m = T.cellToMetres(g, 199, 199);
assert.ok(Math.abs(m.x + 19.9) < 1e-9 && Math.abs(m.y + 19.9) < 1e-9);
console.log("unit tests: ok");

// ---- against the Python exporter ----
const [bundlePath, gtPath, effortPath, outPath] = process.argv.slice(2);
if (bundlePath) {
  const bundle = JSON.parse(readFileSync(bundlePath, "utf8"));
  const gt = JSON.parse(readFileSync(gtPath, "utf8")).scans;
  const effort = JSON.parse(readFileSync(effortPath, "utf8")).by_prefill;
  const median = (v) => { const s = [...v].sort((a, b) => a - b), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
  const out = { format: "bev-labels/1", bundle: bundle.id, labeller: "test: accepts the 1.0 m prefill", scans: {} };
  for (const [key, thr] of [["0.3 m", 0.3], ["1.0 m", 1.0], ["none", null]]) {
    const cells = [], missed = [], extra = [];
    for (const s of bundle.scans) {
      const h = T.decodeLayer(s.layers.height_mm, "i2"), pre = T.prefillFrom(h, thr), ref = T.decodeLayer(gt[s.id].labels, "u1");
      let c = 0, mi = 0, ex = 0;
      for (let i = 0; i < h.length; i++) {
        if (h[i] === T.UNOBSERVED) continue;
        const a = pre[i] === T.LABEL.lethal, b = ref[i] === T.LABEL.lethal;
        if (a !== b) c++;
        if (b && !a) mi++;
        if (a && !b) ex++;
      }
      cells.push(c); missed.push(mi); extra.push(ex);
      if (thr === 1.0) out.scans[s.id] = { labels: T.bytesToB64(pre), reviewed: true, seconds: 0, prefill_threshold_m: 1.0, changed_cells: 0 };
    }
    assert.equal(median(cells), effort[key].cells_per_scan_median, key + " cells");
    assert.equal(median(missed), effort[key].gt_lethal_missed_per_scan_median, key + " missed");
    assert.equal(median(extra), effort[key].extra_lethal_per_scan_median, key + " extra");
  }
  writeFileSync(outPath, JSON.stringify(out));
  console.log(`prefill matches the Python exporter on ${bundle.scans.length} scans; wrote ${outPath}`);
}
