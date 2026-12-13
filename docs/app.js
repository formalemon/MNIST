import { loadWeights, run } from "./nn.js";
import { makePad, mnistImage, drawGrey, stampIn } from "./pad.js";

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const CNN = [
  { conv: "c1" }, { relu: 1, keep: "c1" },
  { conv: "c2" }, { relu: 1 }, { pool: 1 },
  { conv: "c3" }, { relu: 1, keep: "c3" }, { pool: 1 },
  { dense: "fc" }, { relu: 1 }, { dense: "out" },
];
const MLP = [{ dense: "fc1" }, { relu: 1 }, { dense: "fc2" }, { relu: 1 }, { dense: "out" }];

// Tooltip ---------------------------------------------------------------
const tip = $("tip");
function showTip(e, html) {
  tip.innerHTML = html;
  tip.classList.add("on");
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  const y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => tip.classList.remove("on");

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

// The live pad ----------------------------------------------------------
const bars = $("bars");
const rows = [];
for (let d = 0; d < 10; d++) {
  const r = document.createElement("div");
  r.className = "bar-row";
  r.innerHTML = '<span class="d">' + d + '</span><span class="tracks"><span class="track s1"><i></i></span><span class="track s2"><i></i></span></span>';
  bars.appendChild(r);
  rows.push(r);
}

function mapCanvases(holder, n, size) {
  return Array.from({ length: n }, () => {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    holder.appendChild(c);
    return c;
  });
}
const maps1 = mapCanvases($("maps1"), 16, 28);
const maps3 = mapCanvases($("maps3"), 64, 14);

function hexRgb(h) {
  const n = parseInt(h.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function showMaps(canvases, kept) {
  const rose = hexRgb(css("--rose") || "#ffb3d9");
  const plane = kept.h * kept.w;
  for (let c = 0; c < canvases.length; c++) {
    const a = kept.data.subarray(c * plane, (c + 1) * plane);
    let m = 0;
    for (const v of a) m = Math.max(m, v);
    drawGrey(canvases[c], Array.from(a, (v) => (m > 0 ? v / m : 0)), kept.w, kept.h, rose);
  }
}

async function main() {
  const res = await (await fetch("model/results.json")).json();
  const [wc, wm] = await Promise.all([
    loadWeights("model/cnn.bin", res.models.cnn.layers),
    loadWeights("model/mlp.bin", res.models.mlp.layers),
  ]);

  const input28 = $("input28");
  const pad = makePad($("pad"), {
    lineWidth: 0.055,
    onChange(strokes) {
      const empty = !strokes.length;
      $("hint").textContent = empty ? "Draw one digit, big, in the middle." : "Not what you meant? Clear it and try again.";
      const img = empty ? new Float32Array(784) : mnistImage(strokes);
      drawGrey(input28, img);
      const a = run(CNN, wc, img), b = run(MLP, wm, img);
      showMaps(maps1, a.kept.c1);
      showMaps(maps3, a.kept.c3);
      const ga = a.probs.indexOf(Math.max(...a.probs)), gb = b.probs.indexOf(Math.max(...b.probs));
      $("cnn-guess").textContent = empty ? "?" : ga;
      $("mlp-guess").textContent = empty ? "?" : gb;
      $("cnn-conf").textContent = empty ? " " : pct(a.probs[ga], 0) + " sure";
      $("mlp-conf").textContent = empty ? " " : pct(b.probs[gb], 0) + " sure";
      rows.forEach((r, d) => {
        const [i1, i2] = r.querySelectorAll("i");
        i1.style.width = empty ? 0 : pct(a.probs[d], 2);
        i2.style.width = empty ? 0 : pct(b.probs[d], 2);
        r.classList.toggle("top", !empty && d === ga);
        r.title = "CNN " + pct(a.probs[d]) + " · MLP " + pct(b.probs[d]);
      });
    },
  });
  $("clear").addEventListener("click", () => pad.clear());
  addEventListener("keydown", (e) => { if (e.key === "Escape" || e.key === "Delete") pad.clear(); });

  // Start with a 7 drawn on the pad, so the page shows something at once.
  pad.set([[[0.3, 0.27], [0.68, 0.26], [0.62, 0.4], [0.52, 0.58], [0.45, 0.76]], [[0.42, 0.5], [0.64, 0.5]]]);

  tiles(res);
  accChart(res);
  curveChart(res);
  confusion(res);
  await Promise.all([messyStrip(), mistakes(res), embedding(res)]);
  stampIn();
}

// Results ---------------------------------------------------------------
function tiles(res) {
  const { cnn, mlp } = res.models;
  const t = [
    [pct(cnn.test_acc, 2), "CNN on the tidy MNIST test set", "s1"],
    [pct(cnn.messy_acc, 1), "CNN on the messy test set", "s1"],
    [pct(mlp.test_acc, 2), "2023 MLP on the tidy set", "s2"],
    [pct(mlp.messy_acc, 1), "2023 MLP on the messy set", "s2"],
  ];
  $("tiles").innerHTML = t.map(([n, l, s]) =>
    '<div class="card small stamp stat"><span class="num">' + n + '</span><span class="label"><span class="dot" style="background:var(--' + s + ')"></span>' + l + "</span></div>").join("");
}

function accChart(res) {
  const W = 520, H = 190, L = 92, R = 60, rowH = 34;
  const svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": "Accuracy on tidy and messy test digits, CNN against MLP" });
  const groups = [["Tidy test set", "test_acc"], ["Messy test set", "messy_acc"]];
  const x = (v) => L + v * (W - L - R);
  const g = el("g", { class: "grid" }, svg);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: x(v), x2: x(v), y1: 6, y2: H - 22 }, g);
    const t = el("text", { x: x(v), y: H - 4, "text-anchor": "middle" }, svg);
    t.textContent = v * 100 + "%";
  }
  groups.forEach(([name, key], gi) => {
    const y0 = 12 + gi * (rowH * 2 + 14);
    const lab = el("text", { x: 0, y: y0 + rowH - 6, class: "label-strong" }, svg);
    lab.textContent = name;
    [["cnn", "--s1", "CNN · 2026"], ["mlp", "--s2", "MLP · 2023"]].forEach(([m, col, mname], mi) => {
      const v = res.models[m][key];
      const y = y0 + mi * (rowH - 4);
      const bar = el("path", { d: roundBar(x(0), y, x(v) - x(0), rowH - 12), fill: "var(" + col + ")" }, svg);
      const val = el("text", { x: x(v) + 6, y: y + rowH - 18, class: "label-strong" }, svg);
      val.textContent = pct(v, 1);
      const hit = el("rect", { x: x(0), y: y - 2, width: W - L, height: rowH - 8, fill: "transparent" }, svg);
      hit.addEventListener("pointermove", (e) => showTip(e, "<b>" + pct(v, 2) + "</b><br>" + mname + ", " + name.toLowerCase()));
      hit.addEventListener("pointerleave", hideTip);
    });
  });
  $("chart-acc").appendChild(svg);
}

function roundBar(x, y, w, h, r = 4) {
  r = Math.min(r, w, h / 2);
  return "M" + x + "," + y + "h" + (w - r) + "a" + r + "," + r + " 0 0 1 " + r + "," + r + "v" + (h - 2 * r) + "a" + r + "," + r + " 0 0 1 -" + r + "," + r + "h-" + (w - r) + "z";
}

function curveChart(res) {
  const W = 520, H = 230, L = 46, R = 92, T = 10, B = 28;
  const svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": "Validation accuracy per epoch" });
  const series = [["cnn", "--s1", "CNN"], ["mlp", "--s2", "MLP"]];
  const all = series.flatMap(([m]) => res.models[m].history.map((h) => h.val_acc));
  const lo = Math.floor(Math.min(...all) * 100) / 100, hi = 1;
  const maxE = Math.max(...series.map(([m]) => res.models[m].history.length));
  const x = (e) => L + ((e - 1) / (maxE - 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const g = el("g", { class: "grid" }, svg);
  const step = (hi - lo) > 0.05 ? 0.02 : 0.01;
  for (let v = lo; v <= hi + 1e-9; v += step) {
    el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, g);
    el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = Math.round(v * 100) + "%";
  }
  for (let e = 1; e <= maxE; e++) {
    if (e === 1 || e % 2 === 0) el("text", { x: x(e), y: H - 6, "text-anchor": "middle" }, svg).textContent = e;
  }
  for (const [m, col, name] of series) {
    const h = res.models[m].history;
    el("path", { d: h.map((p, i) => (i ? "L" : "M") + x(p.epoch) + "," + y(p.val_acc)).join(""), fill: "none", stroke: "var(" + col + ")", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    const last = h[h.length - 1];
    el("text", { x: x(last.epoch) + 8, y: y(last.val_acc) + (m === "cnn" ? -2 : 12), class: "label-strong" }, svg).textContent = name + " " + pct(last.val_acc, 1);
  }
  const cross = el("line", { y1: T, y2: H - B, stroke: "var(--muted)", "stroke-width": 1, opacity: 0 }, svg);
  const dots = series.map(([, col]) => el("circle", { r: 5, fill: "var(" + col + ")", stroke: "var(--surface)", "stroke-width": 2, opacity: 0 }, svg));
  const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
  hit.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    const e = Math.max(1, Math.min(maxE, Math.round(1 + ((px - L) / (W - L - R)) * (maxE - 1))));
    cross.setAttribute("x1", x(e)); cross.setAttribute("x2", x(e)); cross.setAttribute("opacity", 1);
    let html = "<b>Epoch " + e + "</b>";
    series.forEach(([m, , name], i) => {
      const p = res.models[m].history[e - 1];
      if (p) { dots[i].setAttribute("cx", x(e)); dots[i].setAttribute("cy", y(p.val_acc)); dots[i].setAttribute("opacity", 1); html += "<br>" + name + ": " + pct(p.val_acc, 2) + " (loss " + p.loss.toFixed(3) + ")"; }
      else dots[i].setAttribute("opacity", 0);
    });
    showTip(ev, html);
  });
  hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); });
  $("chart-curve").appendChild(svg);
}

function confusion(res) {
  const cm = res.models.cnn.confusion;
  const W = 440, L = 34, T = 34, cell = (W - L) / 10;
  const svg = el("svg", { viewBox: "0 0 " + W + " " + (T + cell * 10 + 4), class: "chart", role: "img", "aria-label": "Confusion matrix of the CNN on the MNIST test set" });
  let max = 0;
  cm.forEach((r, i) => r.forEach((v, j) => { if (i !== j) max = Math.max(max, v); }));
  el("text", { x: L + cell * 5, y: 12, "text-anchor": "middle" }, svg).textContent = "what the CNN said →";
  for (let i = 0; i < 10; i++) {
    el("text", { x: L + cell * i + cell / 2, y: T - 6, "text-anchor": "middle", class: "label-strong" }, svg).textContent = i;
    el("text", { x: L - 10, y: T + cell * i + cell / 2 + 5, "text-anchor": "end", class: "label-strong" }, svg).textContent = i;
    for (let j = 0; j < 10; j++) {
      const v = cm[i][j];
      const diag = i === j;
      const t = diag ? 0 : v / max;
      const r = el("rect", { x: L + cell * j + 1, y: T + cell * i + 1, width: cell - 2, height: cell - 2,
        fill: diag ? "var(--hl-med)" : v ? "var(--s1)" : "var(--hl-low)", "fill-opacity": diag ? 1 : v ? 0.18 + 0.82 * t : 1 }, svg);
      if (diag || v >= Math.max(3, max * 0.25)) {
        el("text", { x: L + cell * j + cell / 2, y: T + cell * i + cell / 2 + 5, "text-anchor": "middle", class: diag ? "" : "label-strong", "pointer-events": "none" }, svg).textContent = v;
      }
      r.addEventListener("pointermove", (e) => showTip(e, diag ? "<b>" + v + "</b> of " + cm[i].reduce((a, b) => a + b, 0) + " " + i + "s read right" : "<b>" + v + "</b> " + i + (v === 1 ? " was" : "s were") + " read as " + j));
      r.addEventListener("pointerleave", hideTip);
    }
  }
  $("chart-cm").appendChild(svg);
  const tbl = document.createElement("details");
  tbl.className = "table";
  tbl.innerHTML = "<summary>As a table</summary><table><tr><th>true \\ said</th>" + cm.map((_, j) => "<th>" + j + "</th>").join("") + "</tr>" +
    cm.map((r, i) => "<tr><th>" + i + "</th>" + r.map((v) => "<td>" + v + "</td>").join("") + "</tr>").join("") + "</table>";
  $("chart-cm").appendChild(tbl);
}

async function bytes(url) { return new Uint8Array(await (await fetch(url)).arrayBuffer()); }

async function messyStrip() {
  const b = await bytes("model/messy.bin");
  const c = $("messy"), ctx = c.getContext("2d");
  const img = ctx.createImageData(448, 56);
  for (let k = 0; k < 32; k++) {
    const ox = (k % 16) * 28, oy = Math.floor(k / 16) * 28;
    for (let i = 0; i < 784; i++) {
      const p = ((oy + ((i / 28) | 0)) * 448 + ox + (i % 28)) * 4, v = b[k * 784 + i];
      img.data[p] = img.data[p + 1] = img.data[p + 2] = v; img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

async function mistakes(res) {
  const b = await bytes("model/mistakes.bin");
  const holder = $("mistakes");
  res.mistakes.forEach((m, k) => {
    const f = document.createElement("figure");
    const c = document.createElement("canvas");
    c.width = c.height = 28;
    drawGrey(c, Array.from(b.subarray(k * 784, (k + 1) * 784), (v) => v / 255));
    f.appendChild(c);
    const cap = document.createElement("figcaption");
    cap.innerHTML = "a <b>" + m.label + "</b>, read as <b>" + m.pred + "</b>";
    f.appendChild(cap);
    f.title = "The CNN was " + pct(m.p, 0) + " sure it was a " + m.pred + "; its second guess was " + m.second + ".";
    holder.appendChild(f);
  });
}

async function embedding(res) {
  const pts = res.embedding;
  const W = 440, H = 400, P = 14;
  const svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart", role: "img", "aria-label": "Two-dimensional map of how the CNN represents 2,000 test digits" });
  const g = el("g", {}, svg);
  const nodes = pts.map(([x, y, d]) => {
    const t = el("text", { x: P + x * (W - 2 * P), y: P + (1 - y) * (H - 2 * P), "text-anchor": "middle", "dominant-baseline": "middle", "data-d": d,
      style: "font: 850 12px Archivo, sans-serif; font-stretch: 62%; fill: var(--subtle); opacity: .55; transition: opacity 120ms, fill 120ms" }, g);
    t.textContent = d;
    return t;
  });
  let lit = -1;
  const light = (d) => {
    if (d === lit) return;
    lit = d;
    for (const n of nodes) {
      const on = +n.dataset.d === d;
      n.style.opacity = d < 0 ? 0.55 : on ? 1 : 0.12;
      n.style.fill = on ? "var(--s1)" : "var(--subtle)";
    }
  };
  svg.addEventListener("pointermove", (e) => {
    const d = e.target.dataset && e.target.dataset.d;
    if (d !== undefined) { light(+d); showTip(e, "<b>" + d + "s</b><br>" + nodes.filter((n) => n.dataset.d === d).length + " of these 2,000 test digits"); }
  });
  svg.addEventListener("pointerleave", () => { light(-1); hideTip(); });
  $("chart-embed").appendChild(svg);
}

main();
