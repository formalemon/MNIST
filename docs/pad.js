// A drawing pad that keeps strokes as points, and turns them into a 28x28
// image the way a dataset was made.

export function makePad(canvas, { onChange, lineWidth = 0.06 }) {
  const ctx = canvas.getContext("2d");
  const strokes = [];
  let drawing = null;

  const ink = () => getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#fff";
  function pos(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }
  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.strokeStyle = ctx.fillStyle = "#fbefff";
    ctx.lineWidth = lineWidth * canvas.width;
    for (const s of strokes) {
      ctx.beginPath();
      s.forEach(([x, y], i) => (i ? ctx.lineTo(x * canvas.width, y * canvas.height) : ctx.moveTo(x * canvas.width, y * canvas.height)));
      if (s.length === 1) ctx.lineTo(s[0][0] * canvas.width + 0.1, s[0][1] * canvas.height);
      ctx.stroke();
    }
  }
  let pending = false;
  function changed() {
    paint();
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; onChange(strokes); });
  }
  canvas.addEventListener("pointerdown", (e) => {
    try { canvas.setPointerCapture(e.pointerId); } catch {}
    drawing = [pos(e)];
    strokes.push(drawing);
    changed();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const all = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    for (const ev of all.length ? all : [e]) drawing.push(pos(ev));
    changed();
  });
  const end = () => { if (drawing) { drawing = null; changed(); } };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  return {
    strokes,
    clear() { strokes.length = 0; changed(); },
    set(s) { strokes.length = 0; strokes.push(...s); changed(); },
  };
}

function bounds(strokes) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const s of strokes) for (const [x, y] of s) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  return { x0, y0, x1, y1 };
}

const S = 10; // render at 10x, then average each 10x10 block
const work = document.createElement("canvas");
work.width = work.height = 28 * S;
const wctx = work.getContext("2d", { willReadFrequently: true });

// Draws the strokes so their centre-line box has the given longest side
// (in 28-pixel units) and its centre lands on (cx, cy); returns 28x28 in 0..1.
function rasterise(strokes, side, width, cx, cy) {
  const b = bounds(strokes);
  const w = b.x1 - b.x0, h = b.y1 - b.y0;
  const k = (side * S) / Math.max(w, h, 1e-3);
  wctx.clearRect(0, 0, work.width, work.height);
  wctx.lineCap = wctx.lineJoin = "round";
  wctx.strokeStyle = "#fff";
  wctx.lineWidth = width * S;
  const mx = (b.x0 + b.x1) / 2, my = (b.y0 + b.y1) / 2;
  for (const s of strokes) {
    wctx.beginPath();
    s.forEach(([x, y], i) => {
      const px = (x - mx) * k + cx * S, py = (y - my) * k + cy * S;
      i ? wctx.lineTo(px, py) : wctx.moveTo(px, py);
    });
    if (s.length === 1) wctx.lineTo((s[0][0] - mx) * k + cx * S + 0.1, (s[0][1] - my) * k + cy * S);
    wctx.stroke();
  }
  const px = wctx.getImageData(0, 0, work.width, work.height).data;
  const out = new Float32Array(784);
  for (let y = 0; y < 28 * S; y++) {
    for (let x = 0; x < 28 * S; x++) out[((y / S) | 0) * 28 + ((x / S) | 0)] += px[(y * 28 * S + x) * 4 + 3];
  }
  for (let i = 0; i < 784; i++) out[i] = Math.min(1, out[i] / (255 * S * S));
  return out;
}

// MNIST: the digit fills a 20x20 box and its centre of mass sits at the
// middle of the 28x28 frame. Strokes come out about 2.4 pixels wide.
export function mnistImage(strokes) {
  const width = 2.4;
  let img = rasterise(strokes, 20 - width, width, 14, 14);
  let m = 0, sx = 0, sy = 0;
  for (let i = 0; i < 784; i++) { m += img[i]; sx += img[i] * (i % 28); sy += img[i] * ((i / 28) | 0); }
  if (m > 0) img = rasterise(strokes, 20 - width, width, 14 + (13.5 - sx / m), 14 + (13.5 - sy / m));
  return img;
}

// Quick, Draw!: the drawing's box is centred and its longest side is about
// 25 pixels; strokes are thin, about 1.5 pixels.
export function quickdrawImage(strokes) {
  const width = 1.6;
  const img = rasterise(strokes, 25 - width, width, 14, 14);
  for (let i = 0; i < 784; i++) img[i] = Math.min(1, img[i] * 1.25);
  return img;
}

export function drawGrey(canvas, img, w = 28, h = 28, colour = [255, 255, 255]) {
  const ctx = canvas.getContext("2d");
  const data = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = img[i];
    data.data[i * 4] = colour[0] * v; data.data[i * 4 + 1] = colour[1] * v; data.data[i * 4 + 2] = colour[2] * v; data.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(data, 0, 0);
}

export function stampIn(root = document) {
  const els = [...root.querySelectorAll(".stamp:not(.in)")];
  if (!("IntersectionObserver" in window)) { els.forEach((e) => e.classList.add("in")); return; }
  const io = new IntersectionObserver((entries) => {
    let n = 0;
    for (const en of entries) {
      if (!en.isIntersecting) continue;
      io.unobserve(en.target);
      setTimeout(() => en.target.classList.add("in"), 80 * n++);
    }
  }, { threshold: 0.12 });
  els.forEach((e) => io.observe(e));
}
