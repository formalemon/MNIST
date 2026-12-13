// A forward pass for small convolutional networks, in plain JavaScript.
// The weights come as one file of little-endian float16 numbers; the layer
// list says where each tensor starts and what shape it has.

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export async function loadWeights(url, layers) {
  const buf = await (await fetch(url)).arrayBuffer();
  const half = new Uint16Array(buf);
  const table = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) table[i] = halfToFloat(i);
  const w = {};
  for (const l of layers) {
    const n = l.shape.reduce((a, b) => a * b, 1);
    const t = new Float32Array(n);
    for (let i = 0; i < n; i++) t[i] = table[half[l.offset + i]];
    w[l.name] = { data: t, shape: l.shape };
  }
  return w;
}

// 3x3 convolution, stride 1, zero padding 1. x is C*H*W.
export function conv3(x, c, h, wd, weight, bias) {
  const [o] = weight.shape, k = weight.data, out = new Float32Array(o * h * wd);
  for (let oc = 0; oc < o; oc++) {
    const plane = out.subarray(oc * h * wd, (oc + 1) * h * wd);
    plane.fill(bias.data[oc]);
    for (let ic = 0; ic < c; ic++) {
      const src = x.subarray(ic * h * wd, (ic + 1) * h * wd);
      const kk = (oc * c + ic) * 9;
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          const kv = k[kk + ky * 3 + kx];
          if (kv === 0) continue;
          const dy = ky - 1, dx = kx - 1;
          const y0 = Math.max(0, -dy), y1 = Math.min(h, h - dy);
          const x0 = Math.max(0, -dx), x1 = Math.min(wd, wd - dx);
          for (let y = y0; y < y1; y++) {
            const ro = y * wd, ri = (y + dy) * wd + dx;
            for (let xx = x0; xx < x1; xx++) plane[ro + xx] += kv * src[ri + xx];
          }
        }
      }
    }
  }
  return out;
}

export function relu(x) {
  for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
  return x;
}

// 2x2 max pooling, stride 2 (an odd edge is dropped, as PyTorch does).
export function pool2(x, c, h, wd) {
  const oh = h >> 1, ow = wd >> 1, out = new Float32Array(c * oh * ow);
  for (let ch = 0; ch < c; ch++) {
    for (let y = 0; y < oh; y++) {
      for (let xx = 0; xx < ow; xx++) {
        const i = ch * h * wd + 2 * y * wd + 2 * xx;
        out[ch * oh * ow + y * ow + xx] = Math.max(x[i], x[i + 1], x[i + wd], x[i + wd + 1]);
      }
    }
  }
  return out;
}

export function dense(x, weight, bias) {
  const [o, n] = weight.shape, k = weight.data, out = new Float32Array(o);
  for (let i = 0; i < o; i++) {
    let s = bias.data[i];
    const row = i * n;
    for (let j = 0; j < n; j++) s += k[row + j] * x[j];
    out[i] = s;
  }
  return out;
}

export function softmax(x) {
  const m = Math.max(...x);
  const e = Array.from(x, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Runs a model described as a list of steps over a 28x28 image (values 0..1).
// Returns the probabilities and, by name, what each step marked "keep" made.
export function run(steps, w, image) {
  let x = Float32Array.from(image), c = 1, h = 28, wd = 28;
  const kept = {};
  for (const s of steps) {
    if (s.conv) { x = conv3(x, c, h, wd, w[s.conv + ".weight"], w[s.conv + ".bias"]); c = w[s.conv + ".weight"].shape[0]; }
    else if (s.relu) x = relu(x);
    else if (s.pool) { x = pool2(x, c, h, wd); h >>= 1; wd >>= 1; }
    else if (s.dense) { x = dense(x, w[s.dense + ".weight"], w[s.dense + ".bias"]); c = x.length; h = wd = 1; }
    if (s.keep) kept[s.keep] = { data: x.slice(), c, h, w: wd };
  }
  return { probs: softmax(x), kept };
}
