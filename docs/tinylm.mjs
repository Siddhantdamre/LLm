// A small GPT with hand-written backward passes and LoRA, no dependencies.
// Pre-norm transformer: parameter-free RMSNorm, causal multi-head attention, ReLU MLP, learned positions.
// LoRA is exact here: the effective weight is W + s*B*A, and dA, dB follow from dW by the chain rule.

export function makeRng(seed) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), s | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => Math.sqrt(-2 * Math.log(Math.max(next(), 1e-12))) * Math.cos(2 * Math.PI * next());
  return { next, normal, int: n => Math.floor(next() * n) };
}

// Y = X W, with X (T x n) and W (n x m)
function mul(X, W, T, n, m) {
  const Y = new Float64Array(T * m);
  for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) {
    const x = X[t * n + i]; if (x === 0) continue;
    for (let j = 0, a = t * m, b = i * m; j < m; j++) Y[a + j] += x * W[b + j];
  }
  return Y;
}
// Accumulates dW and returns dX.
function mulBack(X, W, dY, dW, T, n, m) {
  const dX = new Float64Array(T * n);
  for (let t = 0; t < T; t++) for (let i = 0; i < n; i++) {
    const x = X[t * n + i]; let s = 0;
    for (let j = 0, a = t * m, b = i * m; j < m; j++) { const g = dY[a + j]; dW[b + j] += x * g; s += g * W[b + j]; }
    dX[t * n + i] = s;
  }
  return dX;
}
function norm(X, T, d) {
  const Y = new Float64Array(T * d), r = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let s = 1e-8; for (let i = 0; i < d; i++) s += X[t * d + i] ** 2 / d;
    r[t] = Math.sqrt(s); for (let i = 0; i < d; i++) Y[t * d + i] = X[t * d + i] / r[t];
  }
  return { Y, r };
}
function normBack({ Y, r }, dY, T, d) {
  const dX = new Float64Array(T * d);
  for (let t = 0; t < T; t++) {
    let s = 0; for (let i = 0; i < d; i++) s += Y[t * d + i] * dY[t * d + i] / d;
    for (let i = 0; i < d; i++) dX[t * d + i] = (dY[t * d + i] - Y[t * d + i] * s) / r[t];
  }
  return dX;
}
const add = (a, b) => { for (let i = 0; i < a.length; i++) a[i] += b[i]; return a; };

export class TinyLM {
  constructor({ vocab, d = 32, heads = 4, layers = 2, ff = 64, maxT = 40 }, seed = 1) {
    this.cfg = { vocab, d, heads, layers, ff, maxT };
    const rng = makeRng(seed);
    this.shape = { tok: [vocab, d], pos: [maxT, d], out: [d, vocab] };
    for (let l = 0; l < layers; l++) for (const [k, s] of Object.entries({ q: [d, d], k: [d, d], v: [d, d], o: [d, d], f1: [d, ff], f2: [ff, d] })) this.shape[k + l] = s;
    this.w = {};
    for (const [k, [n, m]] of Object.entries(this.shape)) this.w[k] = Float64Array.from({ length: n * m }, () => rng.normal() * (k === 'tok' || k === 'pos' ? 0.1 : 1 / Math.sqrt(n) * (/^(o|f2|out)/.test(k) ? 0.3 : 1)));
    this.lora = null;
  }
  addLora({ r = 8, alpha = 16, targets = ['q', 'k', 'v', 'o', 'f1', 'f2'], seed = 7 } = {}) {
    const rng = makeRng(seed), p = {};
    for (const [k, [n, m]] of Object.entries(this.shape)) {
      if (!targets.includes(k.replace(/\d+$/, '')) || k === 'out') continue;
      p[k + '.A'] = Float64Array.from({ length: n * r }, () => rng.normal() / Math.sqrt(r)); // n x r
      p[k + '.B'] = new Float64Array(r * m);                                                // r x m, zero: starts as the base model
    }
    this.lora = { r, scale: alpha / r, p };
    return this;
  }
  // Weights actually used by the forward pass.
  effective() {
    if (!this.lora) return this.w;
    const { r, scale, p } = this.lora, e = { ...this.w };
    for (const k of Object.keys(this.shape)) if (p[k + '.A']) {
      const [n, m] = this.shape[k], D = mul(p[k + '.A'], p[k + '.B'], n, r, m);
      e[k] = this.w[k].map((v, i) => v + scale * D[i]);
    }
    return e;
  }
  forward(ids, w = this.effective()) {
    const { vocab, d, heads, layers, ff } = this.cfg, T = ids.length, hd = d / heads, L = [];
    let h = new Float64Array(T * d);
    for (let t = 0; t < T; t++) for (let i = 0; i < d; i++) h[t * d + i] = w.tok[ids[t] * d + i] + w.pos[t * d + i];
    for (let l = 0; l < layers; l++) {
      const n1 = norm(h, T, d), Q = mul(n1.Y, w['q' + l], T, d, d), K = mul(n1.Y, w['k' + l], T, d, d), V = mul(n1.Y, w['v' + l], T, d, d);
      const P = new Float64Array(heads * T * T), Z = new Float64Array(T * d);
      for (let g = 0; g < heads; g++) for (let t = 0; t < T; t++) {
        let mx = -Infinity; const row = g * T * T + t * T;
        for (let u = 0; u <= t; u++) { let s = 0; for (let i = g * hd; i < (g + 1) * hd; i++) s += Q[t * d + i] * K[u * d + i]; P[row + u] = s / Math.sqrt(hd); mx = Math.max(mx, P[row + u]); }
        let z = 0; for (let u = 0; u <= t; u++) z += (P[row + u] = Math.exp(P[row + u] - mx));
        for (let u = 0; u <= t; u++) { const a = (P[row + u] /= z); for (let i = g * hd; i < (g + 1) * hd; i++) Z[t * d + i] += a * V[u * d + i]; }
      }
      const h1 = add(mul(Z, w['o' + l], T, d, d), h), n2 = norm(h1, T, d);
      const F = mul(n2.Y, w['f1' + l], T, d, ff).map(x => (x > 0 ? x : 0));
      const h2 = add(mul(F, w['f2' + l], T, ff, d), h1);
      L.push({ n1, Q, K, V, P, Z, n2, F }); h = h2;
    }
    const nf = norm(h, T, d);
    return { T, L, nf, w, ids, logits: mul(nf.Y, w.out, T, d, vocab) };
  }
  // labels[t] is the target for position t (already shifted); -100 means "no loss here".
  // Returns the summed loss and accumulates dW into g. scale divides every gradient.
  backward(c, labels, g, scale = 1) {
    const { vocab, d, heads, layers, ff } = this.cfg, { T, L, nf, w, ids, logits } = c, hd = d / heads;
    const dl = new Float64Array(T * vocab); let loss = 0;
    for (let t = 0; t < T; t++) {
      if (labels[t] === -100) continue;
      let mx = -Infinity, z = 0; for (let j = 0; j < vocab; j++) mx = Math.max(mx, logits[t * vocab + j]);
      for (let j = 0; j < vocab; j++) z += (dl[t * vocab + j] = Math.exp(logits[t * vocab + j] - mx));
      loss -= Math.log(dl[t * vocab + labels[t]] / z);
      for (let j = 0; j < vocab; j++) dl[t * vocab + j] = (dl[t * vocab + j] / z - (j === labels[t] ? 1 : 0)) / scale;
    }
    let dh = normBack(nf, mulBack(nf.Y, w.out, dl, g.out, T, d, vocab), T, d);
    for (let l = layers - 1; l >= 0; l--) {
      const { n1, Q, K, V, P, Z, n2, F } = L[l];
      const dF = mulBack(F, w['f2' + l], dh, g['f2' + l], T, ff, d); for (let i = 0; i < dF.length; i++) if (F[i] <= 0) dF[i] = 0;
      dh = add(normBack(n2, mulBack(n2.Y, w['f1' + l], dF, g['f1' + l], T, d, ff), T, d), dh);
      const dZ = mulBack(Z, w['o' + l], dh, g['o' + l], T, d, d);
      const dQ = new Float64Array(T * d), dK = new Float64Array(T * d), dV = new Float64Array(T * d);
      for (let q = 0; q < heads; q++) for (let t = 0; t < T; t++) {
        const row = q * T * T + t * T, s = new Float64Array(t + 1); let m = 0;
        for (let u = 0; u <= t; u++) { const a = P[row + u]; for (let i = q * hd; i < (q + 1) * hd; i++) { s[u] += dZ[t * d + i] * V[u * d + i]; dV[u * d + i] += a * dZ[t * d + i]; } m += a * s[u]; }
        for (let u = 0; u <= t; u++) { const e = P[row + u] * (s[u] - m) / Math.sqrt(hd); for (let i = q * hd; i < (q + 1) * hd; i++) { dQ[t * d + i] += e * K[u * d + i]; dK[u * d + i] += e * Q[t * d + i]; } }
      }
      const dn = mulBack(n1.Y, w['q' + l], dQ, g['q' + l], T, d, d);
      add(dn, mulBack(n1.Y, w['k' + l], dK, g['k' + l], T, d, d)); add(dn, mulBack(n1.Y, w['v' + l], dV, g['v' + l], T, d, d));
      dh = add(normBack(n1, dn, T, d), dh);
    }
    for (let t = 0; t < T; t++) for (let i = 0; i < d; i++) { g.tok[ids[t] * d + i] += dh[t * d + i]; g.pos[t * d + i] += dh[t * d + i]; }
    return loss;
  }
  // Mean loss over supervised tokens, and gradients for the trainable parameters.
  lossAndGrad(batch) {
    const g = {}, w = this.effective(); for (const k in this.w) g[k] = new Float64Array(this.w[k].length);
    const n = batch.reduce((s, b) => s + b.labels.filter(y => y !== -100).length, 0); let loss = 0;
    for (const b of batch) loss += this.backward(this.forward(b.ids, w), b.labels, g, n);
    if (!this.lora) return { loss: loss / n, grads: g };
    const { r, scale, p } = this.lora, G = {};
    for (const k of Object.keys(this.shape)) if (p[k + '.A']) {
      const [N, m] = this.shape[k]; G[k + '.A'] = new Float64Array(N * r); G[k + '.B'] = new Float64Array(r * m);
      for (let i = 0; i < N; i++) for (let j = 0; j < m; j++) { const e = scale * g[k][i * m + j]; for (let q = 0; q < r; q++) { G[k + '.A'][i * r + q] += e * p[k + '.B'][q * m + j]; G[k + '.B'][q * m + j] += e * p[k + '.A'][i * r + q]; } }
    }
    return { loss: loss / n, grads: G };
  }
  trainable() { return this.lora ? this.lora.p : this.w; }
  generate(ids, stop, max) {
    const w = this.effective(), { vocab } = this.cfg, out = [];
    for (let s = 0; s < max; s++) {
      const { logits, T } = this.forward([...ids, ...out], w); let b = 0;
      for (let j = 1; j < vocab; j++) if (logits[(T - 1) * vocab + j] > logits[(T - 1) * vocab + b]) b = j;
      if (b === stop) return { out, stopped: true };
      out.push(b);
    }
    return { out, stopped: false };
  }
}

export class Adam {
  constructor(lr) { this.lr = lr; this.t = 0; this.m = {}; this.v = {}; }
  step(params, grads, lr = this.lr) {
    this.t++; const a = 1 - 0.9 ** this.t, b = 1 - 0.999 ** this.t;
    for (const k in grads) {
      const m = (this.m[k] ??= new Float64Array(grads[k].length)), v = (this.v[k] ??= new Float64Array(grads[k].length)), g = grads[k], p = params[k];
      for (let i = 0; i < g.length; i++) { m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i]; p[i] -= lr * (m[i] / a) / (Math.sqrt(v[i] / b) + 1e-8); }
    }
  }
}
