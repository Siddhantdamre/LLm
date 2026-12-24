// How each fine-tuned model fails, by prompt length, using the shipped seed-1 weights. Writes docs/breakdown.json (seconds).
import { readFileSync, writeFileSync } from 'node:fs';
import { TinyLM, makeRng } from '../docs/tinylm.mjs';
import { example, NEXT, EOS, MAX_NEW, CUT, POLICIES } from '../docs/task.mjs';
const W = JSON.parse(readFileSync('docs/weights.json')), un = o => Object.fromEntries(Object.entries(o).map(([k, s]) => [k, Float64Array.from(new Float32Array(new Uint8Array(Buffer.from(s, 'base64')).buffer))]));
const base = un(W.base), out = {};
for (const p of POLICIES) {
  const m = new TinyLM(W.cfg, 0); m.w = base; m.addLora({ r: 16 }); m.lora.p = un(W.adapters[p]);
  const rng = makeRng(4242), c = { short: { n: 0, right: 0, rightAndStops: 0 }, long: { n: 0, right: 0, rightAndStops: 0 }, stopsLate: 0, neverStops: 0, extraTokens: 0, n: 400 };
  for (let i = 0; i < c.n; i++) {
    const e = example(rng, NEXT, true), g = m.generate(e.prompt, EOS, MAX_NEW), right = e.answer.every((t, k) => g.out[k] === t), k = c[e.prompt.length + e.answer.length + 1 > CUT ? 'long' : 'short'];
    k.n++; if (right) k.right++; if (right && g.stopped && g.out.length === e.answer.length) k.rightAndStops++;
    if (!g.stopped) c.neverStops++; else if (g.out.length > e.answer.length) c.stopsLate++;
    c.extraTokens += Math.max(0, g.out.length - e.answer.length) / c.n;
  }
  out[p] = c; const q = (a, b) => (100 * a / b).toFixed(1) + '%';
  console.log(`${p}: right letters short ${q(c.short.right, c.short.n)}, long ${q(c.long.right, c.long.n)}; never stops ${q(c.neverStops, c.n)}, stops late ${q(c.stopsLate, c.n)}, extra tokens ${c.extraTokens.toFixed(1)}`);
}
writeFileSync('docs/breakdown.json', JSON.stringify(out, null, 1));
