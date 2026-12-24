// Shared by the 3D studio page and its training worker. Read-only use of tinylm.mjs and task.mjs.
import { TinyLM } from './tinylm.mjs';
import { LETTERS, BOS, EOS, SEP, NEXT, MAX_NEW } from './task.mjs';

export const unpack = o => Object.fromEntries(Object.entries(o).map(([k, s]) =>
  [k, Float64Array.from(new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer))]));

export function modelFrom(W, base, adapter) {
  const m = new TinyLM(W.cfg, 0); m.w = base; m.addLora({ r: 16 });
  if (adapter) m.lora.p = adapter;
  return m;
}

// Letters typed by a person -> a NEXT task row. Returns null with a reason when the input cannot be used.
export function parseWord(text) {
  const seen = [...new Set(String(text).toLowerCase())].filter(c => LETTERS.includes(c));
  if (seen.length < 2) return { error: 'Type at least two different letters from a to l.' };
  const s = seen.slice(0, 6).map(c => LETTERS.indexOf(c));
  return { word: seen.slice(0, 6).join(''), trimmed: seen.length > 6, row: { prompt: [BOS, NEXT, ...s, SEP], answer: s.map(c => (c + 1) % 12) } };
}

// Greedy generation that also records, at every position, how likely the model thought stopping was.
export function generateWithStop(m, prompt, max = MAX_NEW) {
  const w = m.effective(), V = m.cfg.vocab, out = [], steps = [];
  for (let s = 0; s < max; s++) {
    const { logits, T } = m.forward([...prompt, ...out], w), row = logits.slice((T - 1) * V, T * V);
    const mx = Math.max(...row), e = Array.from(row, v => Math.exp(v - mx)), z = e.reduce((a, b) => a + b, 0);
    let b = 0; for (let j = 1; j < V; j++) if (row[j] > row[b]) b = j;
    steps.push({ tok: b, pStop: e[EOS] / z, pTop: e[b] / z });
    if (b === EOS) return { out, steps, stopped: true };
    out.push(b);
  }
  return { out, steps, stopped: false };
}
