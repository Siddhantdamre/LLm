// The toy version of the notebook's job: a base model that has seen some text, then LoRA fine-tuning on
// instruction -> answer pairs that all end with an end-of-sequence token.
import { TinyLM, Adam, makeRng } from './tinylm.mjs';

export const LETTERS = 'abcdefghijkl';
export const TOKENS = [...LETTERS, '<s>', '</s>', '<pad>', '=', 'COPY', 'TAIL', 'NEXT'];
export const [BOS, EOS, PAD, SEP, COPY, TAIL, NEXT] = [12, 13, 14, 15, 16, 17, 18];
export const MAX_NEW = 14;
const answer = (op, s) => (op === COPY ? s : op === TAIL ? s.slice(1) : s.map(c => (c + 1) % 12)); // NEXT: a->b, l->a
const isTest = s => s.reduce((h, c) => (h * 31 + c) % 1009, 7) % 5 === 0; // held-out strings, never trained on
export function example(rng, op, test = false) {
  for (;;) {
    const pool = [...Array(12).keys()], s = Array.from({ length: 2 + rng.int(5) }, () => pool.splice(rng.int(pool.length), 1)[0]); // distinct letters
    if (isTest(s) === test) return { prompt: [BOS, op, ...s, SEP], answer: answer(op, s) };
  }
}

// The ways to build labels for a padded batch.
//  pad_is_eos : the notebook. pad_token = eos_token, and the Hugging Face causal-LM collator sets every
//               label equal to pad_token_id to -100, so the real end-of-answer token is masked too.
//  own_pad    : a separate pad token. Only padding is masked.
//  no_mask    : pad_token = eos_token and nothing is masked, so padding is trained on as well.
//  own_pad_cut: a separate pad token, but rows are cut at CUT tokens, which removes the end token from the
//               longer ones. The notebook's trainer does the same at 1,024 tokens (max_seq_length was not set).
export const POLICIES = ['pad_is_eos', 'own_pad', 'no_mask', 'own_pad_cut'];
export const CUT = 12;
export function collate(rows, policy) {
  const seqs = rows.map(r => [...r.prompt, ...r.answer, EOS].slice(0, policy === 'own_pad_cut' ? CUT : undefined)), T = Math.max(...seqs.map(s => s.length));
  const pad = policy.startsWith('own_pad') ? PAD : EOS;
  return seqs.map(s => {
    const ids = [...s, ...Array(T - s.length).fill(pad)];
    const labels = ids.slice(1).map(y => (policy !== 'no_mask' && y === pad ? -100 : y)); // shifted by one
    return { ids: ids.slice(0, -1), labels };
  });
}
export const supervisesStop = batch => batch.every(b => b.labels.includes(EOS));

// Pretraining text: COPY and TAIL documents packed end to end. With eos = false the separator is left out,
// giving a base model that has never seen an end-of-sequence token.
function packed(rng, len, eos) {
  const s = [];
  while (s.length < len + 1) { const e = example(rng, rng.int(2) ? COPY : TAIL); s.push(...e.prompt, ...e.answer, ...(eos ? [EOS] : [])); }
  return { ids: s.slice(0, len), labels: s.slice(1, len + 1) };
}
export function pretrain(seed, { eos = true, steps = 1500, lr = 3e-3, batch = 12, len = 18 } = {}) {
  const rng = makeRng(seed * 101 + 5), m = new TinyLM({ vocab: TOKENS.length }, seed), opt = new Adam(lr);
  for (let i = 0; i < steps; i++) opt.step(m.w, m.lossAndGrad(Array.from({ length: batch }, () => packed(rng, len, eos))).grads, lr * Math.min(1, (i + 1) / 100) * (1 - i / steps));
  return m;
}
export function evaluate(m, seed, { op = NEXT, n = 200 } = {}) {
  const rng = makeRng(seed * 977 + 3); let stop = 0, exact = 0, content = 0, len = 0, longN = 0, longStop = 0;
  for (let i = 0; i < n; i++) {
    const e = example(rng, op, true), g = m.generate(e.prompt, EOS, MAX_NEW), same = e.answer.every((c, k) => g.out[k] === c);
    const long = e.prompt.length + e.answer.length + 1 > CUT; if (long) { longN++; if (g.stopped) longStop++; }
    if (g.stopped) stop++; if (same) content++; if (same && g.stopped && g.out.length === e.answer.length) exact++; len += g.out.length;
  }
  return { stop: stop / n, content: content / n, exact: exact / n, meanLength: len / n, stopLong: longStop / longN };
}
export function finetune(base, seed, policy, { steps = 600, lr = 5e-3, batch = 16, r = 16, checkpoints = [0, 25, 50, 100, 200, 400, 600], n = 200 } = {}) {
  const m = new TinyLM(base.cfg, 0); m.w = base.w; m.addLora({ r, seed: seed + 50 });
  const rng = makeRng(seed * 211 + 9), opt = new Adam(lr), curve = [], losses = [];
  for (let i = 0; i <= steps; i++) {
    if (checkpoints.includes(i)) curve.push({ step: i, ...evaluate(m, seed, { n }) });
    if (i === steps) break;
    const { loss, grads } = m.lossAndGrad(collate(Array.from({ length: batch }, () => example(rng, NEXT)), policy));
    losses.push(loss); opt.step(m.lora.p, grads);
  }
  return { model: m, curve, finalLoss: losses.slice(-50).reduce((a, b) => a + b, 0) / 50 };
}
