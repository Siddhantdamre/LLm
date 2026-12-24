// Fine-tunes a fresh LoRA adapter in the background, the same loop as task.mjs finetune(), and reports as it goes.
import { Adam, makeRng } from './tinylm.mjs';
import { collate, example, evaluate, NEXT } from './task.mjs';
import { unpack, modelFrom, generateWithStop } from './studio-core.mjs';

let W, base, stopFlag = false;
const CHECK = new Set([0, 5, 10, 15, 25, 40, 60, 80, 100, 150, 200, 250, 300, 400, 500, 600]);

self.onmessage = async ({ data }) => {
  if (data.type === 'stop') { stopFlag = true; return; }
  if (data.type !== 'train') return;
  stopFlag = false;
  if (!W) { W = await fetch(new URL('./weights.json', import.meta.url)).then(r => r.json()); base = unpack(W.base); }
  const { policy, seed = 1, steps = 600, prompt, n = 60 } = data;
  const m = modelFrom(W, base, null); m.addLora({ r: 16, seed: seed + 50 });
  const rng = makeRng(seed * 211 + 9), opt = new Adam(5e-3);
  let loss = null; const t0 = performance.now();
  for (let i = 0; i <= steps; i++) {
    if (stopFlag) { self.postMessage({ type: 'stopped', step: i }); return; }
    if (CHECK.has(i) || i === steps) {
      const ev = evaluate(m, seed, { n });
      self.postMessage({ type: 'checkpoint', step: i, loss, ...ev, gen: generateWithStop(m, prompt), ms: performance.now() - t0 });
      await new Promise(r => setTimeout(r, 0)); // let a stop message in
    }
    if (i === steps) break;
    const r = m.lossAndGrad(collate(Array.from({ length: 16 }, () => example(rng, NEXT)), policy));
    loss = r.loss; opt.step(m.lora.p, r.grads);
  }
  self.postMessage({ type: 'done' });
};
