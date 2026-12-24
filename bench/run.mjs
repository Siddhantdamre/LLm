// 5 seeds x 2 base models x 4 label policies. One worker per base model, 5 at a time. Writes docs/results.json.
// Usage: node bench/run.mjs [--seeds 5] [--pre 1500] [--steps 600] [--n 200] [--out docs/results.json] [--weights docs/weights.json]
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { pretrain, finetune, evaluate, POLICIES, COPY, TAIL } from '../docs/task.mjs';

const b64 = p => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Buffer.from(Float32Array.from(v).buffer).toString('base64')]));
if (!isMainThread) {
  const { seed, eos, pre, steps, n } = workerData, base = pretrain(seed, { eos, steps: pre });
  const known = { copy: evaluate(base, seed, { op: COPY, n }), tail: evaluate(base, seed, { op: TAIL, n }) }, keep = seed === 1 && eos;
  const adapters = {}, runs = POLICIES.map(policy => {
    const r = finetune(base, seed, policy, { steps, n, checkpoints: [0, 25, 50, 100, 200, 400, steps].filter((x, i, a) => x <= steps && a.indexOf(x) === i) });
    if (keep) adapters[policy] = b64(r.model.lora.p);
    return { seed, eosInPretraining: eos, policy, finalLoss: r.finalLoss, final: r.curve.at(-1), curve: r.curve };
  });
  parentPort.postMessage({ seed, eos, known, runs, weights: keep ? { cfg: base.cfg, base: b64(base.w), adapters } : null });
} else {
  const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
  const seeds = +arg('seeds', 5), cfg = { pre: +arg('pre', 1500), steps: +arg('steps', 600), n: +arg('n', 200) }, jobs = [], done = [];
  for (const eos of [true, false]) for (let seed = 1; seed <= seeds; seed++) jobs.push({ seed, eos, ...cfg });
  await Promise.all(Array.from({ length: 5 }, async () => {
    for (let j; (j = jobs.shift());) done.push(await new Promise((ok, no) => new Worker(fileURLToPath(import.meta.url), { workerData: j }).on('message', ok).on('error', no)));
  }));
  done.sort((a, b) => b.eos - a.eos || a.seed - b.seed);
  const runs = done.flatMap(d => d.runs), summary = [];
  for (const eos of [true, false]) for (const policy of POLICIES) {
    const g = runs.filter(r => r.eosInPretraining === eos && r.policy === policy), m = f => g.reduce((s, r) => s + f(r), 0) / g.length;
    summary.push({ eosInPretraining: eos, policy, stop: m(r => r.final.stop), stopLong: m(r => r.final.stopLong), content: m(r => r.final.content), exact: m(r => r.final.exact), finalLoss: m(r => r.finalLoss), stopBySeed: g.map(r => r.final.stop) });
  }
  writeFileSync(arg('out', 'docs/results.json'), JSON.stringify({ config: { seeds, ...cfg, cut: 12, maxNew: 14 }, summary, base: done.map(d => ({ seed: d.seed, eosInPretraining: d.eos, copy: d.known.copy, tail: d.known.tail })), runs }, null, 1));
  if (arg('weights', '')) writeFileSync(arg('weights', ''), JSON.stringify(done.find(d => d.weights).weights));
  const p = v => (100 * v).toFixed(1) + '%';
  console.log('| base saw end token | labels | stops | stops (long prompts) | right letters | right and stops | loss |\n|---|---|---|---|---|---|---|');
  for (const s of summary) console.log(`| ${s.eosInPretraining ? 'yes' : 'no'} | ${s.policy} | ${p(s.stop)} (${s.stopBySeed.map(x => Math.round(100 * x)).join(', ')}) | ${p(s.stopLong)} | ${p(s.content)} | ${p(s.exact)} | ${s.finalLoss.toFixed(3)} |`);
}
