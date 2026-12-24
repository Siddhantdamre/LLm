import { test } from 'node:test';
import assert from 'node:assert/strict';
import { TinyLM, makeRng } from '../docs/tinylm.mjs';
import { collate, example, supervisesStop, pretrain, finetune, evaluate, EOS, PAD, NEXT, TOKENS } from '../docs/task.mjs';

const rows = n => { const r = makeRng(3); return Array.from({ length: n }, () => example(r, NEXT)); };
const gradCheck = m => {
  const batch = collate(rows(3), 'own_pad'), { grads } = m.lossAndGrad(batch), p = m.trainable(), rng = makeRng(8);
  for (const k in grads) for (let j = 0; j < 6; j++) {
    const i = rng.int(grads[k].length), v = p[k][i], h = 1e-6; // small, so the probe rarely crosses a ReLU kink
    p[k][i] = v + h; const a = m.lossAndGrad(batch).loss; p[k][i] = v - h; const b = m.lossAndGrad(batch).loss; p[k][i] = v;
    assert.ok(Math.abs((a - b) / (2 * h) - grads[k][i]) < 1e-6, `${k}[${i}]: ${(a - b) / (2 * h)} vs ${grads[k][i]}`);
  }
};
test('gradients match finite differences for every full weight', () => gradCheck(new TinyLM({ vocab: TOKENS.length, d: 16 }, 2)));
test('gradients match finite differences for every LoRA matrix', () => {
  const m = new TinyLM({ vocab: TOKENS.length, d: 16 }, 2).addLora({ r: 4 }), r = makeRng(4);
  for (const k in m.lora.p) for (let i = 0; i < m.lora.p[k].length; i++) m.lora.p[k][i] += 0.05 * r.normal();
  gradCheck(m);
});
test('a fresh LoRA adapter leaves the model unchanged', () => {
  const m = new TinyLM({ vocab: TOKENS.length }, 2), x = [12, 18, 1, 2, 15], a = m.forward(x).logits;
  assert.deepEqual([...m.addLora().forward(x).logits], [...a]);
});
test('the model is causal: later tokens never change earlier logits', () => {
  const m = new TinyLM({ vocab: TOKENS.length }, 2), n = 4 * TOKENS.length;
  assert.deepEqual([...m.forward([12, 18, 1, 2, 15]).logits.slice(0, n)], [...m.forward([12, 18, 1, 2, 9]).logits.slice(0, n)]);
});
test('pad = eos masks every end-of-answer label; a separate pad token keeps them', () => {
  const r = rows(8);
  assert.ok(collate(r, 'pad_is_eos').every(b => !b.labels.includes(EOS)));
  assert.ok(supervisesStop(collate(r, 'own_pad')) && collate(r, 'own_pad').every(b => !b.labels.includes(PAD)));
});
test('small run: the notebook policy does not learn to stop, the fixed one does', () => {
  const base = pretrain(900, { steps: 500, eos: false, len: 24 });
  const run = p => evaluate(finetune(base, 900, p, { steps: 250, checkpoints: [] }).model, 1, { n: 60 }).stop;
  assert.equal(run('pad_is_eos'), 0); assert.ok(run('own_pad') > 0.8);
});

import { readFileSync } from 'node:fs';
import { lint, sourceOf } from '../docs/lint.mjs';
const read = f => sourceOf(readFileSync(new URL('../' + f, import.meta.url), 'utf8'), f);
test('linter: finds the bugs in the notebook, and none in the corrected script', () => {
  assert.deepEqual(lint(read('Copy_of_Fine_Tuning_LLMs_with_Hugging_Face_Partial_Code.ipynb')).map(x => x.id), ['pad-is-eos', 'silent-truncation', 'peft-task-type', 'double-bos', 'no-eval']);
  assert.deepEqual(lint(read('finetune_fixed.py')), []);
});
test('linter: a custom collator or a commented-out line is not reported as pad-is-eos', () => {
  const t = 'tok.pad_token = tok.eos_token\nTrainer(model, data_collator=mine)';
  assert.ok(!lint(t).some(x => x.id === 'pad-is-eos'));
  assert.ok(!lint(sourceOf('# tok.pad_token = tok.eos_token\nTrainer(model)')).some(x => x.id === 'pad-is-eos'));
});
