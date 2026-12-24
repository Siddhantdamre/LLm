import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { EOS, MAX_NEW } from '../docs/task.mjs';
import { unpack, modelFrom, parseWord, generateWithStop } from '../docs/studio-core.mjs';

const W = JSON.parse(await readFile(new URL('../docs/weights.json', import.meta.url), 'utf8'));
const base = unpack(W.base);
const model = p => modelFrom(W, base, unpack(W.adapters[p]));

test('parseWord keeps distinct a-l letters and explains bad input', () => {
  assert.equal(parseWord('Cafe!').word, 'cafe');
  assert.deepEqual(parseWord('cafe').row.answer, [3, 1, 6, 5]);
  assert.match(parseWord('zz').error, /two different letters/);
  assert.equal(parseWord('abcdefghij').word, 'abcdef');
  assert.equal(parseWord('abcdefghij').trimmed, true);
});

test('the 3D view writes exactly what the model generates, with valid stop chances', () => {
  for (const p of Object.keys(W.adapters)) {
    const m = model(p), { row } = parseWord('cafe'), a = m.generate(row.prompt, EOS, MAX_NEW), b = generateWithStop(m, row.prompt);
    assert.deepEqual(b.out, a.out, p);
    assert.equal(b.stopped, a.stopped, p);
    for (const s of b.steps) assert.ok(s.pStop >= 0 && s.pStop <= 1 && s.pTop >= s.pStop - 1e-12, p);
  }
});

test('the trained notebook adapter rambles where the fixed one stops', () => {
  const { row } = parseWord('cafe'), k = row.answer.length;
  const bad = generateWithStop(model('pad_is_eos'), row.prompt), good = generateWithStop(model('own_pad'), row.prompt);
  assert.ok(good.stopped && good.out.length === k);
  assert.ok(bad.steps[k].pStop < 0.5, `notebook adapter gave stopping ${bad.steps[k].pStop}`);
});
