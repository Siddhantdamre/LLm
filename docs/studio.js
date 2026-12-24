// 3D fine-tuning studio. CSS 3D only: no libraries, nothing to install.
import { collate, TOKENS, EOS, MAX_NEW } from './task.mjs';
import { unpack, modelFrom, parseWord, generateWithStop } from './studio-core.mjs';

const $ = id => document.getElementById(id);
const S = 44, P = 52;                         // tile size and pitch, in world pixels
const NAMES = { pad_is_eos: 'Pad = end token (the notebook)', own_pad: 'Separate pad token (the fix)', no_mask: 'Pad = end token, nothing masked', own_pad_cut: 'Separate pad token, long rows cut' };
const pct = v => (100 * v).toFixed(v > 0 && v < 0.01 ? 1 : 0) + '%', pct1 = v => (100 * v).toFixed(1) + '%';
const label = t => TOKENS[t];

const world = $('world'), stage = $('stage');
let W, models = {}, res, policy = 'pad_is_eos', current = null, worker = null, liveGen = null, liveCurve = [];

// ---------- scene primitives ----------
function box(cls, { x, y, z = 0, w = S, d = S, h = 12, text = '', delay = 0, rise = 0 }) {
  const el = document.createElement('div');
  el.className = 'box ' + cls;
  el.style.cssText = `--x:${x}px;--y:${y}px;--z:${z + rise}px;--w:${w}px;--d:${d}px;--h:${h}px;transition-delay:${delay}ms;` + (rise ? 'opacity:0' : '');
  el.innerHTML = `<div class="t">${text}</div><div class="f"></div><div class="r"></div>`;
  if (String(text).replace(/<[^>]+>/g, '').length > 2) el.firstChild.style.fontSize = '11px';
  world.appendChild(el);
  if (rise) requestAnimationFrame(() => requestAnimationFrame(() => { el.style.setProperty('--z', z + 'px'); el.style.opacity = 1; }));
  return el;
}
function bill(text, x, y, z, cls = '') {
  const el = document.createElement('div');
  el.className = 'bill ' + cls; el.style.cssText = `--x:${x}px;--y:${y}px;--z:${z}px`;
  el.innerHTML = `<span>${text}</span>`; world.appendChild(el);
}
function gate(x, y, h) {
  const el = document.createElement('div');
  el.className = 'gate';
  el.style.cssText = `width:${S + 14}px;height:${h}px;transform:translate3d(${x - 7}px,${y}px,0) rotateX(90deg);border-top:0;border-bottom:2px dashed rgba(245,192,79,.95);border-radius:0 0 8px 8px;background:linear-gradient(to bottom,rgba(245,192,79,0),rgba(245,192,79,.2))`;
  world.appendChild(el);
}
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');

// ---------- the two benches ----------
function render(parsed, gen, { animate = true } = {}) {
  world.innerHTML = '';
  const { row } = parsed;
  // Bench A: one padded training row, built exactly as the collator would, next to the longest possible row.
  const longest = { prompt: [row.prompt[0], row.prompt[1], 0, 1, 2, 3, 4, 5, row.prompt.at(-1)], answer: [1, 2, 3, 4, 5, 6] };
  const [b] = collate([row, longest], policy);
  const end = row.prompt.length + row.answer.length - 1;   // index of the end-of-answer label
  const n = b.labels.length, x0 = -(Math.max(n, MAX_NEW + 1) * P) / 2, yA = -300, yB = 40;

  box('slab', { x: x0 - 26, y: yA - 34, w: n * P + 52, d: 2 * P + 70, h: 18, z: -18 });
  bill('What the training loss sees', x0 - 10, yA - 40, 40, 'title');
  for (let i = 0; i < n; i++) {
    const x = x0 + i * P, masked = b.labels[i] === -100, isEnd = i === end;
    const shown = masked ? (b.ids[i + 1] ?? EOS) : b.labels[i];
    box('tile input', { x, y: yA, h: 8, text: esc(label(b.ids[i])) });
    box(`tile ${isEnd ? 'stopkey ' : ''}${masked ? 'masked' : 'trained'}`,
      { x, y: yA + P + 8, h: masked ? 3 : isEnd ? 34 : 20, text: masked ? '-100' : esc(label(shown)), delay: animate ? i * 18 : 0 });
  }
  const cut = end >= n;
  if (cut) bill('Row cut short: the end token never reaches the loss', x0 + n * P - 10, yA + P + 30, 46, 'warn');
  else if (b.labels[end] === -100) bill('End token hidden from the loss', x0 + end * P + S / 2, yA + P + 8, 60, 'warn');
  else bill('End token trained', x0 + end * P + S / 2, yA + P + 8, 78, 'gold');
  const padCount = b.labels.filter((l, i) => i > end && l !== -100).length;
  if (policy === 'no_mask' && padCount) bill(`and ${padCount} padding label${padCount > 1 ? 's' : ''} trained as "end"`, x0 + (n - 1) * P, yA + P + 8, 40);

  // Bench B: what the fine-tuned model writes, with the chance of stopping at every step.
  const steps = gen.steps, k = row.answer.length;
  box('slab', { x: x0 - 26, y: yB - 120, w: (MAX_NEW + 1) * P + 52, d: P + 160, h: 18, z: -18 });
  bill('What the fine-tuned model writes', x0 - 10, yB - 126, 40, 'title');
  steps.forEach((s, i) => {
    const x = x0 + i * P, isStop = s.tok === EOS, right = i < k && s.tok === row.answer[i];
    box(`glass${i === k ? ' hot' : ''}`, { x: x + 6, y: yB - 74, w: S - 12, d: S - 12, h: 4 + s.pStop * 190, text: pct(s.pStop), delay: animate ? i * 70 : 0 });
    box(`tile ${isStop ? 'endtile' : right ? 'ans' : 'wrong'}`, { x, y: yB, h: isStop ? 30 : 16, text: esc(label(s.tok)), delay: animate ? i * 70 : 0, rise: animate ? 90 : 0 });
  });
  gate(x0 + k * P, yB + S + 10, 150);
  bill('should stop here', x0 + k * P + S / 2, yB + S + 10, 168, 'gold');
  if (!gen.stopped) bill(`never stopped: cut off at ${MAX_NEW} tokens`, x0 + steps.length * P - 20, yB + 20, 60, 'warn');
  readout(parsed, gen);
}

function readout(parsed, gen) {
  const { row } = parsed, k = row.answer.length, at = gen.steps[k];
  const right = row.answer.every((c, i) => gen.out[i] === c), exact = right && gen.stopped && gen.out.length === k;
  const ans = row.answer.map(label).join('');
  const where = at ? `At the right place, after <b>${ans}</b>, it gave stopping a <b class="${at.pStop > .5 ? 'good' : 'bad'}">${pct(at.pStop)}</b> chance` : '';
  const verdict = exact ? '<b class="good">Right answer, and it stopped exactly there.</b>'
    : right && gen.stopped ? `<b class="bad">Right letters, then it kept going</b> for ${gen.out.length - k} more before stopping.`
    : right ? `<b class="bad">Right letters, then it rambled</b> until it was cut off at ${MAX_NEW} tokens.`
    : gen.stopped && gen.out.length < k ? '<b class="bad">It stopped too early.</b>' : '<b class="bad">Wrong letters.</b>';
  $('readout').innerHTML = `${liveGen ? `<span class="muted">Live adapter, step ${liveGen.step}. </span>` : ''}${verdict} ${where}${where ? '.' : ''} <span class="muted">Setup: ${NAMES[policy]}.</span>`;
}

// ---------- state ----------
function update({ animate = true } = {}) {
  const parsed = parseWord($('word').value);
  if (parsed.error) { $('msg').textContent = parsed.error; return; }
  $('msg').textContent = parsed.trimmed ? `Using the first six different letters: ${parsed.word}.` : '';
  current = parsed;
  const gen = liveGen ? liveGen.gen : generateWithStop(models[policy], parsed.row.prompt);
  render(parsed, gen, { animate });
  table();
}

function table() {
  const rows = Object.keys(NAMES).map(p => ({ p, s: res.summary.find(s => s.eosInPretraining && s.policy === p) }));
  $('table').innerHTML = `<table><thead><tr><th>Setup</th><th class="n">Right</th><th class="n">Stops at all</th><th class="n">Loss</th></tr></thead><tbody>${rows.map(({ p, s }) => `<tr class="${p === policy ? 'sel' : ''}"><td>${NAMES[p]}</td><td class="n">${pct1(s.exact)}</td><td class="n">${pct1(s.stop)}</td><td class="n">${s.finalLoss.toFixed(2)}</td></tr>`).join('')}</tbody></table>`;
}

function chart() {
  const Wd = 520, H = 220, L = 40, R = 12, T = 12, B = 32, xs = s => L + Math.sqrt(s / 600) * (Wd - L - R), ys = v => T + (1 - v) * (H - T - B);
  let g = '';
  for (const v of [0, .5, 1]) g += `<line x1="${L}" x2="${Wd - R}" y1="${ys(v)}" y2="${ys(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${ys(v) + 4}" text-anchor="end">${v * 100}%</text>`;
  for (const s of [0, 25, 100, 300, 600]) g += `<text x="${xs(s)}" y="${H - 12}" text-anchor="middle">${s}</text>`;
  g += `<text x="${(Wd + L) / 2}" y="${H}" text-anchor="middle">fine-tuning step (square-root scale)</text>`;
  const line = (key, color) => liveCurve.length ? `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${liveCurve.map(c => xs(c.step) + ',' + ys(c[key])).join(' ')}"/>` + `<circle cx="${xs(liveCurve.at(-1).step)}" cy="${ys(liveCurve.at(-1)[key])}" r="4" fill="${color}"/>` : '';
  g += line('stop', 'var(--accent)') + line('exact', 'var(--gold)');
  const last = liveCurve.at(-1);
  $('chart').innerHTML = `<svg viewBox="0 0 ${Wd} ${H + 6}" role="img" aria-label="Stop rate and exact-answer rate during live fine-tuning">${g}</svg>
    <p class="muted"><span style="color:var(--accent)">■</span> stops at all ${last ? pct(last.stop) : '–'} &nbsp; <span style="color:var(--gold)">■</span> right and stops there ${last ? pct(last.exact) : '–'}</p>`;
}

// ---------- live training ----------
function startTraining() {
  if (!current) return;
  if (worker) { worker.postMessage({ type: 'stop' }); worker.terminate(); worker = null; }
  try { worker = new Worker(new URL('./studio-worker.mjs', import.meta.url), { type: 'module' }); }
  catch { $('msg').textContent = 'This browser cannot run module workers, so live training is unavailable. The trained results below still work.'; return; }
  liveCurve = []; liveGen = { step: 0, gen: generateWithStop(models[policy], current.row.prompt) }; chart();
  $('train').textContent = 'Stop'; $('live-status').textContent = 'starting…';
  const p0 = policy;
  worker.onmessage = ({ data }) => {
    if (data.type === 'checkpoint') {
      liveCurve.push(data); liveGen = { step: data.step, gen: data.gen }; chart();
      $('live-status').textContent = `step ${data.step} of 600 · ${(data.ms / 1000).toFixed(0)} s · ${NAMES[p0]}`;
      update({ animate: false });
    } else if (data.type === 'done' || data.type === 'stopped') {
      $('live-status').textContent = `${data.type === 'done' ? 'finished' : 'stopped'} at step ${liveCurve.at(-1)?.step ?? 0} · ${NAMES[p0]}`;
      $('train').textContent = 'Fine-tune live'; worker?.terminate(); worker = null;
    }
  };
  worker.onerror = e => { $('msg').textContent = 'Live training failed in this browser: ' + (e.message || 'unknown error'); $('train').textContent = 'Fine-tune live'; worker = null; };
  worker.postMessage({ type: 'train', policy, prompt: current.row.prompt });
}
$('train').onclick = () => { if (worker) { worker.postMessage({ type: 'stop' }); } else startTraining(); };
$('reset').onclick = () => { if (worker) { worker.terminate(); worker = null; $('train').textContent = 'Fine-tune live'; } liveGen = null; $('live-status').textContent = liveCurve.length ? 'showing the fully trained adapter' : 'not started'; update(); };

// ---------- controls ----------
document.querySelectorAll('#policy button').forEach(btn => btn.onclick = () => {
  policy = btn.dataset.p;
  document.querySelectorAll('#policy button').forEach(b => b.setAttribute('aria-checked', b === btn));
  if (worker) { worker.terminate(); worker = null; $('train').textContent = 'Fine-tune live'; $('live-status').textContent = 'stopped: setup changed'; }
  liveGen = null; update();
});
let typing; $('word').oninput = () => { clearTimeout(typing); typing = setTimeout(() => { liveGen = liveGen && null; update(); }, 250); };
$('word').onkeydown = e => { if (e.key === 'Enter') update(); };

// orbit
const view = { rx: 58, rz: -32 };
function applyView() {
  world.style.setProperty('--rx', view.rx + 'deg'); world.style.setProperty('--rz', view.rz + 'deg');
  const k = Math.min(1, stage.clientWidth / 1080) * (stage.clientWidth < 600 ? 1.08 : 1);
  world.style.setProperty('--k', k.toFixed(3));
}
let drag = null;
stage.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, rx: view.rx, rz: view.rz }; stage.setPointerCapture(e.pointerId); stage.classList.add('dragging'); });
stage.addEventListener('pointermove', e => { if (!drag) return; view.rz = Math.max(-85, Math.min(25, drag.rz + (e.clientX - drag.x) * 0.25)); view.rx = Math.max(20, Math.min(78, drag.rx - (e.clientY - drag.y) * 0.2)); applyView(); });
const endDrag = () => { drag = null; stage.classList.remove('dragging'); };
stage.addEventListener('pointerup', endDrag); stage.addEventListener('pointercancel', endDrag);
stage.addEventListener('dblclick', () => { view.rx = 58; view.rz = -32; applyView(); });
addEventListener('resize', applyView);

// ---------- start ----------
try {
  [W, res] = await Promise.all(['weights.json', 'results.json'].map(f => fetch(f).then(r => { if (!r.ok) throw new Error(f + ' ' + r.status); return r.json(); })));
  const base = unpack(W.base);
  for (const [p, a] of Object.entries(W.adapters)) models[p] = modelFrom(W, base, unpack(a));
  applyView(); chart(); update();
} catch (e) {
  $('msg').textContent = `Could not load the model files (${e.message}). Open this page through a web server, e.g. npm run demo, not as a file.`;
}
