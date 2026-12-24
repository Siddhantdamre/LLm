// Reads the notebook's public training set through the Hugging Face viewer API and records only summary numbers.
// Usage: node bench/dataset_lengths.mjs    (about a minute, needs internet). Writes docs/dataset.json.
import { writeFileSync } from 'node:fs';
const NAME = 'aboonaji/wiki_medical_terms_llam2_format', url = o => `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent(NAME)}&config=default&split=train&offset=${o}&length=100`;
const page = async o => { for (let k = 0; ; k++) try { const r = await fetch(url(o), { signal: AbortSignal.timeout(20000) }); if (!r.ok) throw Error('HTTP ' + r.status); return await r.json(); } catch (e) { if (k === 5) throw e; await new Promise(f => setTimeout(f, 3000 * (k + 1))); } };
const total = (await page(0)).num_rows_total, offsets = Array.from({ length: Math.ceil(total / 100) }, (_, i) => i * 100), chars = []; let end = 0;
await Promise.all([1, 2, 3].map(async () => { for (let o; (o = offsets.shift()) !== undefined;) for (const { row } of (await page(o)).rows) { chars.push(row.text.length); if (/<\/s>\s*$/.test(row.text)) end++; } }));
if (chars.length !== total) throw Error(`read ${chars.length} of ${total} rows`);
chars.sort((a, b) => a - b); const share = n => +(chars.filter(c => c > n).length / total).toFixed(4);
const out = { dataset: NAME, read: new Date().toISOString().slice(0, 10), rows: total, rowsEndingWithEndToken: end, medianChars: chars[total >> 1], shareOver4096Chars: share(4096), shareOver6144Chars: share(6144), note: '1,024 tokens is roughly 4,096 characters at 4 characters per token. Tokens were not counted.' };
writeFileSync('docs/dataset.json', JSON.stringify(out, null, 1)); console.log(out);
