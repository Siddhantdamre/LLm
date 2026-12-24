// Usage: node bench/lint.mjs notebook.ipynb [more.py ...]    Exits 1 if any error-level finding is present.
import { readFileSync } from 'node:fs';
import { lint, sourceOf } from '../docs/lint.mjs';
const files = process.argv.slice(2); let bad = false;
if (!files.length) { console.error('usage: npm run lint-notebook -- <notebook.ipynb | script.py>'); process.exit(2); }
for (const f of files) {
  const r = lint(sourceOf(readFileSync(f, 'utf8'), f)); console.log(`${f}: ${r.length ? r.length + ' finding(s)' : 'clean'}`);
  for (const x of r) { console.log(`\n  [${x.level}] ${x.id}: ${x.found}\n    ${x.why}\n    Fix: ${x.fix}`); bad ||= x.level === 'error'; }
}
process.exit(bad ? 1 : 0);
