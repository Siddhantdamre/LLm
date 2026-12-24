// Static checks for a Hugging Face fine-tuning notebook or script. Reads code only; runs nothing.
export const sourceOf = (text, name = '') => (name.endsWith('.ipynb')
  ? JSON.parse(text).cells.filter(c => c.cell_type === 'code').map(c => [].concat(c.source).join('')).join('\n')
  : text).split('\n').map(l => l.replace(/(^|\s)#.*$/, '')).join('\n');

const PEFT_TASKS = ['CAUSAL_LM', 'SEQ_CLS', 'SEQ_2_SEQ_LM', 'TOKEN_CLS', 'QUESTION_ANS', 'FEATURE_EXTRACTION'];
export function lint(code) {
  const out = [], add = (id, level, found, why, fix) => out.push({ id, level, found, why, fix });
  const trains = /\b(SFTTrainer|Trainer)\s*\(/.test(code), pad = /^.*\bpad_token(?:_id)?\s*=\s*[\w.]*\beos_token(?:_id)?\b.*$/m.exec(code);
  if (trains && pad && !/data_collator\s*=/.test(code)) add('pad-is-eos', 'error', pad[0].trim(),
    'The default causal-LM collator sets every label equal to the pad token to -100. With pad = eos that includes the real end-of-answer token, so the model gets no training signal to stop.',
    'Use a different pad token (for Llama 2: tokenizer.pad_token = tokenizer.unk_token), or a collator that masks by attention mask.');
  if (/\bSFTTrainer\s*\(/.test(code) && !/max_seq_length\s*=|SFTConfig\([^)]*\bmax_length\s*=/.test(code)) add('silent-truncation', 'warning', 'SFTTrainer(...) without max_seq_length',
    'TRL 0.12 then cuts every row at 1,024 tokens (or the model limit if smaller). A row that is cut loses the rest of its answer and its end token, whatever the pad token is.',
    'Set max_seq_length on purpose, and drop or split rows that do not fit.');
  const task = /task_type\s*=\s*["'](\w+)["']/.exec(code);
  if (task && !PEFT_TASKS.includes(task[1])) add('peft-task-type', 'warning', task[0],
    'Not a PEFT task type. PEFT does not raise an error: it falls back to the generic PeftModel wrapper.', 'task_type = "CAUSAL_LM"');
  if (/["']<s>/.test(code) && /pipeline\s*\(/.test(code)) add('double-bos', 'warning', 'a prompt that starts with "<s>"',
    'Llama tokenizers add <s> themselves, so the prompt is likely to start with two.', 'Leave <s> out of the string, or pass add_special_tokens=False.');
  if (trains && !/eval_dataset\s*=/.test(code)) add('no-eval', 'note', 'no eval_dataset', 'Training loss is the only number reported, and it does not show whether answers end.', 'Hold out rows, and measure how many generations end by themselves.');
  return out;
}
