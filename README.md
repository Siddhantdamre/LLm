# The fine-tuning line that teaches a model to ramble

[![CI](https://github.com/Siddhantdamre/LLm/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddhantdamre/LLm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

My 2024 notebook fine-tunes Llama 2 on medical definitions. It contains this line:

```python
tokenizer.pad_token = tokenizer.eos_token
```

With the default collator, that line **removes the end-of-answer signal from every training example**. The collator hides padding from the loss by blanking each label equal to the pad token ([source](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/data/data_collator.py#L822-L825)), and now the real end token is equal to it too.

To measure what that does, I wrote a small transformer with LoRA from scratch and fine-tuned it four ways:

| how the training labels were built | right answer, ends where it should | right letters, ignoring the ending | final loss |
|---|---|---|---|
| **pad token = end token (the notebook)** | **2.3%** | 85.6% | 1.32 |
| **separate pad token (fixed)** | **92.9%** | 92.9% | 1.19 |
| pad token = end token, nothing masked | 87.7% | 87.7% | 0.88 |
| separate pad token, long rows cut off | 63.3% | 63.7% | 1.29 |

*Unseen prompts, mean of 5 seeds, starting from a model that already knew how to stop. Source: [`docs/results.json`](docs/results.json).*

## What I learned

**The model forgets how to stop within 25 steps.** Before fine-tuning it ended 99.9% of its answers. After 25 steps with the notebook's line, 7.0%. By step 600 that recovers to 57.6%, but the stops come late: it writes the right answer and then keeps going.

**So "does it stop?" is the wrong test.** 57.6% looks like half a problem. Checking whether answers end *in the right place* gives 2.3%.

**The loss curve does not say what is wrong.** The broken run's loss is higher, but the two runs average over different tokens, so the numbers are not comparable, and nothing in either curve mentions endings.

**Cut-off rows are a second, separate bug.** TRL 0.12 cuts rows at 1,024 tokens unless told otherwise, and the notebook does not set the limit. I read all 6,861 training rows: each ends with an end token, but 49% are longer than 4,096 characters, which is roughly 1,024 tokens ([`docs/dataset.json`](docs/dataset.json)). In the small model, cutting rows left stopping mostly intact and broke long answers instead: 3.6% right against 98.8% (seed 1, [`docs/breakdown.json`](docs/breakdown.json)).

## Check your own fine-tuning code

**Before you run it:** a linter for notebooks and scripts. It needs Node 22+ and nothing else.

```bash
npm run lint-notebook -- your_notebook.ipynb
```

On my notebook it reports five problems, including `task_type = "CASUAL_LM"`, a typo that PEFT accepts silently.

**Just before training:** [`preflight.py`](preflight.py) inspects one real batch, using only the standard library. It says whether end tokens are being masked or cut off.

```python
from preflight import check_stop_labels
check_stop_labels(next(iter(trainer.get_train_dataloader())), tokenizer.eos_token_id)
trainer.train()
```

## See it in 3D

[`docs/studio.html`](docs/studio.html) is a 3D workbench running the trained model in the browser, with no libraries:

- **Left bench: what the training loss sees.** One padded row, built by the same collator code. Masked labels sink to glass; the end-of-answer label is gold, and turns red and sinks when the notebook's line hides it.
- **Right bench: what the fine-tuned model writes.** Each output tile stands in front of a glass column showing the model's own probability of stopping at that point, with a gate where it should stop. For `cafe` the notebook's adapter writes the right letters, gives stopping a 6% chance at the gate, and rambles to the 14-token limit; the fixed adapter gives 100% and stops there.
- **Fine-tune live.** A background worker trains a fresh LoRA adapter from the base model with the chosen setup and redraws both benches as it goes, so you can watch the stop signal collapse in the first 25 steps.

Drag to turn the bench. The numbers come from `generateWithStop` in [`docs/studio-core.mjs`](docs/studio-core.mjs), which the tests check against the model's own `generate`.

## Quick start

No Python, GPU, API key or `npm install` needed:

```bash
npm test        # 11 tests, about 25 seconds on an idle laptop
npm run demo    # http://localhost:8080/studio.html : the 3D studio (2D version at /)
npm run bench   # retrain all 40 models, about 8 minutes on a laptop
```

## Predictions

I committed [five predictions](PREDICTIONS.md) before running the benchmark. Two held. Three were wrong:

- **"Stopping falls below 50%."** It ended at 57.6%, because I had not expected late stops.
- **"The loss will not differ by more than 0.05."** It differed by 0.13. Predicting the end token is easy, so including it lowers the average.
- **"Cutting long rows makes the model stop less than half the time on long prompts."** It still stopped 91.8% of the time. The damage was to the answers.

## Limitations

- **The model is tiny:** two layers, about 19,000 weights, and a toy task (replace each letter with the next one). It shows the mechanism. It does not tell you how large the effect is in Llama 2, which has far more practice at stopping.
- **The notebook's saved answer is not proof.** It breaks off at the 300-token limit, but good answers in this dataset are often longer than that.
- **TODO, needs a CUDA GPU:** the corrected Llama 2 run. [`finetune_fixed.py`](finetune_fixed.py) has not been executed. Run `python finetune_fixed.py`; it prints how many of 50 held-out answers end by themselves.
- Results vary by seed. Two of the five starting models had learned their first tasks less well (seeds 4 and 5), and all are included. The fixed setup ranges from 76% to 100%, the notebook's from 0% to 10.5%.
- The linter reads code as text and knows only the patterns listed in [`docs/lint.mjs`](docs/lint.mjs).

## Files

| path | what it is |
|---|---|
| `Copy_of_Fine_Tuning_...ipynb` | the 2024 notebook and its output, with a note at the top |
| `finetune_fixed.py`, `preflight.py` | the corrected script (not run yet) and the batch check |
| `docs/tinylm.mjs` | transformer, LoRA and hand-written gradients, checked against finite differences |
| `docs/task.mjs` | the toy task and the four labelling setups |
| `docs/index.html` | the demo page |
| `llm_engineering-main.zip` | course material by Ed Donner (MIT licence), not my work |

## License

MIT
