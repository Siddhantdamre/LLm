"""The notebook's fine-tuning run with its stop-token bugs fixed.

NOT RUN YET: it needs a CUDA GPU (the notebook used Colab). No result in this repository comes from this script.

    pip install torch accelerate peft==0.13.2 bitsandbytes transformers==4.46.3 trl==0.12.0 datasets
    python finetune_fixed.py            # fine-tune, then report how many answers end by themselves
"""
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from preflight import check_stop_labels

BASE, DATA, MAX_TOKENS, HELD_OUT = "aboonaji/llama2finetune-v2", "aboonaji/wiki_medical_terms_llam2_format", 1024, 50

tokenizer = AutoTokenizer.from_pretrained(BASE)
tokenizer.pad_token = tokenizer.unk_token  # was eos_token, which removed every end-of-answer label
tokenizer.padding_side = "right"

rows = load_dataset(DATA, split="train")
rows = rows.map(lambda r: {"text": r["text"].removeprefix("<s>")})  # the tokenizer adds <s> itself
rows = rows.filter(lambda r: len(tokenizer(r["text"]).input_ids) <= MAX_TOKENS)  # a cut row loses the rest of its answer
split = rows.train_test_split(test_size=HELD_OUT, seed=0)

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"),
)
model.config.use_cache = False

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(output_dir="results", per_device_train_batch_size=4, max_steps=100, max_seq_length=MAX_TOKENS,
                   dataset_text_field="text", report_to="none"),
    train_dataset=split["train"],
    eval_dataset=split["test"],
    processing_class=tokenizer,
    peft_config=LoraConfig(task_type="CAUSAL_LM", r=64, lora_alpha=16, lora_dropout=0.1),
)
check_stop_labels(next(iter(trainer.get_train_dataloader())), tokenizer.eos_token_id)
trainer.train()

model.config.use_cache = True
stopped = 0
for row in split["test"]:
    prompt = tokenizer(row["text"].split("[/INST]")[0] + "[/INST]", return_tensors="pt").to(model.device)
    answer = trainer.model.generate(**prompt, max_new_tokens=MAX_TOKENS, do_sample=False)[0, prompt.input_ids.shape[1]:]
    stopped += tokenizer.eos_token_id in answer.tolist()
print(f"{stopped} of {HELD_OUT} held-out answers ended by themselves")
