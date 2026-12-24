"""Check one training batch before paying for a fine-tuning run: does any label teach the model to stop?

    from preflight import check_stop_labels
    check_stop_labels(next(iter(trainer.get_train_dataloader())), tokenizer.eos_token_id)
    trainer.train()

Works on anything with "input_ids" and "labels": lists, NumPy arrays or PyTorch tensors. Standard library only.
"""


def stop_label_share(batch, eos_id):
    """Share of rows in which at least one supervised label is the end-of-sequence token."""
    rows = batch["labels"].tolist() if hasattr(batch["labels"], "tolist") else batch["labels"]
    if not rows:
        raise ValueError("empty batch")
    return sum(eos_id in row for row in rows) / len(rows)


def check_stop_labels(batch, eos_id, minimum=0.9):
    share = stop_label_share(batch, eos_id)
    if share >= minimum:
        return share
    ids = batch["input_ids"].tolist() if hasattr(batch["input_ids"], "tolist") else batch["input_ids"]
    present = sum(eos_id in row for row in ids) / len(ids)
    cause = (
        "The token is in the inputs but masked in the labels: is pad_token the same as eos_token?"
        if present > share
        else "The token is missing from the inputs too: are rows being truncated, or is it never appended?"
    )
    raise ValueError(f"Only {share:.0%} of rows teach the model to stop (wanted {minimum:.0%}). {cause}")
