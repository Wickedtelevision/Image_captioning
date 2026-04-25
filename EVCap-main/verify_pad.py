"""
Verify: Does the pad_token change affect training labels?
Compare old (pad=eos) vs new (pad=native) behavior.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from transformers import AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained('vilm/vinallama-7b-chat')
print("=== NATIVE tokenizer ===")
print(f"pad_token: {repr(tok.pad_token)} id={tok.pad_token_id}")

# Simulate batch with 2 captions of different length (like training)
captions = [
    "Người đàn ông đang đánh tennis ngoài sân.\n",
    "Chó.\n",
]

# === Test 1: NEW behavior (pad=native </s> id=2) ===
print("\n--- NEW: pad_token = </s> (id=2) ---")
batch_new = tok(captions, return_tensors='pt', add_special_tokens=False,
                padding='longest', truncation=True, max_length=128)
targets_new = batch_new.input_ids.masked_fill(
    batch_new.input_ids == tok.pad_token_id, -100)
for i in range(2):
    print(f"  [{i}] IDs:     {batch_new.input_ids[i].tolist()}")
    print(f"  [{i}] Targets: {targets_new[i].tolist()}")
    print(f"  [{i}] Mask:    {batch_new.attention_mask[i].tolist()}")

# === Test 2: OLD behavior (pad=eos <|im_end|> id=46303) ===
tok.pad_token = tok.eos_token
print(f"\n--- OLD: pad_token = eos = {repr(tok.pad_token)} (id={tok.pad_token_id}) ---")
batch_old = tok(captions, return_tensors='pt', add_special_tokens=False,
                padding='longest', truncation=True, max_length=128)
targets_old = batch_old.input_ids.masked_fill(
    batch_old.input_ids == tok.pad_token_id, -100)
for i in range(2):
    print(f"  [{i}] IDs:     {batch_old.input_ids[i].tolist()}")
    print(f"  [{i}] Targets: {targets_old[i].tolist()}")
    print(f"  [{i}] Mask:    {batch_old.attention_mask[i].tolist()}")

# Compare
print("\n=== COMPARISON ===")
print("Same labels?", torch.equal(targets_new, targets_old))
print("Diff positions:")
for i in range(2):
    for j in range(batch_new.input_ids.shape[1]):
        if j < batch_old.input_ids.shape[1]:
            if targets_new[i][j].item() != targets_old[i][j].item():
                print(f"  [{i}][{j}]: new={targets_new[i][j].item()}, old={targets_old[i][j].item()}")
