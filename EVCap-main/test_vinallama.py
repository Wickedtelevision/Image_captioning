import os
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"

from transformers import AutoTokenizer, LlamaTokenizer

print("Testing VinALLaMA Tokenizer...")
try:
    # VinALLaMA usually uses AutoTokenizer or LlamaTokenizer
    tokenizer = AutoTokenizer.from_pretrained('vilm/vinallama-7b-chat', use_fast=False)
    print("AutoTokenizer Vocab size:", len(tokenizer))
except Exception as e:
    print("AutoTokenizer Error:", e)

try:
    tokenizer2 = LlamaTokenizer.from_pretrained('vilm/vinallama-7b-chat')
    print("LlamaTokenizer Vocab size:", len(tokenizer2))
except Exception as e:
    print("LlamaTokenizer Error:", e)
