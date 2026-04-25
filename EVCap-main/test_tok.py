import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('vilm/vinallama-7b-chat')
print("eos_token_id:", tokenizer.eos_token_id)
print("encode newline:", tokenizer.encode('\n'))
print("encode newline[-1]:", tokenizer.encode('\n')[-1])
