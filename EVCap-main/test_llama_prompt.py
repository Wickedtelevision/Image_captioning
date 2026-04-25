import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

model_id = 'vilm/vinallama-7b-chat'
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

prompt1 = "###Human: Mô tả bức ảnh này thật chi tiết nhé. ###Assistant:"
p1_tokens = tokenizer(prompt1, return_tensors='pt').to("cuda:0")

print("Prompt 1:")
out1 = model.generate(**p1_tokens, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(out1[0]))

prompt2 = "<|im_start|>user\nMô tả bức ảnh này thật chi tiết nhé.\n<|im_end|>\n<|im_start|>assistant\n"
p2_tokens = tokenizer(prompt2, return_tensors='pt').to("cuda:0")

print("\nPrompt 2:")
out2 = model.generate(**p2_tokens, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(out2[0]))
