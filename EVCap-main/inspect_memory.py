import pickle
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
import torch.nn.functional as F

with open('ext_data/ext_memory_lvis.pkl', 'rb') as f:
    ext_base_img, ext_base_img_id = pickle.load(f)

print("ext_base_img:", ext_base_img.shape, ext_base_img.dtype)
print("ext_base_img norm:", ext_base_img.norm(dim=-1).mean())

# Now let's try to pass text "Band_Aid" through the model's tokenizer and see
import os
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

from models.evcap import EVCap
model = EVCap(
    ext_path='ext_data/ext_memory_lvis.pkl',
    llama_model='vilm/vinallama-7b-chat',
    prompt_path="prompts/prompt_evcap_vi.txt",
    prompt_template='###Human: {} ###Assistant: ',
    low_resource=True,
)
model.to("cuda:0")

text = model.bert_tokenizer(["Band_Aid"], padding="longest", truncation=True, max_length=128, return_tensors="pt").to("cuda:0")
with torch.no_grad():
    text_output = model.Qformer_txt.bert(
        text.input_ids,
        attention_mask=text.attention_mask,
        return_dict=True,
    )
cls_feat = text_output.last_hidden_state[:, 0, :]

print("cls_feat shape:", cls_feat.shape)
print("cls normalized norm:", F.normalize(cls_feat, dim=-1).norm(dim=-1))

sim = F.cosine_similarity(cls_feat, ext_base_img[0].to("cuda:0").unsqueeze(0))
print("similarity between Band_Aid cls_feat and ext_base_img[0]:", sim)

text_feat_projected = model.Qformer_txt.bert(
        text.input_ids,
        attention_mask=text.attention_mask,
        return_dict=True,
).last_hidden_state[:, 0, :]
sim2 = F.cosine_similarity(text_feat_projected, ext_base_img[0].to("cuda:0").unsqueeze(0))
print("similarity between Qformer_txt cls_feat and ext_base_img[0]:", sim2)
