import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import torch
import warnings
from models.evcap import EVCap
import os

os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

model = EVCap(
    ext_path='ext_data/ext_memory_lvis.pkl',
    vit_model="eva_clip_g",
    q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
    img_size=224,
    drop_path_rate=0,
    use_grad_checkpoint=False,
    vit_precision="fp16",
    freeze_vit=True,
    freeze_qformer=True,
    num_query_token=32,
    num_query_token_txt=8,
    topn=9,
    llama_model='vilm/vinallama-7b-chat',
    prompt_path="prompts/prompt_evcap_vi.txt",
    prompt_template='###Human: {} ###Assistant: ',
    max_txt_len=128,
    end_sym='\n', # Wait, the generation code uses tokenizer.encode('\n')[-1] for eos_token_id.
    low_resource=True,
    device_8bit=0,
)

ckpt = "checkpoints_vi/019.pt"
print(f"Loading checkpoint: {ckpt}")
state_dict = torch.load(ckpt, map_location="cuda:0")['model']
from collections import OrderedDict
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    name = k[7:] if k.startswith('module.') else k
    new_state_dict[name] = v
model.load_state_dict(new_state_dict, strict=False)

model.visual_encoder.bfloat16()
model.ln_vision.bfloat16()
model.Qformer.bfloat16()
model.Qformer_txt.bfloat16()
model.llama_proj.bfloat16()
model.query_tokens.data = model.query_tokens.data.bfloat16()
model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
model.to("cuda:0")
model.eval()

from inference_vi import preprocess_image
image = preprocess_image("Uit-Vilc/dataset/train/images/000000003488.jpg").to("cuda:0").bfloat16()
qform_all_proj, atts_qform_all_proj = model.encode_img(image)
prompt_embeds, atts_prompt = model.prompt_wrap(qform_all_proj, atts_qform_all_proj, model.prompt_list)

tokenizer = model.llama_tokenizer
tokenizer.padding_side = "right"
batch_size = qform_all_proj.shape[0]
bos = torch.ones([batch_size, 1], device="cuda:0") * tokenizer.bos_token_id
bos = bos.long()
bos_embeds = model.llama_model.model.embed_tokens(bos)
embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)
attention_mask = torch.ones(embeddings.shape[:2], device="cuda:0", dtype=torch.long)

with torch.no_grad():
    outputs = model.llama_model.generate(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        max_new_tokens=80,
        num_beams=3,
        do_sample=False,
        repetition_penalty=1.5,
        length_penalty=1.0,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.encode('\n')[-1]],
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
    )

print("Output tokens:", outputs.sequences[0].tolist())
print("Decoded text:", tokenizer.decode(outputs.sequences[0], skip_special_tokens=False))
print("Decoded text (no special):", tokenizer.decode(outputs.sequences[0], skip_special_tokens=True))
