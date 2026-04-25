"""Batch test: Generate captions for multiple images to assess model quality."""
import os, sys, glob
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

import torch
from collections import OrderedDict
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from models.evcap import EVCap

def load_model(checkpoint_path, device='cuda:0'):
    model = EVCap(
        ext_path='ext_data/ext_memory_viic.pkl',
        vit_model="eva_clip_g",
        q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
        img_size=224, drop_path_rate=0, use_grad_checkpoint=False,
        vit_precision="fp16", freeze_vit=True, freeze_qformer=True,
        num_query_token=32, num_query_token_txt=8, topn=9,
        llama_model='vilm/vinallama-7b-chat',
        prompt_path="prompts/prompt_evcap_vi.txt",
        prompt_template='###Human: {} ###Assistant: ',
        max_txt_len=128, end_sym='\n',
        low_resource=True, device_8bit=0,
    )
    ckpt = torch.load(checkpoint_path, map_location=device)['model']
    model.load_state_dict(ckpt, strict=False)
    model.visual_encoder.bfloat16()
    model.ln_vision.bfloat16()
    model.Qformer.bfloat16()
    model.Qformer_txt.bfloat16()
    model.llama_proj.bfloat16()
    model.query_tokens.data = model.query_tokens.data.bfloat16()
    model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
    model.to(device)
    model.eval()
    return model

@torch.no_grad()
def generate(model, image_path, device='cuda:0', beam_width=3, primer="Trong bức ảnh,"):
    tok = model.llama_tokenizer
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])
    image = transform(Image.open(image_path).convert('RGB')).unsqueeze(0).to(device).bfloat16()
    
    qform, atts = model.encode_img(image)
    prompt_embeds, atts_prompt = model.prompt_wrap(qform, atts, model.prompt_list)
    
    bos = torch.ones([1, 1], device=device, dtype=torch.long) * tok.bos_token_id
    bos_embeds = model.llama_model.model.embed_tokens(bos)
    
    if primer:
        primer_ids = tok(primer, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        primer_embeds = model.llama_model.model.embed_tokens(primer_ids)
        embeddings = torch.cat([bos_embeds, prompt_embeds, primer_embeds], dim=1)
    else:
        embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)
    
    attention_mask = torch.ones(embeddings.shape[:2], device=device, dtype=torch.long)
    
    outputs = model.llama_model.generate(
        inputs_embeds=embeddings, attention_mask=attention_mask,
        max_new_tokens=80, num_beams=beam_width, do_sample=False,
        repetition_penalty=1.5, no_repeat_ngram_size=3, length_penalty=1.0,
        eos_token_id=[tok.eos_token_id, tok.encode('\n')[-1]],
        pad_token_id=tok.pad_token_id,
    )
    
    text = tok.decode(outputs[0], skip_special_tokens=True).strip()
    if primer:
        return primer + " " + text
    return text

# Load ground truth captions for comparison
def load_gt_captions(caption_file, split='train'):
    gt = {}
    with open(caption_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split('\t', 1)
            if len(parts) != 2: continue
            img_fn = os.path.basename(parts[0])
            if img_fn not in gt:
                gt[img_fn] = []
            gt[img_fn].append(parts[1])
    return gt

print("Loading model...")
model = load_model("checkpoints_vi/best.pt")
print("Model loaded!\n")

# Load ground truth
gt_train = load_gt_captions("Uit-Vilc/dataset/train/captions.txt")
gt_test = load_gt_captions("Uit-Vilc/dataset/test/captions.txt")

# Test on TRAIN images (seen during training)
train_images = sorted(glob.glob("Uit-Vilc/dataset/train/images/*.jpg"))[:8]
# Test on TEST images (unseen)
test_images = sorted(glob.glob("Uit-Vilc/dataset/test/images/*.jpg"))[:8]

print("=" * 80)
print("TRAIN SET (images model has seen)")
print("=" * 80)
for img_path in train_images:
    fn = os.path.basename(img_path)
    caption = generate(model, img_path)
    gt_caps = gt_train.get(fn, ["N/A"])
    print(f"\nImage: {fn}")
    print(f"  Generated: {caption}")
    print(f"  GT[0]:     {gt_caps[0]}")

print(f"\n{'=' * 80}")
print("TEST SET (images model has NOT seen)")
print("=" * 80)
for img_path in test_images:
    fn = os.path.basename(img_path)
    caption = generate(model, img_path)
    gt_caps = gt_test.get(fn, ["N/A"])
    print(f"\nImage: {fn}")
    print(f"  Generated: {caption}")
    print(f"  GT[0]:     {gt_caps[0]}")

print(f"\n{'=' * 80}")
print("DONE - Check captions above for quality assessment")
print("=" * 80)
