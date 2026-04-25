"""
Diagnostic: Check why captions are bad after training.
Tests multiple images, beam widths, and inspects retrieved memory.
"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

import torch
from collections import OrderedDict
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from models.evcap import EVCap
from dataset.viic_dataset import ViICDataset

print("=" * 60)
print("DIAGNOSTIC: Caption quality analysis")
print("=" * 60)

# Load dataset to get ground truth
dataset = ViICDataset(data_root='Uit-Vilc/dataset', split='train', unique_per_image=True)

# Load model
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

# Load best checkpoint
ckpt_path = "checkpoints_vi/best.pt"
print(f"\nLoading checkpoint: {ckpt_path}")
state_dict = torch.load(ckpt_path, map_location='cuda:0')['model']
new_sd = OrderedDict()
for k, v in state_dict.items():
    name = k[7:] if k.startswith('module.') else k
    new_sd[name] = v
msg = model.load_state_dict(new_sd, strict=False)
print(f"Loaded keys: {list(new_sd.keys())}")
print(f"Missing: {msg.missing_keys[:5]}...")
print(f"Unexpected: {msg.unexpected_keys[:5]}...")

model.visual_encoder.bfloat16()
model.ln_vision.bfloat16()
model.Qformer.bfloat16()
model.Qformer_txt.bfloat16()
model.llama_proj.bfloat16()
model.query_tokens.data = model.query_tokens.data.bfloat16()
model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
model.to('cuda:0')
model.eval()

# Check tokenizer
tok = model.llama_tokenizer
print(f"\nTokenizer: pad={repr(tok.pad_token)}({tok.pad_token_id}), eos={repr(tok.eos_token)}({tok.eos_token_id})")

# Helper
transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711])
])

@torch.no_grad()
def test_image(img_path, beam_width=1, show_retrieved=True):
    image = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to('cuda:0').bfloat16()
    
    # Step 1: encode_img (and capture retrieved text)
    qform_all_proj, atts_qform_all_proj = model.encode_img(image)
    
    # Step 2: prompt wrap
    prompt_embeds, atts_prompt = model.prompt_wrap(
        qform_all_proj, atts_qform_all_proj, model.prompt_list
    )
    
    # Step 3: generate
    batch_size = qform_all_proj.shape[0]
    bos = torch.ones([batch_size, 1], device='cuda:0', dtype=torch.long) * tok.bos_token_id
    bos_embeds = model.llama_model.model.embed_tokens(bos)
    
    embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)
    attention_mask = torch.ones(embeddings.shape[:2], device='cuda:0', dtype=torch.long)
    
    # Try both greedy and beam
    for bw in [1, 3, 5]:
        outputs = model.llama_model.generate(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            max_new_tokens=80,
            num_beams=bw,
            do_sample=False,
            repetition_penalty=1.15,
            length_penalty=1.0,
            eos_token_id=[tok.eos_token_id, tok.encode('\n')[-1]],
            pad_token_id=tok.pad_token_id,
        )
        caption = tok.decode(outputs[0], skip_special_tokens=True).strip()
        print(f"  beam={bw}: {caption}")

# Test on multiple images  
test_images = []
for entry in dataset.image_entries[:5]:
    img_path = os.path.join(dataset.img_dir, entry['image_filename'])
    gt_caption = entry['captions'][0]
    test_images.append((img_path, entry['image_filename'], gt_caption))

# Also add the original test image
test_images.insert(0, (
    "Uit-Vilc/dataset/train/images/000000000368.jpg",
    "000000000368.jpg",
    "(user test image - hai cậu bé đá bóng)"
))

print(f"\n{'='*60}")
print(f"Testing {len(test_images)} images:")
print(f"{'='*60}")

for img_path, fname, gt in test_images:
    if not os.path.exists(img_path):
        print(f"\n[SKIP] {fname} - not found")
        continue
    print(f"\n[{fname}]")
    print(f"  Ground truth: {gt}")
    test_image(img_path)

# Also check: what do the query_tokens and llama_proj look like?
print(f"\n{'='*60}")
print(f"Parameter statistics:")
print(f"{'='*60}")
for name, p in model.named_parameters():
    if p.requires_grad:
        print(f"  {name}: mean={p.data.float().mean():.6f}, std={p.data.float().std():.6f}, "
              f"min={p.data.float().min():.6f}, max={p.data.float().max():.6f}")
