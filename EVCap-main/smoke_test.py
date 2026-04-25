"""
Smoke test: Verify everything works before the real training run.
Tests: imports, dataset loading, model loading, one forward pass, VRAM check.
"""
import os, sys, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
print("=" * 60)
print("SMOKE TEST - EVCap Vietnamese Training")
print("=" * 60)

# 1. Dataset
print("\n[1/6] Loading dataset...")
from dataset.viic_dataset import ViICDataset
dataset = ViICDataset(data_root='Uit-Vilc/dataset', split='train', unique_per_image=True)
sample = dataset[0]
print(f"  OK - {len(dataset)} samples, sample keys: {list(sample.keys())}")
print(f"  Image shape: {sample['image'].shape}, Caption: {sample['text_input'][:50]}...")

# 2. Model
print("\n[2/6] Loading model (this takes ~2-3 min)...")
t0 = time.time()
from models.evcap import EVCap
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
    low_resource=False, device_8bit=0,
)
print(f"  Model loaded in {time.time()-t0:.1f}s")

# 3. Check tokenizer
print("\n[3/6] Tokenizer check...")
tok = model.llama_tokenizer
print(f"  pad_token: {repr(tok.pad_token)} (id={tok.pad_token_id})")
print(f"  eos_token: {repr(tok.eos_token)} (id={tok.eos_token_id})")
print(f"  bos_token: {repr(tok.bos_token)} (id={tok.bos_token_id})")
assert tok.pad_token_id != tok.eos_token_id, "FAIL: pad_token should NOT equal eos_token for VinALLaMA!"
print(f"  OK - pad ≠ eos ✓")

# 4. Convert to bfloat16 + move to GPU
print("\n[4/6] Moving to GPU with bfloat16...")
model.visual_encoder.bfloat16()
model.Qformer.bfloat16()
model.Qformer_txt.bfloat16()
model.llama_proj.bfloat16()
model.query_tokens.data = model.query_tokens.data.bfloat16()
model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
model.to('cuda:0')

# Offload ViT
model.visual_encoder.to('cpu')
model.ln_vision.to('cpu')
torch.cuda.empty_cache()

vram_mb = torch.cuda.memory_allocated('cuda:0') / (1024**2)
print(f"  VRAM after offload: {vram_mb:.0f} MB")

# 5. Trainable params
print("\n[5/6] Trainable parameters...")
trainable = []
for name, p in model.named_parameters():
    if p.requires_grad:
        trainable.append((name, p.numel(), p.dtype, p.device))
for name, num, dtype, device in trainable:
    print(f"  {name}: {num:,} params, {dtype}, {device}")
total_trainable = sum(n for _, n, _, _ in trainable)
print(f"  Total trainable: {total_trainable:,}")

# 6. Forward pass
print("\n[6/6] Test forward pass...")
from torch.utils.data import DataLoader
dl = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=True, num_workers=0)
batch = next(iter(dl))
batch['image'] = batch['image'].to('cuda:0').bfloat16()

# Need to set up vit_cache for the test
from PIL import Image as PILImage
model.eval()
model.visual_encoder.to('cuda:0')
model.ln_vision.to('cuda:0')
vit_cache = {}
with torch.no_grad():
    for fn in batch['image_filename']:
        img_path = os.path.join(dataset.img_dir, fn)
        img = PILImage.open(img_path).convert("RGB")
        img_tensor = dataset.transform(img).unsqueeze(0).to('cuda:0').bfloat16()
        image_embeds = model.ln_vision(model.visual_encoder(img_tensor))
        vit_cache[fn] = image_embeds.squeeze(0).cpu()
model.visual_encoder.to('cpu')
model.ln_vision.to('cpu')
torch.cuda.empty_cache()
model._vit_cache = vit_cache
model.train()

output = model(batch)
loss = output['loss']
print(f"  Loss: {loss.item():.4f}")
loss.backward()
print(f"  Backward: OK")

# Check gradients
for name, p in model.named_parameters():
    if p.requires_grad and p.grad is not None:
        grad_norm = p.grad.norm().item()
        print(f"  Grad norm {name}: {grad_norm:.6f}")

vram_peak = torch.cuda.max_memory_allocated('cuda:0') / (1024**2)
print(f"\n  Peak VRAM: {vram_peak:.0f} MB")

if vram_peak > 7500:
    print("  ⚠ WARNING: VRAM usage is high! Risk of OOM.")
elif vram_peak > 6500:
    print("  ⚡ VRAM usage is moderate. Should be fine.")
else:
    print("  ✅ VRAM usage is comfortable.")

print("\n" + "=" * 60)
print("SMOKE TEST PASSED! Ready to train.")
print("=" * 60)
print(f"\nRun training with:")
print(f"  python train_evcap_vi.py --epochs 20")
