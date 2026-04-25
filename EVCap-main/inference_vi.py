"""
EVCap Inference Script - Vietnamese (VinALLaMA-7B)
Generate Vietnamese captions for images using trained EVCap model.
FINAL VERSION - Uses correct Vietnamese external memory
"""
import os
import sys
import torch
import argparse
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from collections import OrderedDict

# Fix Windows encoding + cache on D:
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

from models.evcap import EVCap


def preprocess_image(img_path):
    img = Image.open(img_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        )
    ])
    return transform(img).unsqueeze(0)


@torch.no_grad()
def generate_caption(model, image_path, device, beam_width=5, primer="Trong bức ảnh,"):
    tokenizer = model.llama_tokenizer

    image = preprocess_image(image_path).to(device).bfloat16()

    qform_all_proj, atts_qform_all_proj = model.encode_img(image)

    prompt_embeds, atts_prompt = model.prompt_wrap(
        qform_all_proj, atts_qform_all_proj, model.prompt_list
    )

    tokenizer.padding_side = "right"
    batch_size = qform_all_proj.shape[0]
    bos = torch.ones([batch_size, 1], device=device) * tokenizer.bos_token_id
    bos = bos.long()
    bos_embeds = model.llama_model.model.embed_tokens(bos)

    # Caption priming: thêm câu mồi để model không sinh \n ngay
    if primer:
        primer_ids = tokenizer(primer, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        primer_embeds = model.llama_model.model.embed_tokens(primer_ids)
        embeddings = torch.cat([bos_embeds, prompt_embeds, primer_embeds], dim=1)
    else:
        embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)

    attention_mask = torch.ones(embeddings.shape[:2], device=device, dtype=torch.long)
    
    outputs = model.llama_model.generate(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        max_new_tokens=80,
        num_beams=3,           
        do_sample=False,  
        repetition_penalty=1.5,
        no_repeat_ngram_size=3,
        length_penalty=1.0,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.encode('\n')[-1]],
        pad_token_id=tokenizer.pad_token_id,
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    # Ghép câu mồi + phần model gen
    if primer:
        caption = primer + " " + generated_text
    else:
        caption = generated_text
    return caption


import random
def set_seed(seed=42):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description='EVCap Vietnamese Inference')
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to trained .pt checkpoint')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--beam_width', type=int, default=3)
    parser.add_argument('--llm_model', type=str, default='vilm/vinallama-7b-chat')
    parser.add_argument('--num_query_token_txt', type=int, default=8)
    parser.add_argument('--topn', type=int, default=9)
    args = parser.parse_args()
    
    set_seed(42)

    print(f"=" * 60)
    print(f"EVCap Vietnamese Inference")
    print(f"=" * 60)
    print(f"Image: {args.image}")
    print(f"LLM: {args.llm_model}")
    print(f"Checkpoint: {args.checkpoint}")
    print()

    if not os.path.exists(args.image):
        print(f"ERROR: Image not found: {args.image}")
        return

    print("Loading model...")
    model = EVCap(
        ext_path='ext_data/ext_memory_viic.pkl',   # Vietnamese memory (NOT lvis.pkl!)
        vit_model="eva_clip_g",
        q_former_model="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        freeze_qformer=True,
        num_query_token=32,
        num_query_token_txt=args.num_query_token_txt,
        topn=args.topn,
        llama_model=args.llm_model,
        prompt_path="prompts/prompt_evcap_vi.txt",
        prompt_template='###Human: {} ###Assistant: ',
        max_txt_len=128,
        end_sym='\n',
        low_resource=True,
        device_8bit=0,
    )

    # Load trained checkpoint
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Loading checkpoint: {args.checkpoint}")
        state_dict = torch.load(args.checkpoint, map_location=args.device)['model']
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)
        print("Checkpoint loaded!")
    else:
        print("WARNING: No checkpoint - model is untrained, output will be noise")

    model.visual_encoder.bfloat16()
    model.ln_vision.bfloat16()
    model.Qformer.bfloat16()
    model.Qformer_txt.bfloat16()
    model.llama_proj.bfloat16()
    model.query_tokens.data = model.query_tokens.data.bfloat16()
    model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
    model.to(args.device)
    model.eval()

    print("\nGenerating Vietnamese caption...")
    caption = generate_caption(model, args.image, args.device, args.beam_width)

    print(f"\n{'=' * 60}")
    print(f"Caption: {caption}")
    print(f"{'=' * 60}")
    
    # Tự động mở ảnh gốc ghép lên màn hình Desktop
    try:
        img = Image.open(args.image)
        img.show()
    except Exception as e:
        print(f"Không thể mở popup ảnh: {e}")


if __name__ == '__main__':
    main()
