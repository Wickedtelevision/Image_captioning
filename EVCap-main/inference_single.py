"""
EVCap Inference Script - Generate caption for a single image
Using Vicuna-7B + low_resource mode for RTX 4060 8GB
"""
import os
import sys
import torch
import argparse
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from collections import OrderedDict

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Set cache directories to D: drive
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"

from search import beam_search
from models.evcap import EVCap


def preprocess_image(img_path):
    """Tiền xử lý ảnh: resize, normalize theo chuẩn EVA-CLIP"""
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
def generate_caption(model, image_path, device, beam_width=5):
    """Sinh caption cho 1 ảnh"""
    tokenizer = model.llama_tokenizer
    
    # Tiền xử lý ảnh
    image = preprocess_image(image_path).to(device)
    
    with torch.cuda.amp.autocast(enabled=True):
        # Encode ảnh qua pipeline: ViT -> Q-Former -> Retrieve -> Q-Former_txt -> Projection
        qform_all_proj, atts_qform_all_proj = model.encode_img(image)
        
        # Wrap với prompt template
        prompt_embeds, atts_prompt = model.prompt_wrap(
            qform_all_proj, atts_qform_all_proj, model.prompt_list
        )
        
        # Tạo BOS token embedding
        tokenizer.padding_side = "right"
        batch_size = qform_all_proj.shape[0]
        bos = torch.ones([batch_size, 1], device=device) * tokenizer.bos_token_id
        bos = bos.long()
        bos_embeds = model.llama_model.model.embed_tokens(bos)
        
        # Nối: [BOS] + [prompt + image embeddings]
        embeddings = torch.cat([bos_embeds, prompt_embeds], dim=1)
        
        # Beam search sinh caption
        sentence = beam_search(
            embeddings=embeddings,
            tokenizer=tokenizer,
            beam_width=beam_width,
            model=model.llama_model
        )
        caption = sentence[0]
    
    return caption


def main():
    parser = argparse.ArgumentParser(description='EVCap Inference - Single Image Caption')
    parser.add_argument('--image', type=str, required=True, help='Đường dẫn tới ảnh cần sinh caption')
    parser.add_argument('--checkpoint', type=str, default=None, help='Đường dẫn tới checkpoint đã train (file .pt)')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device (cuda:0 hoặc cpu)')
    parser.add_argument('--beam_width', type=int, default=5, help='Beam width cho beam search')
    parser.add_argument('--llm_model', type=str, default='lmsys/vicuna-7b-v1.3', help='Đường dẫn model LLM')
    parser.add_argument('--num_query_token_txt', type=int, default=8)
    parser.add_argument('--topn', type=int, default=9)
    args = parser.parse_args()
    
    print(f"=" * 60)
    print(f"EVCap Inference")
    print(f"=" * 60)
    print(f"Image: {args.image}")
    print(f"LLM: {args.llm_model}")
    print(f"Device: {args.device}")
    print(f"Beam width: {args.beam_width}")
    print()
    
    # Kiểm tra file ảnh tồn tại
    if not os.path.exists(args.image):
        print(f"ERROR: Không tìm thấy ảnh: {args.image}")
        return
    
    # Load model
    print("Loading model...")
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
        num_query_token_txt=args.num_query_token_txt,
        topn=args.topn,
        llama_model=args.llm_model,
        prompt_path="prompts/prompt_evcap.txt",
        prompt_template='###Human: {} ###Assistant: ',
        max_txt_len=128,
        end_sym='\n',
        low_resource=True,   # ViT chuyển sang CPU để tiết kiệm VRAM
        device_8bit=0,        # LLM load 8-bit trên GPU 0
    )
    
    # Load checkpoint nếu có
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
        print("WARNING: Không có checkpoint - model chưa được train, caption có thể không chính xác")
    
    model.to(args.device)
    model.eval()
    
    # Sinh caption
    print("\nGenerating caption...")
    caption = generate_caption(model, args.image, args.device, args.beam_width)
    
    print(f"\n{'=' * 60}")
    print(f"Caption: {caption}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
