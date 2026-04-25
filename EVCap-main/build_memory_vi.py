import os
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
import pickle
from collections import OrderedDict
from dataset.viic_dataset import ViICDataset
from models.evcap import EVCap
from tqdm import tqdm

def main():
    print("Initializing model...")
    model = EVCap(
        ext_path='ext_data/ext_memory_lvis.pkl', # Dummy for init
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
        end_sym='\n',
        low_resource=True,
    )
    
    ckpt = "checkpoints_vi/019.pt"
    print(f"Loading checkpoint {ckpt}...")
    state_dict = torch.load(ckpt, map_location="cuda:0")['model']
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=False)
    
    model.Qformer.bfloat16()
    model.query_tokens.data = model.query_tokens.data.bfloat16()
    model.to("cuda:0")
    model.eval()

    print("Loading ViIC Dataset and ViT Cache...")
    dataset = ViICDataset(data_root='Uit-Vilc/dataset', split='train', unique_per_image=True)
    img_to_caption = {}
    for entry in dataset.image_entries:
        img_to_caption[entry['image_filename']] = entry['captions'][0].strip()

    cache_path = 'Uit-Vilc/dataset/vit_cache_train.pt'
    vit_cache = torch.load(cache_path, map_location='cuda:0')
    
    all_features = []
    all_labels = []

    print("Extracting features for external memory...")
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        query_tokens = model.query_tokens.expand(1, -1, -1)
        for img_filename, image_embeds in tqdm(vit_cache.items(), total=len(vit_cache)):
            if img_filename not in img_to_caption:
                continue
            
            caption = img_to_caption[img_filename]
            
            # image_embeds from cache has shape [N, 1408]. Add batch dim
            image_embeds = image_embeds.bfloat16().unsqueeze(0)
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device="cuda:0")
            
            query_outputs_img = model.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            # shape: [1, 32, 768]
            query_output_img = query_outputs_img.last_hidden_state.squeeze(0).cpu() # [32, 768]
            
            all_features.append(query_output_img)
            # Add caption 32 times (one for each token)
            all_labels.extend([caption] * 32)
            
    print("Concatenating features...")
    ext_base_img = torch.cat(all_features, dim=0)
    print("ext_base_img shape:", ext_base_img.shape) # Expected [N*32, 768]
    print("ext_base_img_id len:", len(all_labels))
    
    save_path = 'ext_data/ext_memory_viic.pkl'
    print(f"Saving to {save_path}...")
    with open(save_path, 'wb') as f:
        pickle.dump((ext_base_img, all_labels), f)
        
    print("Memory built successfully! You can now use it by changing ext_path in trainer/inference scripts.")

if __name__ == '__main__':
    main()
