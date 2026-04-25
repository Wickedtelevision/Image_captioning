"""
EVCap Training Script - Adapted for single GPU RTX 4060 8GB
Sử dụng Vicuna-7B + low_resource mode
"""
import os

# Set cache directories to D: drive - PHẢI đặt trước khi import các thư viện khác
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import DataLoader
import random
import sys
import argparse
import numpy as np
import utils
from optims import LinearWarmupCosineLRScheduler, set_optimizer

from dataset.viic_dataset import ViICDataset
from models.evcap import EVCap


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, cur_epoch, output_dir):
    """
    Save the checkpoint at the current epoch.
    """
    param_grad_dic = {
        k: v.requires_grad for (k, v) in model.named_parameters()
    }
    state_dict = model.state_dict()
    for k in list(state_dict.keys()):
        if k in param_grad_dic.keys() and not param_grad_dic[k]:
            del state_dict[k]
    save_obj = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "epoch": cur_epoch,
    }
    print("Saving checkpoint at epoch {} to {}.".format(cur_epoch, output_dir))
    torch.save(save_obj, output_dir)


def train(dataset, model, args):
    device = torch.device(args.device)
    batch_size = args.bs
    epochs = args.epochs
    accum_grad_iters = args.accum_grad_iters
    output_dir = args.out_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Single GPU - không dùng DistributedDataParallel
    train_dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        num_workers=0  # Windows compatibility
    )
    
    model.train()
    optimizer = set_optimizer(model, init_lr=args.init_lr, weight_decay=0.05)
    scheduler = LinearWarmupCosineLRScheduler(
        optimizer=optimizer,
        max_epoch=epochs,
        iters_per_epoch=len(train_dataloader),
        min_lr=8e-5,
        init_lr=args.init_lr,
        decay_rate=None,
        warmup_start_lr=1e-6,
        warmup_steps=args.warmup_steps,
    )
    
    if args.amp:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    use_amp = scaler is not None
    print('use_amp:', use_amp)
    print(f'Total training steps: {len(train_dataloader) * epochs}')
    print(f'Steps per epoch: {len(train_dataloader)}')

    for epoch in range(epochs):
        print(f"\n>>> Training epoch {epoch}")
        sys.stdout.flush()
        metric_logger = utils.MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
        metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
        metric_logger.update(loss=1000.0)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        print_freq = 50
        header = 'Train Epoch: [{}]'.format(epoch)
        
        for idx, samples in enumerate(metric_logger.log_every(train_dataloader, print_freq, header)):
            samples['image'] = samples['image'].to(device)
            scheduler.step(cur_epoch=epoch, cur_step=idx)
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = model(samples)["loss"]
            
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if (idx + 1) % accum_grad_iters == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
            
            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        print("Averaged stats:", metric_logger.global_avg())

        # Save checkpoint at last epoch (hoặc mỗi epoch nếu muốn)
        if epoch == epochs - 1:
            output_dir_model = os.path.join(output_dir, f"{epoch:03d}.pt")
            save_checkpoint(model, optimizer, epoch, output_dir_model)
    
    return model


def main():
    print('=' * 60)
    print('EVCap Training - Single GPU (RTX 4060 8GB)')
    print('=' * 60)
    print(" # PID :", os.getpid())
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--bs', type=int, default=2, help='Batch size (giảm xuống 2 cho 8GB VRAM)')
    parser.add_argument('--accum_grad_iters', type=int, default=3, help='Gradient accumulation steps (effective BS = bs * accum = 6)')
    parser.add_argument('--device', default='cuda:0', help='GPU device')
    parser.add_argument('--amp', default=True, type=bool, help='Mixed precision training')
    parser.add_argument('--num_query_token_txt', type=int, default=8)
    parser.add_argument('--topn', type=int, default=9)
    parser.add_argument('--init_lr', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=5000)
    parser.add_argument('--disable_random_seed', action='store_true', default=False)
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--data_root', default='Uit-Vilc/dataset', help='UIT-ViIC dataset root')
    parser.add_argument('--llm_model', default='vilm/vinallama-7b-chat', help='LLM model path')
    parser.add_argument('--checkpoint', default='', help='Đường dẫn checkpoint để load (ví dụ: checkpoints/008.pt)')
    args = parser.parse_args()
    
    print(f'args: {vars(args)}')
    
    if not args.disable_random_seed:
        set_seed(args.random_seed)

    # Load dataset
    dataset = ViICDataset(data_root=args.data_root, split='train', unique_per_image=True)
    print(f'Dataset size: {len(dataset)}')

    # Load model với low_resource=True cho 8GB VRAM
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
        prompt_path="prompts/prompt_evcap_vi.txt",
        prompt_template='###Human: {} ###Assistant: ',
        max_txt_len=128,
        end_sym='\n',
        low_resource=True,
        device_8bit=0,
    )
    
    # Load checkpoint nếu có
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f">>> Loading checkpoint from {args.checkpoint}...")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        msg = model.load_state_dict(checkpoint['model'], strict=False)
        print(">>> Checkpoint loaded:", msg)

    # Move trainable parts to GPU (ViT stays on CPU via low_resource)
    model.to(args.device)
    
    train(dataset, model, args)
    print('\nTraining completed!')


if __name__ == '__main__':
    main()
