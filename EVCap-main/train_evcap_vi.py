"""
EVCap Training Script - Vietnamese (VinALLaMA-7B + UIT-ViIC)
Adapted for single GPU RTX 4060 8GB
FINAL VERSION - Thoroughly reviewed and improved
"""
import os
import sys
import time

# Fix Windows encoding + Set cache to D: drive
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')
os.environ["HF_HOME"] = "D:\\AI_Cache\\huggingface"
os.environ["TORCH_HOME"] = "D:\\AI_Cache\\torch"
os.environ["TRANSFORMERS_CACHE"] = "D:\\AI_Cache\\huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import DataLoader
import random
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


def save_checkpoint(model, optimizer, cur_epoch, output_dir, best_loss=None):
    param_grad_dic = {
        k: v.requires_grad for (k, v) in model.named_parameters()
    }
    state_dict = model.state_dict()
    # Lọc bỏ: (1) frozen params, (2) bitsandbytes 4-bit metadata (chiếm ~370MB thừa)
    quant_keywords = ['absmax', 'quant_map', 'quant_state', 'nested', 'bitsandbytes']
    for k in list(state_dict.keys()):
        is_frozen = k in param_grad_dic and not param_grad_dic[k]
        is_quant = any(qk in k for qk in quant_keywords)
        if is_frozen or is_quant:
            del state_dict[k]
    save_obj = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "epoch": cur_epoch,
    }
    if best_loss is not None:
        save_obj["best_loss"] = best_loss
    print("Saving checkpoint at epoch {} to {}.".format(cur_epoch, output_dir))
    torch.save(save_obj, output_dir)


def train(dataset, model, args):
    device = torch.device(args.device)
    batch_size = args.bs
    epochs = args.epochs
    accum_grad_iters = args.accum_grad_iters
    output_dir = args.out_dir
    os.makedirs(output_dir, exist_ok=True)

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
        min_lr=args.min_lr,
        init_lr=args.init_lr,
        decay_rate=None,
        warmup_start_lr=1e-6,
        warmup_steps=args.warmup_steps,
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    best_loss = float('inf')
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(ckpt['model'], strict=False)
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        if 'best_loss' in ckpt:
            best_loss = ckpt['best_loss']
        print(f"Resumed! Starting from epoch {start_epoch}")

    total_steps = len(train_dataloader) * (epochs - start_epoch)
    print(f'\n{"="*60}')
    print(f'Training Configuration:')
    print(f'  Batch size: {batch_size}, Accum: {accum_grad_iters}, Effective BS: {batch_size * accum_grad_iters}')
    print(f'  Steps per epoch: {len(train_dataloader)}, Total remaining steps: {total_steps}')
    print(f'  Epochs: {start_epoch} -> {epochs - 1}')
    print(f'  LR: {args.init_lr} -> {args.min_lr} (cosine)')
    print(f'  Warmup steps: {args.warmup_steps}')
    print(f'{"="*60}')
    sys.stdout.flush()

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        print(f"\n>>> Training epoch {epoch}/{epochs-1}")
        sys.stdout.flush()

        # Clear residual gradients at start of each epoch
        optimizer.zero_grad()

        metric_logger = utils.MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
        metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
        metric_logger.update(loss=1000.0)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        print_freq = 50
        header = 'Train Epoch: [{}]'.format(epoch)

        epoch_loss_sum = 0.0
        epoch_loss_count = 0

        for idx, samples in enumerate(metric_logger.log_every(train_dataloader, print_freq, header)):
            samples['image'] = samples['image'].to(device).bfloat16()
            scheduler.step(cur_epoch=epoch, cur_step=idx)

            # Forward pass (no autocast - dùng bfloat16 thủ công để tránh xung đột dtype với LLaMA 4-bit)
            loss = model(samples)["loss"]

            # Backward
            loss.backward()

            if (idx + 1) % accum_grad_iters == 0:
                optimizer.step()
                optimizer.zero_grad()

            current_loss = loss.item()
            metric_logger.update(loss=current_loss)
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
            epoch_loss_sum += current_loss
            epoch_loss_count += 1

        # Flush any remaining accumulated gradients at end of epoch
        if (idx + 1) % accum_grad_iters != 0:
            optimizer.step()
            optimizer.zero_grad()

        # Epoch statistics
        epoch_time = time.time() - epoch_start
        epoch_avg_loss = epoch_loss_sum / max(epoch_loss_count, 1)
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        is_best = epoch_avg_loss < best_loss
        if is_best:
            best_loss = epoch_avg_loss

        print(f"Epoch {epoch} done in {epoch_time/60:.1f} minutes")
        print(f"  Avg Loss: {epoch_avg_loss:.4f} | Best: {best_loss:.4f} {'(NEW BEST!)' if is_best else ''}")
        print(f"  Peak VRAM: {vram_mb:.0f} MB")
        print("  Averaged stats:", metric_logger.global_avg())
        sys.stdout.flush()

        # Save checkpoint every epoch
        output_dir_model = os.path.join(output_dir, f"{epoch:03d}.pt")
        save_checkpoint(model, optimizer, epoch, output_dir_model, best_loss)

        # Also save best checkpoint separately
        if is_best:
            best_path = os.path.join(output_dir, "best.pt")
            save_checkpoint(model, optimizer, epoch, best_path, best_loss)
            print(f"  Best checkpoint saved to {best_path}")

    return model


def main():
    print('=' * 60)
    print('EVCap Training - Vietnamese (VinALLaMA-7B + UIT-ViIC)')
    print('FINAL VERSION - All bugs fixed, improvements applied')
    print('=' * 60)
    print(" # PID:", os.getpid())

    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='./checkpoints_vi')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--bs', type=int, default=2, help='Batch size (low for 8GB VRAM)')
    parser.add_argument('--accum_grad_iters', type=int, default=3, help='Gradient accumulation (effective BS=6)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num_query_token_txt', type=int, default=8)
    parser.add_argument('--topn', type=int, default=9)
    parser.add_argument('--init_lr', type=float, default=1e-4)
    parser.add_argument('--min_lr', type=float, default=8e-5, help='Cosine schedule min LR')
    parser.add_argument('--warmup_steps', type=int, default=500)
    # Gradient clipping REMOVED - was too aggressive (killed query_tokens learning)
    parser.add_argument('--disable_random_seed', action='store_true', default=False)
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--data_root', default='Uit-Vilc/dataset', help='UIT-ViIC dataset root')
    parser.add_argument('--llm_model', default='vilm/vinallama-7b-chat', help='Vietnamese LLM')
    parser.add_argument('--resume', default=None, help='Path to checkpoint .pt to resume training from')
    args = parser.parse_args()

    print(f'args: {vars(args)}')

    if not args.disable_random_seed:
        set_seed(args.random_seed)

    # Load UIT-ViIC dataset
    dataset = ViICDataset(data_root=args.data_root, split='train', unique_per_image=True)

    # Load model
    model = EVCap(
        ext_path='ext_data/ext_memory_viic.pkl',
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
        low_resource=False,   # ViT ở GPU (fp16 ~2GB) + LLM 4-bit (~4GB) = ~7GB VRAM
        device_8bit=0,
    )

    # Convert các component sang bfloat16
    model.visual_encoder.bfloat16()
    model.Qformer.bfloat16()
    model.Qformer_txt.bfloat16()
    model.llama_proj.bfloat16()
    model.query_tokens.data = model.query_tokens.data.bfloat16()
    model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()

    model.to(args.device)

    # === Pre-cache ViT features (1 lần duy nhất, sau đó skip ViT khi train) ===
    cache_path = os.path.join(args.data_root, 'vit_cache_train.pt')
    if os.path.exists(cache_path):
        print(f"\n>>> Loading cached ViT features from {cache_path}...")
        vit_cache = torch.load(cache_path, map_location='cpu')
        print(f">>> Loaded {len(vit_cache)} cached image features")
    else:
        from PIL import Image as PILImage
        print(f"\n>>> Pre-computing ViT features for {len(dataset.image_entries)} images...")
        print(">>> (Chỉ chạy 1 lần, lần sau sẽ load từ cache)")
        vit_cache = {}
        model.eval()
        with torch.no_grad():
            for i, entry in enumerate(dataset.image_entries):
                img_path = os.path.join(dataset.img_dir, entry['image_filename'])
                img = PILImage.open(img_path).convert("RGB")
                img_tensor = dataset.transform(img).unsqueeze(0).to(args.device).bfloat16()
                image_embeds = model.ln_vision(model.visual_encoder(img_tensor))
                vit_cache[entry['image_filename']] = image_embeds.squeeze(0).cpu()
                if (i + 1) % 200 == 0 or (i + 1) == len(dataset.image_entries):
                    print(f"    {i+1}/{len(dataset.image_entries)} images cached")
                    sys.stdout.flush()
        model.train()
        print(f">>> Saving cache to {cache_path}...")
        torch.save(vit_cache, cache_path)
        print(f">>> Cache saved! ({len(vit_cache)} images)")

    # Gắn cache vào model và giải phóng ViT khỏi GPU (~2GB VRAM)
    model._vit_cache = vit_cache
    model.visual_encoder.to('cpu')
    model.ln_vision.to('cpu')
    torch.cuda.empty_cache()

    vram_after_offload = torch.cuda.memory_allocated(args.device) / (1024 * 1024)
    print(f">>> ViT freed from GPU. Current VRAM usage: {vram_after_offload:.0f} MB")
    sys.stdout.flush()

    # Verify trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f">>> Trainable: {trainable_params:,} / {total_params:,} params ({100*trainable_params/total_params:.2f}%)")

    train(dataset, model, args)
    print('\nTraining completed!')


if __name__ == '__main__':
    main()
