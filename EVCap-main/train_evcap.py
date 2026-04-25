import os
import torch
from torch.utils.data import DataLoader, DistributedSampler
import random
import sys
import argparse
import numpy as np
import utils
from optims import LinearWarmupCosineLRScheduler, set_optimizer

from dataset.viic_dataset import ViICDataset
from models.evcap import EVCap
from common.dist_utils import (
    get_rank,
    init_distributed_mode,
    get_world_size,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model,optimizer, cur_epoch, output_dir):
    """
    Save the checkpoint at the current epoch.
    """
    model_no_ddp = model
    param_grad_dic = {
        k: v.requires_grad for (k, v) in model_no_ddp.named_parameters()
    }
    state_dict = model_no_ddp.state_dict()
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


def train(dataset, model, args, start_epoch=0):
    device = torch.device(f"cuda:{get_rank()}")
    batch_size = args.bs
    epochs = args.epochs
    accum_grad_iters = args.accum_grad_iters
    output_dir = args.out_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    if args.distributed:
        sampler = DistributedSampler(
            dataset,
            shuffle=True,
            num_replicas=get_world_size(),
            rank=get_rank(),
        )
        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[get_rank()])
    else: 
        sampler = None
        model = model.to(device)

    train_dataloader = DataLoader(dataset, batch_size=batch_size, pin_memory=True, sampler=sampler, shuffle=(sampler is None), drop_last=True)
    model.train()
    optimizer = set_optimizer(model, init_lr=2e-4, weight_decay=0.05)
    scheduler = LinearWarmupCosineLRScheduler(optimizer= optimizer,
                max_epoch=epochs,
                iters_per_epoch=len(train_dataloader),
                min_lr=1e-5,
                init_lr=2e-4,
                decay_rate=None,
                warmup_start_lr=1e-6,
                warmup_steps=200,)
    if args.amp:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None
    use_amp = scaler is not None
    print('use_amp', use_amp)

    for epoch in range(start_epoch, start_epoch + epochs):
        print(f">>> Training epoch {epoch}")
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
            if not use_amp:
                samples['image'] = samples['image'].bfloat16()
            
            scheduler.step(cur_epoch=epoch, cur_step=idx)    
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = model(samples)["loss"]
            
            # Tắt scaler khi dùng 8-bit trên Windows để tránh deadlock (lỗi bị treo)
            loss.backward()
            if (idx + 1) % accum_grad_iters == 0:
                optimizer.step()
                if use_amp:
                    scaler.update() 
                optimizer.zero_grad()
            metric_logger.update(loss=loss.item())
            metric_logger.update(lr = optimizer.param_groups[0]["lr"])
        metric_logger.synchronize_between_processes()
        print("Averaged stats:", metric_logger.global_avg())
 
        output_dir_model = os.path.join(output_dir, f"{epoch:03d}.pt")
        save_checkpoint(model, optimizer, epoch, output_dir_model)
        print(f">>> Checkpoint saved: {output_dir_model}")
    return model


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print('Starts ...')
    print(" # PID :", os.getpid())
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default='./checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--bs', type=int, default=1, help='Batch size per GPU')
    parser.add_argument('--accum_grad_iters', type=int, default=4, help='Number of updates steps to accumulate before performing a backward/update pass.')
    parser.add_argument('--is_rn', dest='is_rn', action='store_true')
    parser.add_argument('--device', default = 'cuda', help = 'gpu for training')
    parser.add_argument('--distributed', default = False)
    parser.add_argument('--amp', default = False, help='Turn off AMP to avoid 8-bit deadlocks on Windows')
    parser.add_argument('--data_root', default='Uit-Vilc/dataset', help='UIT-ViIC dataset root')
    parser.add_argument('--llm_model', default='vilm/vinallama-7b-chat', help='Vietnamese LLM model path')
    parser.add_argument('--resume', default='', help='Đường dẫn checkpoint để train nối tiếp')
    parser.add_argument('--dist_url', default = "env://")
    parser.add_argument('--world_size', type = int, default = 1)
    parser.add_argument('--num_query_token_txt', type = int, default = 8)
    parser.add_argument('--topn', type = int, default = 9)
    parser.add_argument('--disable_random_seed', action = 'store_true', default = False, help = 'set random seed for reproducing')
    parser.add_argument('--random_seed', type = int, default = 42, help = 'set random seed for reproducing')
    args = parser.parse_args()
    print(f'args: {vars(args)}')
    if not args.disable_random_seed:
        set_seed(args.random_seed)
    init_distributed_mode(args)
    print(f'args: {vars(args)}')
    dataset = ViICDataset(data_root=args.data_root, split='train', unique_per_image=True)
    
    print(f'Dataset size: {len(dataset)}')
    model = EVCap(
            ext_path = 'ext_data/ext_memory_lvis.pkl',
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
            topn = args.topn,
            llama_model=args.llm_model,
            prompt_path="prompts/prompt_evcap_vi.txt",
            prompt_template='###Human: {} ###Assistant: ',
            max_txt_len=128,
            end_sym='\n',
            low_resource=False,  # use 8 bit and put vit in cpu
            device_8bit=0,  # the device of 8bit model should be set when loading and cannot be changed anymore.
    )
    if not args.amp:
        model.visual_encoder.bfloat16()
        model.Qformer.bfloat16()
        model.Qformer_txt.bfloat16()
        model.llama_proj.bfloat16()
        model.query_tokens.data = model.query_tokens.data.bfloat16()
        model.query_tokens_txt.data = model.query_tokens_txt.data.bfloat16()
        
    start_epoch = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=False)
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Checkpoint loaded successfully! Resuming from epoch {start_epoch}")
    
    train(dataset, model, args, start_epoch=start_epoch)


if __name__ == '__main__':
    main()
