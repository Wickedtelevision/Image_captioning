import torch, os, sys
sys.stdout.reconfigure(encoding='utf-8')

ckpt8 = torch.load('./checkpoints/008.pt', map_location='cpu')
ckpt0 = torch.load('./checkpoints/000.pt', map_location='cpu')
m8 = ckpt8['model']
m0 = ckpt0['model']

skip = ['absmax','quant_map','quant_state','nested','fp4','bitsandbytes']

t8 = {k:v for k,v in m8.items() if not any(x in k for x in skip)}
t0 = {k:v for k,v in m0.items() if not any(x in k for x in skip)}

lines = []
lines.append(f"Epoch 8 trainable keys: {len(t8)}")
lines.append(f"Epoch 0 trainable keys: {len(t0)}")
lines.append(f"All ckpt same size: {len(set(os.path.getsize(f'./checkpoints/{i:03d}.pt') for i in range(9))) == 1}")
lines.append("")
lines.append("--- Trainable params in epoch 8 ---")
total = 0
for k,v in t8.items():
    total += v.numel()
    lines.append(f"  {k}: {list(v.shape)} numel={v.numel()}")
lines.append(f"Total trainable: {total:,}")
lines.append("")
lines.append("--- Epoch 0 vs Epoch 8 diff ---")
for k in t8:
    if k in t0:
        d = (t8[k].float() - t0[k].float()).abs().mean().item()
        lines.append(f"  {k}: mean_abs_diff={d:.6e}")

with open('ckpt_result.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print("Done! See ckpt_result.txt")
