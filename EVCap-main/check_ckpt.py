import torch

ckpt = torch.load('./checkpoints/008.pt', map_location='cpu')
m = ckpt.get('model', {})

trainable = {}
quant_keys = 0
for k, v in m.items():
    if any(x in k for x in ['absmax', 'quant_map', 'quant_state', 'nested', 'fp4', 'bitsandbytes']):
        quant_keys += 1
    else:
        trainable[k] = v

print(f"Epoch saved: {ckpt.get('epoch')}")
print(f"Has optimizer state: {'optimizer' in ckpt}")
print(f"Quant metadata keys: {quant_keys}")
print(f"Trainable param keys: {len(trainable)}")
print()

total = 0
for k, v in trainable.items():
    n = v.numel()
    total += n
    print(f"  {k}: shape={list(v.shape)}, numel={n}")

print(f"\nTotal trainable parameters: {total:,}")

# Check if all checkpoints have same size (suspicious)
import os
sizes = []
for i in range(9):
    p = f'./checkpoints/{i:03d}.pt'
    if os.path.exists(p):
        sizes.append(os.path.getsize(p))
print(f"\nCheckpoint file sizes: {sizes}")
print(f"All same size: {len(set(sizes)) == 1}")

# Check if parameters actually differ between epoch 0 and epoch 8
ckpt0 = torch.load('./checkpoints/000.pt', map_location='cpu')
m0 = ckpt0.get('model', {})

print(f"\n--- Comparing epoch 0 vs epoch 8 ---")
for k in trainable:
    if k in m0:
        diff = (trainable[k].float() - m0[k].float()).abs().mean().item()
        print(f"  {k}: mean abs diff = {diff:.6e}")
    else:
        print(f"  {k}: NOT in epoch 0")
