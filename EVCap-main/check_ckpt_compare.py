import torch, os

# Check checkpoint 019
ckpt = torch.load('./checkpoints/019.pt', map_location='cpu')
print('=== Checkpoint 019 ===')
print(f'Keys: {list(ckpt.keys())}')
model_keys = list(ckpt['model'].keys())
print(f'Model keys ({len(model_keys)}):')
for k, v in ckpt['model'].items():
    print(f'  {k}: shape={v.shape}, dtype={v.dtype}, mean={v.float().mean():.6f}, std={v.float().std():.6f}')
print(f'Epoch: {ckpt["epoch"]}')
size019 = os.path.getsize('./checkpoints/019.pt') / 1024 / 1024
print(f'File size: {size019:.1f} MB')
print()

# Check checkpoint 008
ckpt8 = torch.load('./checkpoints/008.pt', map_location='cpu')
print('=== Checkpoint 008 ===')
model_keys8 = list(ckpt8['model'].keys())
print(f'Model keys ({len(model_keys8)}):')
for k, v in ckpt8['model'].items():
    if any(x in k for x in ['query_tokens', 'llama_proj']):
        print(f'  {k}: shape={v.shape}, dtype={v.dtype}, mean={v.float().mean():.6f}, std={v.float().std():.6f}')
size008 = os.path.getsize('./checkpoints/008.pt') / 1024 / 1024
print(f'File size: {size008:.1f} MB')

# Compare trainable params
print()
print('=== Weight Differences (008 vs 019) ===')
for k in ckpt['model']:
    if k in ckpt8['model']:
        diff = (ckpt['model'][k].float() - ckpt8['model'][k].float()).abs().mean()
        print(f'  {k}: mean_diff={diff:.6f}')
