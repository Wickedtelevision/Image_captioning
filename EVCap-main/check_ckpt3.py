import torch, os, sys
sys.stdout.reconfigure(encoding='utf-8')

c8 = torch.load('./checkpoints/008.pt', map_location='cpu')
c0 = torch.load('./checkpoints/000.pt', map_location='cpu')

skip = ['absmax','quant_map','quant_state','nested','fp4','bitsandbytes']
t8 = {k:v for k,v in c8['model'].items() if not any(x in k for x in skip)}
t0 = {k:v for k,v in c0['model'].items() if not any(x in k for x in skip)}

print("KEYS_COUNT:", len(t8))
for k in t8:
    print("PARAM:", k)
    print("SHAPE:", list(t8[k].shape))
    print("NUMEL:", t8[k].numel())
    if k in t0:
        d = (t8[k].float() - t0[k].float()).abs()
        print("DIFF_MEAN:", f"{d.mean().item():.8f}")
        print("DIFF_MAX:", f"{d.max().item():.8f}")
    print("---")

total = sum(v.numel() for v in t8.values())
print("TOTAL_PARAMS:", total)
print("SAME_SIZE:", len(set(os.path.getsize(f'./checkpoints/{i:03d}.pt') for i in range(9)))==1)
