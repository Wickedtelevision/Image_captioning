import torch
print('=== Loss per epoch ===')
for i in range(20):
    ckpt = torch.load(f"checkpoints_vi/{i:03d}.pt", map_location="cpu")
    best = ckpt.get('best_loss', 'N/A')
    print(f"Epoch {i:2d}: best_loss_so_far = {best}")
