import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from dataset.viic_dataset import ViICDataset
ds = ViICDataset('Uit-Vilc/dataset', 'train')
item = ds[0]
print('Image shape:', item['image'].shape)
print('Caption:', item['text_input'])
print('Image ID:', item['image_id'])
print('Dataset length:', len(ds))
print('\nTest PASSED!')
