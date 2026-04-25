import os
import random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode


class ViICDataset(Dataset):
    """
    Dataset loader for UIT-ViIC (Vietnamese Image Captioning).
    File format: each line is "image_path\tcaption" (tab-separated).
    
    Modes:
    - unique_per_image=False: Use ALL captions (5 per image), total 13481 samples
    - unique_per_image=True:  Keep only 1 RANDOM caption per image per epoch (2695 samples)
                              Each epoch randomly picks a different caption for variety
    """

    def __init__(self, data_root, split='train', unique_per_image=False):
        """
        Args:
            data_root: path to Uit-Vilc/dataset folder
            split: 'train', 'val', or 'test'
            unique_per_image: if True, iterate 2695 images but randomly pick 1 of 5 captions each time
        """
        self.data_root = data_root
        self.split = split
        self.unique_per_image = unique_per_image
        caption_file = os.path.join(data_root, split, 'captions.txt')
        self.img_dir = os.path.join(data_root, split, 'images')

        # Parse ALL captions first
        all_captions = {}  # img_filename -> list of captions
        self.img_ids = {}
        n = 0

        with open(caption_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t', 1)
                if len(parts) != 2:
                    continue

                img_path_raw, caption = parts
                img_filename = os.path.basename(img_path_raw)
                img_id = int(img_filename.replace('.jpg', '').replace('.png', ''))

                if img_filename not in all_captions:
                    all_captions[img_filename] = []
                all_captions[img_filename].append(caption)

                if img_id not in self.img_ids:
                    self.img_ids[img_id] = n
                    n += 1

        if unique_per_image:
            # Store per-image caption lists for random sampling
            self.image_entries = []
            for img_filename, captions in all_captions.items():
                img_id = int(img_filename.replace('.jpg', '').replace('.png', ''))
                self.image_entries.append({
                    'image_id': img_id,
                    'image_filename': img_filename,
                    'captions': captions,  # ALL captions for random pick
                })
            self.annotation = None  # Not used in this mode
            print(f"[ViICDataset] Loaded {split}: {len(self.image_entries)} unique images "
                  f"(random caption sampling from {sum(len(e['captions']) for e in self.image_entries)} total)")
        else:
            # Store all caption-image pairs
            self.annotation = []
            for img_filename, captions in all_captions.items():
                img_id = int(img_filename.replace('.jpg', '').replace('.png', ''))
                for caption in captions:
                    self.annotation.append({
                        'image_id': img_id,
                        'image_filename': img_filename,
                        'caption': caption,
                    })
            self.image_entries = None  # Not used in this mode
            print(f"[ViICDataset] Loaded {split}: {len(self.annotation)} captions, "
                  f"{len(self.img_ids)} unique images")

        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            )
        ])

    def __len__(self):
        if self.unique_per_image:
            return len(self.image_entries)
        return len(self.annotation)

    def __getitem__(self, index):
        if self.unique_per_image:
            entry = self.image_entries[index]
            image_path = os.path.join(self.img_dir, entry['image_filename'])
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
            # Randomly pick one of the 5 captions each time!
            caption = random.choice(entry['captions'])
            return {
                "image": image,
                "text_input": caption,
                "image_id": self.img_ids[entry['image_id']],
                "image_filename": entry['image_filename'],
            }
        else:
            ann = self.annotation[index]
            image_path = os.path.join(self.img_dir, ann['image_filename'])
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
            caption = ann['caption']
            return {
                "image": image,
                "text_input": caption,
                "image_id": self.img_ids[ann['image_id']],
                "image_filename": ann['image_filename'],
            }
