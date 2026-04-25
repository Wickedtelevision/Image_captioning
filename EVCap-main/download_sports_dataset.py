import os
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- CONFIGURATION ---
DATA_ROOT = "data/coco/coco2014"
ANN_DIR = os.path.join(DATA_ROOT, "annotations")
IMG_DIR = os.path.join(DATA_ROOT, "train2014")

# Keyword thể thao để lọc
SPORTS_KEYWORDS = [
    "tennis", "baseball", "basketball", "soccer", "football", 
    "skateboard", "snowboard", "surfboard", "skis", "athlete", 
    "stadium", "pitch", "court", "surfing", "skating", "volleyball",
    "hockey", "gymnastics", "player", "sports"
]

NUM_IMAGES = 3000
TEMP_ZIP = "annotations_trainval2014.zip"
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def prepare_dirs():
    os.makedirs(ANN_DIR, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)


def download_and_extract_annotations():
    # Tải file zip nếu chưa có
    if not os.path.exists(TEMP_ZIP):
        print(f"Downloading COCO annotations (~240MB) from {COCO_ANN_URL}...")
        urllib.request.urlretrieve(COCO_ANN_URL, TEMP_ZIP)
        print("Download complete!")

    # Giải nén
    print("Extracting annotations...")
    with zipfile.ZipFile(TEMP_ZIP, 'r') as zip_ref:
        # Chỉ lấy file captions_train2014.json thay vì bung nén toàn bộ
        zip_ref.extract("annotations/captions_train2014.json", ".")
    print("Extraction complete!")


def build_mini_dataset():
    print("Loading captions_train2014.json...")
    with open("annotations/captions_train2014.json", "r") as f:
        coco_data = json.load(f)

    annotations = coco_data['annotations']
    print(f"Total annotations in original COCO: {len(annotations)}")

    # Bước lọc: Tìm các `image_id` mà `caption` chứa từ khóa thể thao
    sports_image_ids = set()
    for ann in annotations:
        caption = ann['caption'].lower()
        if any(keyword in caption for keyword in SPORTS_KEYWORDS):
            sports_image_ids.add(ann['image_id'])

    sports_image_ids = list(sports_image_ids)
    print(f"Found {len(sports_image_ids)} unique sports images.")

    # Lấy đúng NUM_IMAGES (3000)
    if len(sports_image_ids) > NUM_IMAGES:
        random.seed(42)
        selected_ids = set(random.sample(sports_image_ids, NUM_IMAGES))
    else:
        selected_ids = set(sports_image_ids)

    print(f"Selected {len(selected_ids)} images for the Mini-Dataset.")

    # Trích xuất tất cả các annotations thuộc về các ảnh này (thường mỗi ảnh có ~5 captions)
    mini_annotations = [ann for ann in annotations if ann['image_id'] in selected_ids]
    
    # EVCap COCODataset expect file to have 'annotations' key
    mini_json = {
        "annotations": mini_annotations
    }

    # Lưu file JSON mới (ghi đè) vào đúng thư mục data/coco/coco2014/annotations/
    out_ann_path = os.path.join(ANN_DIR, "captions_train2014.json")
    with open(out_ann_path, "w") as f:
        json.dump(mini_json, f)
    print(f"Saved mini annotations to {out_ann_path} (Contains {len(mini_annotations)} captions)")

    return list(selected_ids)


def download_single_image(image_id):
    """ Tải 1 ảnh duy nhất từ server COCO """
    file_name = f"COCO_train2014_{int(image_id):012d}.jpg"
    file_path = os.path.join(IMG_DIR, file_name)
    
    if os.path.exists(file_path):
        return True # Đã tải
        
    url = f"http://images.cocodataset.org/train2014/{file_name}"
    try:
        urllib.request.urlretrieve(url, file_path)
        return True
    except Exception as e:
        print(f"Error downloading {file_name}: {e}")
        return False


def download_images(image_ids):
    print(f"Downloading {len(image_ids)} images. This may take a few minutes...")
    
    downloaded = 0
    # Dùng đa luồng (20 threads) tải cho nhanh
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(download_single_image, img_id): img_id for img_id in image_ids}
        
        for future in as_completed(futures):
            if future.result():
                downloaded += 1
            if downloaded % 200 == 0:
                print(f"Downloaded {downloaded}/{len(image_ids)} images...")

    print(f"\nDone! Completely downloaded {downloaded} images to {IMG_DIR}.")


def main():
    print("="*50)
    print("SPORTS MINI-DATASET CREATOR")
    print("="*50)
    
    prepare_dirs()
    download_and_extract_annotations()
    selected_image_ids = build_mini_dataset()
    download_images(selected_image_ids)
    
    print("\nDataset is ready! You can now start training using: python train_evcap_7b.py")


if __name__ == '__main__':
    main()
