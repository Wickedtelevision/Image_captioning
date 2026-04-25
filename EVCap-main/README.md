# EVCap Vietnamese — Retrieval-Augmented Image Captioning

[![Paper](https://img.shields.io/static/v1?label=Paper&message=EVCap&color=red)](https://arxiv.org/pdf/2311.15879.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2311.15879-b31b1b.svg)](https://arxiv.org/abs/2311.15879)

> **EVCap: Retrieval-Augmented Image Captioning with External Visual-Name Memory for Open-World Comprehension**
>
> Vietnamese adaptation: uses **VinALLaMA-7B-Chat** as the LLM backbone and the **UIT-ViIC** dataset to generate image captions in Vietnamese.

<div align="center"><img width="80%" src="./static/images/model.png"/></div>

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [System Requirements](#2-system-requirements)
3. [Environment Setup](#3-environment-setup)
4. [Data Preparation](#4-data-preparation)
5. [Building External Memory](#5-building-external-memory)
6. [Training](#6-training)
7. [Inference](#7-inference)
8. [Batch Evaluation](#8-batch-evaluation)
9. [Project Structure](#9-project-structure)
10. [FAQ & Troubleshooting](#10-faq--troubleshooting)
11. [Citation](#11-citation)

---

## 1. Architecture Overview

| Component | Details |
|---|---|
| **Visual Encoder** | EVA-CLIP-G (frozen, fp16) |
| **Q-Former** | BLIP-2 pre-trained (frozen) |
| **Q-Former_txt** | Trainable — queries the External Memory |
| **External Memory** | Visual-Name Memory built from UIT-ViIC (`ext_memory_viic.pkl`) |
| **LLM Backbone** | [VinALLaMA-7B-Chat](https://huggingface.co/vilm/vinallama-7b-chat) (4-bit quantized) |
| **Trainable Parameters** | ~3.97M (Q-Former_txt + projection layer only) |
| **Prompt** | `"Mô tả bức ảnh."` (Describe the image.) |

**Processing Pipeline:**
```
Input Image
  → EVA-CLIP-G (extract visual features)
  → Q-Former (compress into 32 query tokens)
  → Q-Former_txt (query External Memory → retrieve top-9 Vietnamese object names)
  → Projection Layer (map to LLM embedding space)
  → VinALLaMA-7B (generate Vietnamese caption)
```

---

## 2. System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| **GPU** | NVIDIA GPU with 8 GB VRAM (e.g. RTX 4060) | NVIDIA GPU ≥ 12 GB VRAM |
| **RAM** | 16 GB | 32 GB |
| **Disk** | ~30 GB free (model weights + dataset) | SSD ≥ 50 GB |
| **OS** | Windows 10/11 or Linux | Windows 11 + WSL2 |
| **Python** | 3.9 | 3.9 |
| **CUDA** | 11.3+ | 11.8+ |

---

## 3. Environment Setup

### Option 1: Using Conda (recommended)

```bash
# Clone the repository
git clone <repo-url>
cd EVCap-main

# Create the conda environment from the YAML file
conda env create -f environment.yaml

# Activate the environment
conda activate env_evcap
```

### Option 2: Using pip

```bash
# Create a virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/macOS)
source .venv/bin/activate

# Install core dependencies
pip install torch==2.1.0 torchvision==0.13.1 torchaudio==0.12.1
pip install transformers==4.28.0 accelerate==0.16.0 bitsandbytes==0.37.0
pip install Pillow tqdm numpy scipy scikit-learn faiss-cpu
pip install sentencepiece peft==0.5.0
```

### Cache Configuration (optional)

If your C: drive has limited space, you can redirect the Hugging Face cache to another drive:

```bash
# Windows (PowerShell)
$env:HF_HOME = "D:\AI_Cache\huggingface"
$env:TORCH_HOME = "D:\AI_Cache\torch"

# Linux
export HF_HOME="/data/AI_Cache/huggingface"
export TORCH_HOME="/data/AI_Cache/torch"
```

---

## 4. Data Preparation

### 4.1 Download the UIT-ViIC Dataset

Download the [UIT-ViIC](https://github.com/uitnlp/UIT-ViIC) dataset and place it under `Uit-Vilc/dataset/` with the following structure:

```
Uit-Vilc/dataset/
├── train/
│   ├── images/          # Training images (*.jpg)
│   └── captions.txt     # Tab-separated: image_filename\tcaption
├── val/
│   ├── images/
│   └── captions.txt
└── test/
    ├── images/
    └── captions.txt
```

**`captions.txt` format** — each line contains an image filename and a Vietnamese caption, separated by a tab:
```
000000001.jpg	Một người đàn ông đang đi bộ trên đường phố.
000000001.jpg	Người đàn ông mặc áo sơ mi trắng đang bước đi.
...
```

Each image has **5 corresponding captions**.

### 4.2 Download Model Weights

VinALLaMA-7B-Chat will be downloaded automatically from Hugging Face on the first run. Ensure your machine has internet access.

To download in advance:
```bash
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
  AutoTokenizer.from_pretrained('vilm/vinallama-7b-chat'); \
  AutoModelForCausalLM.from_pretrained('vilm/vinallama-7b-chat')"
```

> **Note:** EVA-CLIP-G and BLIP-2 Q-Former weights will also be downloaded automatically on the first run.

---

## 5. Building External Memory

The External Memory is a **core component** of EVCap — it stores visual features paired with Vietnamese object names, enabling the model to accurately identify and name objects in images.

### Using the Pre-built Memory

The file `ext_data/ext_memory_viic.pkl` (~265 MB) has already been built from the UIT-ViIC training set. You can skip this step if the file already exists.

### Rebuilding from Scratch

If you need to rebuild (e.g. after changing the dataset or checkpoint):

```bash
python build_memory_vi.py
```

This script will:
1. Load the EVCap model + a trained checkpoint (`checkpoints_vi/019.pt`)
2. Extract Q-Former features for each training image
3. Pair features with Vietnamese captions
4. Save the result to `ext_data/ext_memory_viic.pkl`

> ⚠️ **Prerequisite:** You need a trained checkpoint before building the memory. For the very first training run, use `ext_data/ext_memory_lvis.pkl` (English, included by default), then rebuild the Vietnamese memory afterwards.

---

## 6. Training

### Basic Training Command

```bash
python train_evcap_vi.py \
    --epochs 20 \
    --bs 2 \
    --accum_grad_iters 3 \
    --device cuda:0 \
    --data_root Uit-Vilc/dataset \
    --llm_model vilm/vinallama-7b-chat \
    --out_dir ./checkpoints_vi
```

### Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--epochs` | `20` | Number of training epochs |
| `--bs` | `2` | Batch size (keep low for 8 GB GPUs) |
| `--accum_grad_iters` | `3` | Gradient accumulation steps → effective batch size = `bs × accum = 6` |
| `--init_lr` | `1e-4` | Initial learning rate |
| `--min_lr` | `8e-5` | Minimum learning rate (cosine schedule) |
| `--warmup_steps` | `500` | Number of warmup steps |
| `--device` | `cuda:0` | GPU device |
| `--resume` | `None` | Path to a `.pt` checkpoint to resume training from |

### Resuming Training

```bash
python train_evcap_vi.py --resume checkpoints_vi/009.pt --epochs 30
```

### ViT Feature Caching

On the first training run, the script will automatically:
1. **Pre-compute** all ViT features for the training set (~1.9 GB)
2. **Save the cache** to `Uit-Vilc/dataset/vit_cache_train.pt`
3. **Offload ViT** from GPU → saves ~2 GB VRAM

From the second run onwards, the cache is loaded directly, **significantly reducing** startup time and VRAM usage.

### Output

Checkpoints are saved to `checkpoints_vi/`:
```
checkpoints_vi/
├── 000.pt          # Epoch 0
├── 001.pt          # Epoch 1
├── ...
├── 019.pt          # Epoch 19
└── best.pt         # Checkpoint with the lowest loss
```

---

## 7. Inference

### Generate a Caption for a Single Image

```bash
python inference_vi.py \
    --image <path_to_image> \
    --checkpoint checkpoints_vi/019.pt \
    --device cuda:0
```

**Examples:**
```bash
# Using a test-set image
python inference_vi.py \
    --image Uit-Vilc/dataset/test/images/000000001.jpg \
    --checkpoint checkpoints_vi/019.pt

# Using any image
python inference_vi.py \
    --image D:/Photos/my_photo.jpg \
    --checkpoint checkpoints_vi/best.pt
```

### Inference Parameters

| Parameter | Default | Description |
|---|---|---|
| `--image` | *(required)* | Path to the input image |
| `--checkpoint` | `None` | Path to a trained `.pt` checkpoint |
| `--device` | `cuda:0` | GPU device |
| `--beam_width` | `3` | Beam search width |
| `--llm_model` | `vilm/vinallama-7b-chat` | LLM backbone |
| `--num_query_token_txt` | `8` | Number of query tokens for Q-Former_txt |
| `--topn` | `9` | Number of object names retrieved from memory |

### Sample Output

```
============================================================
EVCap Vietnamese Inference
============================================================
Image: Uit-Vilc/dataset/test/images/000000001.jpg
LLM: vilm/vinallama-7b-chat
Checkpoint: checkpoints_vi/019.pt

Loading model...
Loading checkpoint: checkpoints_vi/019.pt
Checkpoint loaded!

Generating Vietnamese caption...

============================================================
Caption: Trong bức ảnh, một người đàn ông đang chơi tennis trên sân cỏ.
============================================================
```

---

## 8. Batch Evaluation

To evaluate caption quality across multiple images at once, use `batch_test.py`:

```bash
python batch_test.py
```

This script will:
- Generate captions for **8 training images** (seen during training)
- Generate captions for **8 test images** (unseen)
- Compare generated captions against **ground truth**
- Save results to `batch_test_results.txt`

> **Note:** You can adjust the number of test images in `batch_test.py` (the `[:8]` slices).

---

## 9. Project Structure

```
EVCap-main/
├── models/
│   ├── evcap.py               # 🔑 Main EVCap model
│   ├── blip2.py               # BLIP-2 base
│   ├── eva_vit.py             # EVA-CLIP Visual Encoder
│   ├── Qformer.py             # Q-Former (visual)
│   ├── Qformer_txt.py         # Q-Former_txt (text/memory query)
│   └── modeling_llama.py      # LLaMA model adapter
│
├── dataset/
│   ├── viic_dataset.py        # 🔑 UIT-ViIC DataLoader
│   └── coco_dataset.py        # COCO DataLoader (original)
│
├── prompts/
│   └── prompt_evcap_vi.txt    # Vietnamese prompt: "Mô tả bức ảnh."
│
├── ext_data/
│   ├── ext_memory_viic.pkl    # 🔑 Vietnamese External Memory (~265 MB)
│   └── ext_memory_lvis.pkl    # English External Memory (original)
│
├── checkpoints_vi/            # Trained checkpoints
│   ├── 000.pt ... 019.pt
│   └── best.pt
│
├── Uit-Vilc/dataset/          # UIT-ViIC dataset
│   ├── train/ val/ test/
│   └── vit_cache_train.pt     # ViT feature cache (~1.9 GB)
│
├── train_evcap_vi.py          # 🚀 Training script
├── inference_vi.py            # 🚀 Inference script (single image)
├── batch_test.py              # 🚀 Batch evaluation script
├── build_memory_vi.py         # 🚀 Build Vietnamese External Memory
├── eval_evcap.py              # Evaluation metrics (COCO)
├── utils.py                   # Utilities
├── optims.py                  # Optimizer & LR scheduler
├── environment.yaml           # Conda environment
└── README.md                  # 📖 This file
```

---

## 10. FAQ & Troubleshooting

### ❓ `CUDA out of memory` error

- Reduce `--bs` to `1`
- Make sure no other processes are using the GPU (check with `nvidia-smi`)
- Close heavy applications (Chrome, VS Code with many tabs, etc.)

### ❓ Generated captions are repetitive or nonsensical

- Use checkpoint `019.pt` or `best.pt` (other epochs may not have converged)
- Ensure you are using `ext_memory_viic.pkl` (Vietnamese), **not** `ext_memory_lvis.pkl` (English)
- Increase `repetition_penalty` in the inference script if needed

### ❓ Vietnamese encoding errors on Windows

The scripts handle this automatically via `sys.stdout.reconfigure(encoding='utf-8')`. If you still see garbled text:
```bash
# Set the console codepage to UTF-8 first
chcp 65001
python inference_vi.py --image <path> --checkpoint checkpoints_vi/019.pt
```

### ❓ Model downloads are very slow on the first run

The first run will download from the internet:
- **VinALLaMA-7B-Chat** (~14 GB raw, ~4 GB after 4-bit quantization)
- **EVA-CLIP-G** (~2 GB)
- **BLIP-2 Q-Former** (~400 MB)

Subsequent runs will load from cache and will be much faster.

### ❓ `FileNotFoundError: ext_data/ext_memory_viic.pkl`

The External Memory file does not exist yet. You need to either:
1. Build it from scratch: `python build_memory_vi.py`
2. Or temporarily use the English memory for testing: change `ext_path='ext_data/ext_memory_lvis.pkl'`

---

## 11. Citation

If you use EVCap in your research, please cite:

```bibtex
@inproceedings{li2024evcap,
    title     = {EVCap: Retrieval-Augmented Image Captioning with External Visual-Name Memory for Open-World Comprehension},
    author    = {Jiaxuan Li and Duc Minh Vo and Akihiro Sugimoto and Hideki Nakayama},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2024},
}
```

### Acknowledgements

- [MiniGPT4](https://github.com/Vision-CAIR/MiniGPT-4)
- [ViECap](https://github.com/FeiElysia/ViECap)
- [VinALLaMA](https://huggingface.co/vilm/vinallama-7b-chat)
- [UIT-ViIC](https://github.com/uitnlp/UIT-ViIC)
