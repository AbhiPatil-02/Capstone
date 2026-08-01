# 🏛️ AI-Based Restoration of Damaged Hoysala Temple Sculptures using Stable Diffusion XL Inpainting

> An AI-powered heritage restoration system that reconstructs damaged Hoysala temple sculptures using **Stable Diffusion XL Inpainting** with **LoRA (Low-Rank Adaptation)** fine-tuning.

---

## 📖 Overview

The Hoysala temples of Karnataka are renowned for their intricate stone carvings, sculptures, and architectural excellence. Over centuries, these monuments have suffered damage due to weathering, erosion, natural disasters, pollution, and human activities. Manual restoration is labor-intensive, expensive, and often relies on expert interpretation.

This project presents a **deep learning-based image restoration framework** that leverages **Stable Diffusion XL Inpainting** to reconstruct damaged regions of Hoysala temple sculptures while preserving their original artistic style and structural consistency.

Instead of generating images directly, the model learns to **predict Gaussian noise in latent space**, allowing it to iteratively reconstruct missing regions through the diffusion process.

---

# 🎯 Objectives

- Restore damaged Hoysala temple sculptures using AI.
- Fine-tune Stable Diffusion XL Inpainting for heritage restoration.
- Preserve intricate stone textures and architectural details.
- Improve restoration quality using LoRA fine-tuning.
- Reduce computational cost through parameter-efficient training.
- Develop an end-to-end restoration pipeline.
- Evaluate reconstruction quality using quantitative metrics.

---

# 🚀 Features

- ✅ Stable Diffusion XL Inpainting
- ✅ LoRA Fine-Tuning
- ✅ Latent Diffusion Pipeline
- ✅ Dynamic Mask Generation
- ✅ 9-Channel Inpainting Architecture
- ✅ Mixed Precision Training (BF16 / FP16)
- ✅ Gradient Accumulation
- ✅ Cosine Learning Rate Scheduler
- ✅ AdamW Optimizer
- ✅ Batch & Single Image Inference
- ✅ Automatic Image Resizing
- ✅ SSIM & PSNR Evaluation
- ✅ Comparison Image Generation
- ✅ Modular Training Pipeline

---

# 🏗️ Project Architecture

```text
                 Original Image
                        │
                        ▼
              Image Preprocessing
                        │
                        ▼
            Dynamic Mask Generation
                        │
                        ▼
               Masked RGB Image
                        │
                        ▼
                VAE Encoder (Frozen)
                        │
                        ▼
               Image Latents (4-Ch)
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
  Noisy Latent     Mask Latent     Masked Latent
    (4-Ch)            (1-Ch)          (4-Ch)
        │               │               │
        └───────────────┴───────────────┘
                        │
                        ▼
          9-Channel Latent Representation
                        │
                        ▼
        Stable Diffusion XL U-Net + LoRA
                        │
                        ▼
          Predicted Gaussian Noise
                        │
                        ▼
          Weighted Masked MSE Loss
                        │
                        ▼
              AdamW Optimization
                        │
                        ▼
               LoRA Weight Updates
                        │
                        ▼
             Fine-Tuned LoRA Model
```

---

# 🧠 Model Architecture

The restoration framework is built upon **Stable Diffusion XL Inpainting**, consisting of:

- Frozen Variational Autoencoder (VAE)
- Dual CLIP Text Encoders
- SDXL Inpainting U-Net
- LoRA Adapters
- DDPM Noise Scheduler
- Weighted Masked MSE Loss

Only the **LoRA parameters** are updated during training, while the VAE, text encoders, and base U-Net remain frozen.

---

# 🔬 Why Stable Diffusion XL?

Traditional image restoration techniques and GAN-based approaches often struggle to reconstruct large missing regions while maintaining semantic consistency.

Stable Diffusion XL offers:

- Better semantic understanding
- Superior texture synthesis
- Improved structural continuity
- Stable training
- High-quality image generation
- Parameter-efficient fine-tuning using LoRA

---

# 📂 Dataset

The dataset consists of high-quality images of Hoysala temple sculptures collected from publicly available sources.

Images include:

- Temple sculptures
- Stone carvings
- Decorative pillars
- Architectural walls
- Mythological figures
- Floral ornaments
- Ancient stone textures

---

## Dataset Preprocessing

Every image undergoes:

- RGB conversion
- Resize to **768 × 768**
- Tensor conversion
- Pixel normalization
- Latent encoding

Training images remain undamaged.

Damage is generated dynamically using synthetic masks during training.

---

# 🧩 Dynamic Mask Generation

Instead of requiring manually damaged datasets, synthetic damage is generated on-the-fly.

Types of simulated damage include:

- Missing stone regions
- Cracks
- Broken ornaments
- Irregular holes
- Surface erosion

This creates virtually unlimited training samples and improves model generalization.

---

# ⚙️ Training Pipeline

```text
Dataset
    │
    ▼
DataLoader
    │
    ▼
Mask Generator
    │
    ▼
Masked Image
    │
    ▼
VAE Encoder
    │
    ▼
Latent Representation
    │
    ▼
Noise Scheduler
    │
    ▼
Noisy Latents
    │
    ▼
9-Channel Input
    │
    ▼
SDXL U-Net + LoRA
    │
    ▼
Predicted Noise
    │
    ▼
Weighted Masked MSE
    │
    ▼
AdamW Optimizer
    │
    ▼
LoRA Update
```

---

# 🎨 9-Channel Inpainting Input

The model receives a **9-channel latent tensor**:

| Component | Channels |
|------------|----------|
| Noisy Image Latent | 4 |
| Binary Mask Latent | 1 |
| Masked Image Latent | 4 |
| **Total** | **9** |

This enables the model to understand:

- What is damaged
- What remains intact
- Where reconstruction should occur

---

# 📊 Training Strategy

- Stable Diffusion XL Inpainting Backbone
- LoRA Fine-Tuning
- Weighted Masked MSE Loss
- AdamW Optimizer
- Cosine Learning Rate Scheduler
- Gradient Accumulation
- Mixed Precision Training
- Gradient Clipping
- Periodic Checkpoint Saving

---

# 📈 Evaluation Metrics

The model is evaluated using:

## Structural Similarity Index (SSIM)

Measures structural similarity between restored and reference images.

Higher is better.

---

## Peak Signal-to-Noise Ratio (PSNR)

Measures reconstruction quality based on pixel differences.

Higher is better.

---

# 🖥️ Inference Pipeline

Supports both:

- Single image restoration
- Batch image restoration

Outputs include:

- Restored Image
- Comparison Image
- SSIM Score
- PSNR Score

---

# 🛠️ Tech Stack

## Programming Language

- Python

## Deep Learning

- PyTorch
- Hugging Face Diffusers
- Transformers
- PEFT (LoRA)

## Computer Vision

- OpenCV
- Pillow
- NumPy
- scikit-image

## Utilities

- tqdm
- argparse
- pathlib

---

# 📁 Project Structure

```text
project/
│
├── dataset/
│   ├── images/
│   ├── images_768/
│   └── masks/
│
├── preprocessing/
│
├── training/
│
├── inference/
│
├── outputs/
│   ├── checkpoints/
│   └── results/
│
├── utils/
│
├── requirements.txt
│
└── README.md
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/hoysala-restoration.git

cd hoysala-restoration
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ Training

```bash
python training/train.py
```

---

# 🖼️ Single Image Inference

```bash
python inference/infer.py \
    --image input.jpg \
    --mask mask.png \
    --lora outputs/checkpoints/lora_final \
    --output result.jpg
```

---

# 📦 Batch Inference

```bash
python inference/infer.py \
    --image_dir dataset/images_768 \
    --mask_dir dataset/masks \
    --lora outputs/checkpoints/lora_final \
    --output_dir results
```

---

# 📌 Engineering Highlights

- Stable Diffusion XL Inpainting
- Latent Diffusion
- LoRA Fine-Tuning
- Dynamic Damage Simulation
- Heritage Image Restoration
- Mixed Precision Training
- Modular Pipeline Design
- Parameter-Efficient Learning
- Automated Evaluation
- Batch Processing

---

# 🔮 Future Improvements

- ControlNet Integration
- Mask-Aware Evaluation Metrics
- Adaptive Loss Weighting
- Improved Prompt Engineering
- Larger Heritage Dataset
- Interactive Web Application
- Cloud Deployment
- Multi-Monument Restoration
- Human Expert Evaluation

---

# 📚 Research Contributions

- Adapted Stable Diffusion XL Inpainting for heritage image restoration.
- Fine-tuned SDXL using parameter-efficient LoRA adapters.
- Implemented a complete latent diffusion training pipeline.
- Developed dynamic mask generation for synthetic restoration tasks.
- Designed an end-to-end framework for restoring damaged Hoysala temple sculptures.

---

# 💼 Skills Demonstrated

- Deep Learning
- Computer Vision
- Generative AI
- Diffusion Models
- Stable Diffusion XL
- LoRA
- PyTorch
- Image Restoration
- Image Inpainting
- Latent Diffusion
- AI Research
- Software Engineering
- Model Fine-Tuning
- Heritage Preservation

---

# 📄 License

This project was developed as part of a Bachelor's Capstone Project for academic and research purposes.

---

# 👨‍💻 Author

**Prakash Shejale**

Bachelor's Capstone Project

AI-Based Restoration of Damaged Hoysala Temple Sculptures using Stable Diffusion XL Inpainting