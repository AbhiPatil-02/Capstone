"""
model_setup.py
============================================================
Loads SDXL Inpainting + attaches LoRA to U-Net.
Freezes VAE + text encoders. Only LoRA weights are trainable.

Resolution: 768×768
  At 768px, latent space is 96×96 (768/8).
  SDXL handles 768 natively — it was trained at 1024 but
  768 is a well-supported resolution with high output quality.

LoRA config:
  rank=16, alpha=32, dropout=0.05
  targets: Q, K, V, out projections in U-Net attention
"""

import torch
from diffusers import (
    StableDiffusionXLInpaintPipeline,
    DDPMScheduler,
)
from peft import LoraConfig, get_peft_model

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

LORA_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0",
    "proj_in", "proj_out",
]


def build_model(
    model_id:     str   = MODEL_ID,
    lora_rank:    int   = 16,
    lora_alpha:   int   = 32,
    lora_dropout: float = 0.05,
    dtype_str:    str   = "bf16",
):
    dtype  = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Model] Loading {model_id}  dtype={dtype_str}  device={device}")

    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        model_id, torch_dtype=dtype, use_safetensors=True, variant="fp16"
    )

    unet            = pipe.unet
    vae             = pipe.vae
    text_encoder_1  = pipe.text_encoder
    text_encoder_2  = pipe.text_encoder_2
    tokenizer_1     = pipe.tokenizer
    tokenizer_2     = pipe.tokenizer_2

    # Freeze everything
    for m in [vae, text_encoder_1, text_encoder_2]:
        m.eval()
        m.requires_grad_(False)
    unet.requires_grad_(False)

    # Attach LoRA to U-Net
    lora_cfg = LoraConfig(
        r=lora_rank, lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=LORA_TARGET_MODULES, bias="none",
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.enable_gradient_checkpointing()
    unet.print_trainable_parameters()

    # Swap scheduler to DDPM for training
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # Move to device
    for m in [unet, vae, text_encoder_1, text_encoder_2]:
        m.to(device, dtype=dtype)

    print("[Model] Ready.\n")
    return (unet, vae, noise_scheduler,
            tokenizer_1, tokenizer_2,
            text_encoder_1, text_encoder_2)


def save_lora(unet, path: str):
    unet.save_pretrained(path)
    print(f"[Model] LoRA saved → {path}")
