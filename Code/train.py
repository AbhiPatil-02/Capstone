"""
train.py  —  MAIN TRAINING SCRIPT
============================================================
Resolution: 768x768

What happens each batch (all in memory, nothing saved):
  1. Load JPEG -> scale to [-1,1] -> augment            [Dataset]
  2. Generate mask (progressive, 768x768)               [MaskGenerator]
  3. Create masked image = image x (1 - mask)
  4. Hybrid patch sample (50% full-768, 50% patch-384)  [HybridSampler]
  5. VAE encode -> latents  (768 -> 96x96)
  6. Add noise at random timestep
  7. U-Net (SDXL + LoRA) predicts noise
  8. Masked weighted MSE loss
  9. Backprop -> AdamW -> cosine LR schedule

Run on Lightning AI / Linux GPU:
  pip install -r requirements.txt
  python data/resize_normalize.py --input_dir ./raw --output_dir ./processed
  python training/train.py

Run on Windows (local test):
  Works automatically -- NUM_WORKERS set to 0 on Windows.
"""

import platform
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from pathlib import Path
from tqdm import tqdm

from training.dataset         import HoysalaDataset
from training.mask_generator  import MaskGenerator
from training.patch_extractor import HybridSampler
from model.model_setup        import build_model, save_lora


# --------------------------------------------------------------------------- #
#  CONFIG  --  edit these for your run                                         #
# --------------------------------------------------------------------------- #

DATA_DIR    = "Pre_Processed_dataset\images_768"    # output of resize_normalize.py
OUTPUT_DIR  = "outputs\checkpoints"

NUM_EPOCHS       = 50
BATCH_SIZE       = 2        # 768px: safe default for H200 80GB bf16
                            # OOM? keep BATCH_SIZE=2, raise GRAD_ACCUM_STEPS
LEARNING_RATE    = 1e-4
WEIGHT_DECAY     = 1e-2
WARMUP_STEPS     = 500
MAX_GRAD_NORM    = 1.0
GRAD_ACCUM_STEPS = 2        # effective batch = BATCH_SIZE x GRAD_ACCUM_STEPS = 4
DTYPE            = "bf16"   # H200/A100: "bf16" | older GPU: "fp16" | CPU test: "fp32"
RESOLUTION       = 768      # full training resolution -- do not change

SAVE_EVERY_STEPS = 500
LOG_EVERY_STEPS  = 20

PROMPT = (
    "Hoysala temple stone carving, intricate ancient sculpture, "
    "highly detailed, photorealistic"
)

# --------------------------------------------------------------------------- #
#  DEVICE + DTYPE                                                               #
# --------------------------------------------------------------------------- #

def get_device_and_dtype():
    """
    Auto-selects device and safe dtype.
    CPU fallback forces fp32 -- bf16/fp16 are unreliable on CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype  = torch.bfloat16 if DTYPE == "bf16" else torch.float16
        print(f"[Train] Device: CUDA ({torch.cuda.get_device_name(0)})  dtype={DTYPE}")
    else:
        device = torch.device("cpu")
        dtype  = torch.float32
        print("[Train] WARNING: No CUDA found -- running on CPU (very slow, testing only)")
    return device, dtype


def get_num_workers():
    """
    Windows multiprocessing DataLoader is broken with fork.
    Auto-sets num_workers=0 on Windows, 4 elsewhere.
    """
    if platform.system() == "Windows":
        print("[Train] Windows detected -- num_workers=0 (required on Windows)")
        return 0
    return 4


# --------------------------------------------------------------------------- #
#  HELPERS                                                                      #
# --------------------------------------------------------------------------- #

@torch.no_grad()
def vae_encode(vae, image: torch.Tensor) -> torch.Tensor:
    """image (B,3,H,W) in [-1,1]  ->  latent (B,4,H/8,W/8)"""
    latent = vae.encode(image).latent_dist.sample()
    return latent * vae.config.scaling_factor


@torch.no_grad()
def encode_prompt(tok1, tok2, enc1, enc2, prompt, device, dtype):
    """Encode text with both SDXL text encoders. Returns (embeds, pooled)."""
    def tokenize(tok, text):
        return tok(
            [text], return_tensors="pt", padding="max_length",
            truncation=True, max_length=77,
        ).input_ids.to(device)

    out1 = enc1(tokenize(tok1, prompt), output_hidden_states=True)
    out2 = enc2(tokenize(tok2, prompt), output_hidden_states=True)

    embeds = torch.cat(
        [out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1
    ).to(dtype)
    pooled = out2[0].to(dtype)
    return embeds, pooled


def masked_loss(pred, target, mask_latent, weight=2.0):
    """
    Weighted noise prediction MSE.
    loss = mean( (pred - target)^2 * (1 + mask * weight) )
    Masked pixels get higher weight so model focuses on reconstruction.
    """
    if mask_latent.shape[1] == 1:
        mask_latent = mask_latent.expand_as(pred)
    weights = 1.0 + mask_latent * weight
    return (((pred - target) ** 2) * weights).mean()


# --------------------------------------------------------------------------- #
#  TRAINING LOOP                                                                #
# --------------------------------------------------------------------------- #

def train():
    device, dtype = get_device_and_dtype()
    num_workers   = get_num_workers()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"\n[Train] Config:")
    print(f"  RESOLUTION       = {RESOLUTION}")
    print(f"  BATCH_SIZE       = {BATCH_SIZE}")
    print(f"  GRAD_ACCUM_STEPS = {GRAD_ACCUM_STEPS}  (eff. batch = {BATCH_SIZE * GRAD_ACCUM_STEPS})")
    print(f"  DATA_DIR         = {DATA_DIR}")
    print(f"  OUTPUT_DIR       = {OUTPUT_DIR}\n")

    # -- Dataset ---------------------------------------------------------------
    dataset = HoysalaDataset(DATA_DIR, augment=True)

    pin = (device.type == "cuda")   # pin_memory only valid with CUDA
    loader = DataLoader(
        dataset,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = pin,
        drop_last   = True,
    )

    # -- Model -----------------------------------------------------------------
    dtype_str = DTYPE if device.type == "cuda" else "fp32"
    (unet, vae, scheduler,
     tok1, tok2, enc1, enc2) = build_model(dtype_str=dtype_str)

    # -- Optimizer + LR schedule -----------------------------------------------
    steps_per_epoch = len(dataset) // BATCH_SIZE // GRAD_ACCUM_STEPS
    total_steps     = steps_per_epoch * NUM_EPOCHS
    print(f"[Train] Steps per epoch: {steps_per_epoch}  |  Total: {total_steps}")

    optimizer = AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=LEARNING_RATE, betas=(0.9, 0.999),
        weight_decay=WEIGHT_DECAY, eps=1e-8,
    )
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = WARMUP_STEPS,
        num_training_steps = total_steps,
    )
    scaler = (
        torch.cuda.amp.GradScaler()
        if (DTYPE == "fp16" and device.type == "cuda")
        else None
    )

    # -- Training-time helpers -------------------------------------------------
    # MaskGenerator explicitly receives RESOLUTION to guarantee 768x768 masks.
    # patch_size = RESOLUTION // 2 = 384  (half of full image, same ratio as 256/512)
    mask_gen = MaskGenerator(img_size=RESOLUTION)
    sampler  = HybridSampler(patch_size=RESOLUTION // 2, full_prob=0.5)

    # Encode prompt once (text encoders are frozen for entire training)
    print(f"[Train] Encoding prompt ...")
    prompt_embeds, pooled_embeds = encode_prompt(
        tok1, tok2, enc1, enc2, PROMPT, device, dtype,
    )

    # SDXL additional time-step conditioning
    # [orig_H, orig_W, crop_top, crop_left, target_H, target_W]
    add_time_ids = torch.tensor(
        [[RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION]],
        dtype=dtype, device=device,
    )

    # -- Training --------------------------------------------------------------
    global_step = 0
    unet.train()

    print(f"[Train] Starting -- {NUM_EPOCHS} epochs, {len(loader)} batches/epoch\n")

    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for step, images in enumerate(pbar):

            # images: (B, 3, 768, 768)  float32  [-1, 1]  <-- from Dataset
            images = images.to(device, dtype=dtype)
            B, C, H, W = images.shape

            # Catch any resolution mismatch early with a clear message
            assert H == RESOLUTION and W == RESOLUTION, (
                f"Image size mismatch: got ({H}x{W}), expected ({RESOLUTION}x{RESOLUTION}).\n"
                f"Fix: re-run resize_normalize.py -- it saves to images_768/ at 768px.\n"
                f"Make sure DATA_DIR points to the correct folder."
            )

            # -- Generate masks (768x768) --------------------------------------
            masks = torch.stack([
                mask_gen.get_mask(epoch=epoch, max_epoch=NUM_EPOCHS)
                for _ in range(B)
            ]).to(device, dtype=dtype)               # (B, 1, 768, 768)

            # -- Masked image --------------------------------------------------
            masked_images = images * (1.0 - masks)   # (B, 3, 768, 768)

            # -- Hybrid patch sampling -----------------------------------------
            # sample_batch decides ONCE for the whole batch (full vs patch),
            # so every tensor in the batch has the same spatial size -> stackable.
            orig_patches, img_patches, mask_patches = sampler.sample_batch(
                images, masked_images, masks
            )
            orig_patches = orig_patches.to(device, dtype=dtype)
            img_patches  = img_patches.to(device, dtype=dtype)
            mask_patches = mask_patches.to(device, dtype=dtype)

            # -- VAE encode -> latents -----------------------------------------
            with torch.no_grad():
                latents        = vae_encode(vae, orig_patches)   # (B,4,H/8,W/8)
                masked_latents = vae_encode(vae, img_patches)
                mask_latents   = F.interpolate(
                    mask_patches,
                    size=(latents.shape[-2], latents.shape[-1]),
                    mode="nearest",
                )

            # -- Noise + timestep ----------------------------------------------
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps,
                (B,), device=device, dtype=torch.long,
            )
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            # -- SDXL inpainting: concat [noisy | mask | masked] = 9ch --------
            unet_input = torch.cat(
                [noisy_latents, mask_latents, masked_latents], dim=1
            )

            pe  = prompt_embeds.expand(B, -1, -1)
            pp  = pooled_embeds.expand(B, -1)
            ati = add_time_ids.expand(B, -1)

            # -- Forward pass --------------------------------------------------
            # autocast context: "cuda" when GPU, "cpu" when CPU
            autocast_device = "cuda" if device.type == "cuda" else "cpu"
            autocast_dtype  = dtype if device.type == "cuda" else torch.float32

            with torch.autocast(autocast_device, dtype=autocast_dtype):
                noise_pred = unet(
                    unet_input, timesteps,
                    encoder_hidden_states=pe,
                    added_cond_kwargs={"text_embeds": pp, "time_ids": ati},
                ).sample

                loss = masked_loss(noise_pred, noise, mask_latents, weight=2.0)
                loss = loss / GRAD_ACCUM_STEPS

            # -- Backward ------------------------------------------------------
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # -- Optimizer step ------------------------------------------------
            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                if scaler:
                    scaler.unscale_(optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in unet.parameters() if p.requires_grad],
                    MAX_GRAD_NORM,
                )

                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % LOG_EVERY_STEPS == 0:
                    lr = lr_scheduler.get_last_lr()[0]
                    pbar.set_postfix({
                        "loss":  f"{loss.item() * GRAD_ACCUM_STEPS:.4f}",
                        "gnorm": f"{grad_norm:.3f}",
                        "lr":    f"{lr:.2e}",
                    })

                if global_step % SAVE_EVERY_STEPS == 0:
                    save_lora(unet, f"{OUTPUT_DIR}/lora_step_{global_step}")

            epoch_loss += loss.item() * GRAD_ACCUM_STEPS

        avg = epoch_loss / len(loader)
        print(f"  Epoch {epoch+1} -- avg loss: {avg:.4f}  |  global_step: {global_step}")

    # Final save
    save_lora(unet, f"{OUTPUT_DIR}/lora_final")
    print(f"\n[Train] Done. Weights -> {OUTPUT_DIR}/lora_final")


if __name__ == "__main__":
    train()
