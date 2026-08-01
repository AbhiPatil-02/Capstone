"""
infer.py  —  ADVANCED BATCH INFERENCE
============================================================

✔ Supports single + batch inference
✔ Auto matches: img_1.jpg ↔ mask_1.png
✔ Saves outputs
✔ Saves comparison (original | mask | result)
✔ Faster + cleaner for project/demo

Usage (single):
  python infer.py --image img.jpg --mask mask.png --lora path --output out.jpg

Usage (batch):
  python infer.py --image_dir output/images_768 --mask_dir masks --lora outputs/checkpoints/lora_final --output_dir results
"""
import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw
import numpy as np
from diffusers import StableDiffusionXLInpaintPipeline
from peft import PeftModel
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

PROMPT = (
    "Hoysala temple stone carving, intricate ancient Indian sculpture, "
    "highly detailed, photorealistic, sharp stone texture"
)
NEGATIVE = (
    "blurry, modern, digital art, cartoon, painted, low quality, watermark, noisy"
)


# -------------------------------
# Load pipeline once (IMPORTANT)
# -------------------------------
def load_pipeline(lora_path, dtype_str):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Infer] Loading SDXL pipeline...")
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, use_safetensors=True, variant="fp16"
    )

    print(f"[Infer] Loading LoRA: {lora_path}")
    pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)

    pipe = pipe.to(device)
    pipe.enable_model_cpu_offload()

    return pipe, device


# -------------------------------
# Resize logic
# -------------------------------
def prepare_image_mask(image, mask):
    w, h = image.size

    w = round(w / 8) * 8
    h = round(h / 8) * 8

    if abs(w - 768) > 256 or abs(h - 768) > 256:
        w, h = 768, 768

    image = image.resize((w, h), Image.BICUBIC)
    mask = mask.resize((w, h), Image.NEAREST)

    return image, mask, w, h


# -------------------------------
# Metrics
# -------------------------------
def compute_metrics(original, result):
    orig = np.array(original).astype(np.float32)
    res  = np.array(result).astype(np.float32)

    ssim_val = ssim(orig, res, channel_axis=2, data_range=255)
    psnr_val = psnr(orig, res, data_range=255)

    return ssim_val, psnr_val


# -------------------------------
# Save comparison image (UPDATED)
# -------------------------------
def save_comparison(original, mask, result, save_path, ssim_val=None, psnr_val=None):
    w, h = original.size

    extra_h = 40  # space only under result image
    canvas = Image.new("RGB", (w * 3, h + extra_h), (0, 0, 0))

    mask_rgb = mask.convert("RGB")

    canvas.paste(original, (0, 0))
    canvas.paste(mask_rgb, (w, 0))
    canvas.paste(result, (2 * w, 0))

    # draw text ONLY under result image
    if ssim_val is not None and psnr_val is not None:
        draw = ImageDraw.Draw(canvas)
        text = f"SSIM: {ssim_val:.4f} | PSNR: {psnr_val:.2f} dB"

        # position → under result image only
        text_x = 2 * w + 10
        text_y = h + 10

        draw.text((text_x, text_y), text, fill=(255, 255, 255))

    canvas.save(save_path)


# -------------------------------
# Single inference
# -------------------------------
def run_single(pipe, device, args):
    image = Image.open(args.image).convert("RGB")
    mask = Image.open(args.mask).convert("L")

    image, mask, w, h = prepare_image_mask(image, mask)

    generator = torch.Generator(device=device).manual_seed(args.seed)

    result = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE,
        image=image,
        mask_image=mask,
        guidance_scale=args.guidance,
        strength=args.strength,
        num_inference_steps=args.steps,
        generator=generator,
        width=w,
        height=h,
    ).images[0]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output, quality=95)

    # compute metrics
    ssim_val, psnr_val = compute_metrics(image, result)

    # comparison
    comp_path = args.output.replace(".jpg", "_compare.jpg")
    save_comparison(image, mask, result, comp_path, ssim_val, psnr_val)

    print(f"[✓] Saved: {args.output}")
    print(f"[✓] SSIM: {ssim_val:.4f} | PSNR: {psnr_val:.2f} dB")
    print(f"[✓] Comparison: {comp_path}")


# -------------------------------
# Batch inference
# -------------------------------
def run_batch(pipe, device, args):
    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(image_dir.glob("*.jpg"))

    print(f"\n[Batch] Found {len(images)} images\n")

    for img_path in images:
        name = img_path.stem

        mask_path = mask_dir / f"{name.replace('img', 'mask')}.png"

        if not mask_path.exists():
            print(f"[Skip] No mask for {img_path.name}")
            continue

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image, mask, w, h = prepare_image_mask(image, mask)

        generator = torch.Generator(device=device).manual_seed(args.seed)

        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            image=image,
            mask_image=mask,
            guidance_scale=args.guidance,
            strength=args.strength,
            num_inference_steps=args.steps,
            generator=generator,
            width=w,
            height=h,
        ).images[0]

        # compute metrics
        ssim_val, psnr_val = compute_metrics(image, result)

        out_path = output_dir / f"{name}.jpg"
        comp_path = output_dir / f"{name}_compare.jpg"

        result.save(out_path, quality=95)
        save_comparison(image, mask, result, comp_path, ssim_val, psnr_val)

        print(f"[✓] {name} | SSIM: {ssim_val:.4f} | PSNR: {psnr_val:.2f} dB")

    print("\n[Batch] Completed ✅")


# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image")
    parser.add_argument("--mask")
    parser.add_argument("--output", default="result.jpg")

    parser.add_argument("--image_dir")
    parser.add_argument("--mask_dir")
    parser.add_argument("--output_dir", default="results")

    parser.add_argument("--lora", required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--strength", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])

    args = parser.parse_args()

    pipe, device = load_pipeline(args.lora, args.dtype)

    if args.image_dir:
        run_batch(pipe, device, args)
    else:
        run_single(pipe, device, args)

# """
# infer.py  —  POST-TRAINING INFERENCE
# ============================================================
# Loads fine-tuned SDXL + LoRA and reconstructs a damaged image.

# Usage:
#   python inference/infer.py \
#       --image   damaged.jpg \
#       --mask    mask.png \
#       --lora    outputs/checkpoints/lora_final \
#       --output  result.jpg

# Mask convention:
#   White (255) = damaged region to reconstruct
#   Black (0)   = keep as-is
# """

# import argparse
# from pathlib import Path

# import torch
# from PIL import Image
# from diffusers import StableDiffusionXLInpaintPipeline
# from peft import PeftModel

# MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

# PROMPT = (
#     "Hoysala temple stone carving, intricate ancient Indian sculpture, "
#     "highly detailed, photorealistic, sharp stone texture"
# )
# NEGATIVE = (
#     "blurry, modern, digital art, cartoon, painted, "
#     "low quality, watermark, noisy"
# )


# def reconstruct(
#     image_path: str,
#     mask_path:  str,
#     lora_path:  str,
#     output_path: str,
#     guidance_scale: float = 7.5,
#     num_steps:  int   = 40,
#     strength:   float = 0.99,
#     seed:       int   = 42,
#     dtype_str:  str   = "bf16",
# ):
#     dtype  = torch.bfloat16 if dtype_str == "bf16" else torch.float16
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Load pipeline
#     print(f"[Infer] Loading pipeline ...")
#     pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
#         MODEL_ID, torch_dtype=dtype, use_safetensors=True, variant="fp16"
#     )

#     # Load LoRA
#     print(f"[Infer] Loading LoRA from {lora_path}")
#     pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
#     pipe      = pipe.to(device)
#     pipe.enable_model_cpu_offload()

#     # Load inputs
#     image = Image.open(image_path).convert("RGB")
#     mask  = Image.open(mask_path).convert("L")

#     # Resize to multiple of 8
#     w, h   = image.size
#     w, h   = (w // 8) * 8, (h // 8) * 8
#     image  = image.resize((w, h), Image.BICUBIC)
#     mask   = mask.resize((w, h), Image.NEAREST)

#     generator = torch.Generator(device=device).manual_seed(seed)

#     result = pipe(
#         prompt=PROMPT, negative_prompt=NEGATIVE,
#         image=image, mask_image=mask,
#         guidance_scale=guidance_scale, strength=strength,
#         num_inference_steps=num_steps,
#         generator=generator, width=w, height=h,
#     ).images[0]

#     Path(output_path).parent.mkdir(parents=True, exist_ok=True)
#     result.save(output_path, quality=95)
#     print(f"[Infer] Saved → {output_path}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--image",    required=True)
#     parser.add_argument("--mask",     required=True)
#     parser.add_argument("--lora",     required=True)
#     parser.add_argument("--output",   default="result.jpg")
#     parser.add_argument("--steps",    type=int,   default=40)
#     parser.add_argument("--guidance", type=float, default=7.5)
#     parser.add_argument("--strength", type=float, default=0.99)
#     parser.add_argument("--seed",     type=int,   default=42)
#     parser.add_argument("--dtype",    default="bf16", choices=["bf16","fp16"])
#     args = parser.parse_args()

#     reconstruct(args.image, args.mask, args.lora, args.output,
#                 args.guidance, args.steps, args.strength, args.seed, args.dtype)