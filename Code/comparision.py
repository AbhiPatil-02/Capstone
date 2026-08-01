import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageDraw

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
    "blurry, modern, digital art, cartoon, painted, low quality, watermark"
)


# -------------------------------
# Load pipelines
# -------------------------------
def load_pipelines(lora_path, dtype_str):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[Load] Base model...")
    base_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, use_safetensors=True, variant="fp16"
    ).to(device)

    print("[Load] LoRA model...")
    lora_pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        MODEL_ID, torch_dtype=dtype, use_safetensors=True, variant="fp16"
    )
    lora_pipe.unet = PeftModel.from_pretrained(lora_pipe.unet, lora_path)
    lora_pipe = lora_pipe.to(device)

    base_pipe.enable_model_cpu_offload()
    lora_pipe.enable_model_cpu_offload()

    return base_pipe, lora_pipe, device


# -------------------------------
# Resize
# -------------------------------
def prepare(image, mask):
    w, h = image.size
    w = round(w / 8) * 8
    h = round(h / 8) * 8

    image = image.resize((w, h), Image.BICUBIC)
    mask = mask.resize((w, h), Image.NEAREST)

    return image, mask, w, h


# -------------------------------
# Metrics
# -------------------------------
def compute_metrics(original, result):
    orig = np.array(original).astype(np.float32)
    res  = np.array(result).astype(np.float32)

    return (
        ssim(orig, res, channel_axis=2, data_range=255),
        psnr(orig, res, data_range=255),
    )


# -------------------------------
# Save comparison image
# -------------------------------
def save_comparison(img, mask, base_out, lora_out,
                    base_metrics, lora_metrics, save_path):

    w, h = img.size
    canvas = Image.new("RGB", (w * 4, h + 40), (0, 0, 0))

    canvas.paste(img, (0, 0))
    canvas.paste(mask.convert("RGB"), (w, 0))
    canvas.paste(base_out, (2*w, 0))
    canvas.paste(lora_out, (3*w, 0))

    draw = ImageDraw.Draw(canvas)

    text1 = f"BASE | SSIM: {base_metrics[0]:.3f} PSNR: {base_metrics[1]:.2f}"
    text2 = f"LORA | SSIM: {lora_metrics[0]:.3f} PSNR: {lora_metrics[1]:.2f}"

    draw.text((2*w + 10, h + 10), text1, fill=(255,255,255))
    draw.text((3*w + 10, h + 10), text2, fill=(255,255,255))

    canvas.save(save_path)


# -------------------------------
# Run
# -------------------------------
def run(args):
    base_pipe, lora_pipe, device = load_pipelines(args.lora, args.dtype)

    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(image_dir.glob("*.jpg"))

    for img_path in images:
        name = img_path.stem
        mask_path = mask_dir / f"{name.replace('img','mask')}.png"

        if not mask_path.exists():
            print(f"[Skip] {name}")
            continue

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")

        image, mask, w, h = prepare(image, mask)

        gen = torch.Generator(device=device).manual_seed(args.seed)

        # ---- BASE ----
        base_out = base_pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            image=image,
            mask_image=mask,
            guidance_scale=args.guidance,
            strength=args.strength,
            num_inference_steps=args.steps,
            generator=gen,
            width=w,
            height=h,
        ).images[0]

        # ---- LORA ----
        lora_out = lora_pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            image=image,
            mask_image=mask,
            guidance_scale=args.guidance,
            strength=args.strength,
            num_inference_steps=args.steps,
            generator=gen,
            width=w,
            height=h,
        ).images[0]

        # metrics
        base_m = compute_metrics(image, base_out)
        lora_m = compute_metrics(image, lora_out)

        save_path = out_dir / f"{name}_compare.jpg"

        save_comparison(
            image, mask,
            base_out, lora_out,
            base_m, lora_m,
            save_path
        )

        print(f"[✓] {name} | BASE SSIM {base_m[0]:.3f} | LORA SSIM {lora_m[0]:.3f}")

    print("\nDone ✅")


# -------------------------------
# CLI
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--output_dir", default="compare_results")

    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--strength", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bf16", choices=["bf16","fp16"])

    args = parser.parse_args()
    run(args)