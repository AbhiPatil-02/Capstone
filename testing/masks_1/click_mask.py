import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path

# -------------------------------
# CONFIG
# -------------------------------
IMAGE_DIR = "C:\\Capstone\\stable_diffusion\\output\\images_768"
MASK_DIR  = "masks"

NUM_BLOBS_RANGE = (3, 8)          # number of blobs per image
BLOB_SIZE_RANGE = (0.2, 0.5)      # relative size of blobs
BLUR_RADIUS = 25                  # smooth edges

os.makedirs(MASK_DIR, exist_ok=True)


# -------------------------------
# Generate blob mask
# -------------------------------
def generate_blob_mask(width, height):
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    num_blobs = random.randint(*NUM_BLOBS_RANGE)

    for _ in range(num_blobs):
        # Random center
        cx = random.randint(0, width)
        cy = random.randint(0, height)

        # Random size
        scale = random.uniform(*BLOB_SIZE_RANGE)
        w = int(width * scale)
        h = int(height * scale)

        # Random ellipse (blob)
        x0 = cx - w // 2
        y0 = cy - h // 2
        x1 = cx + w // 2
        y1 = cy + h // 2

        draw.ellipse([x0, y0, x1, y1], fill=255)

    # Smooth edges (important!)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))

    # Threshold → clean binary mask
    mask = np.array(mask)
    mask = (mask > 128).astype(np.uint8) * 255

    return Image.fromarray(mask)


# -------------------------------
# Process all images
# -------------------------------
def create_masks():
    image_paths = sorted(Path(IMAGE_DIR).glob("*.jpg"))

    print(f"[INFO] Found {len(image_paths)} images")

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        mask = generate_blob_mask(w, h)

        name = img_path.stem.replace("img", "mask")
        save_path = Path(MASK_DIR) / f"{name}.png"

        mask.save(save_path)

        print(f"[✓] Saved mask: {save_path}")


if __name__ == "__main__":
    create_masks()