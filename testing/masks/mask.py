# """
# create_masks.py
# ==============================

# ✔ Generates masks for ALL images in a folder
# ✔ Supports multiple mask types:
#    - center (fixed rectangle)
#    - random (random rectangles)
#    - brush (irregular strokes - best for realism)

# ✔ Output: binary masks (white = damage, black = keep)

# Usage:
#   python create_masks.py \
#       --input_dir output/images_768 \
#       --output_dir masks \
#       --type brush
# """

# import argparse
# from pathlib import Path
# import random
# from PIL import Image, ImageDraw
# from tqdm import tqdm

# # -------------------------------
# # Mask generators
# # -------------------------------

# def center_mask(size):
#     """Fixed center rectangle"""
#     w, h = size
#     mask = Image.new("L", (w, h), 0)
#     draw = ImageDraw.Draw(mask)
#     draw.rectangle([w//4, h//4, 3*w//4, 3*h//4], fill=255)
#     return mask


# def random_rect_mask(size):
#     """Multiple random rectangles"""
#     w, h = size
#     mask = Image.new("L", (w, h), 0)
#     draw = ImageDraw.Draw(mask)

#     for _ in range(random.randint(3, 8)):
#         x1 = random.randint(0, w-100)
#         y1 = random.randint(0, h-100)
#         x2 = x1 + random.randint(50, 300)
#         y2 = y1 + random.randint(50, 300)
#         draw.rectangle([x1, y1, x2, y2], fill=255)

#     return mask


# def brush_mask(size):
#     """Irregular brush strokes (BEST for your project)"""
#     w, h = size
#     mask = Image.new("L", (w, h), 0)
#     draw = ImageDraw.Draw(mask)

#     for _ in range(random.randint(5, 15)):
#         x = random.randint(0, w)
#         y = random.randint(0, h)

#         for _ in range(random.randint(10, 30)):
#             dx = random.randint(-50, 50)
#             dy = random.randint(-50, 50)
#             radius = random.randint(10, 40)

#             draw.ellipse([x, y, x+radius, y+radius], fill=255)

#             x = max(0, min(w, x + dx))
#             y = max(0, min(h, y + dy))

#     return mask


# # -------------------------------
# # Main function
# # -------------------------------

# def generate_masks(input_dir, output_dir, mask_type):
#     input_dir = Path(input_dir)
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)

#     images = sorted(list(input_dir.glob("*.jpg")))

#     print(f"\nFound {len(images)} images")
#     print(f"Generating '{mask_type}' masks...\n")

#     for idx, img_path in enumerate(tqdm(images)):
#         img = Image.open(img_path)
#         size = img.size

#         if mask_type == "center":
#             mask = center_mask(size)
#         elif mask_type == "random":
#             mask = random_rect_mask(size)
#         elif mask_type == "brush":
#             mask = brush_mask(size)
#         else:
#             raise ValueError("Invalid mask type")

#         mask.save(output_dir / f"mask_{idx+1}.png")

#     print(f"\nDone ✅ Masks saved to {output_dir}\n")


# # -------------------------------
# # CLI
# # -------------------------------

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input_dir", required=True)
#     parser.add_argument("--output_dir", default="masks")
#     parser.add_argument("--type", default="brush",
#                         choices=["center", "random", "brush"])

#     args = parser.parse_args()

#     generate_masks(args.input_dir, args.output_dir, args.type)/





"""
create_masks.py
================================

✔ Generates masks for ALL images
✔ Supports:
   - center
   - random
   - brush
   - mixed (random per image)

✔ Testing-friendly:
   - Saves separate folders per mask type
   - Keeps filenames consistent

Usage:

# Generate all mask types (BEST for testing)
python create_masks.py \
    --input_dir output/images_768 \
    --output_dir masks \
    --mode all

# Generate mixed masks
python create_masks.py \
    --input_dir output/images_768 \
    --output_dir masks \
    --mode mixed
"""
from pathlib import Path
import random
import math
from PIL import Image, ImageDraw
from tqdm import tqdm

# -------------------------------
# CONFIG (SET YOUR PATHS HERE)
# -------------------------------
INPUT_DIR = "C:\\Capstone\\stable_diffusion\\testing\\output\\images_768"
OUTPUT_DIR = "testing/masks"


# -------------------------------
# Wall Crack Drawer (straight / zig-zag)
# -------------------------------
def draw_crack(draw, x, y, length, thickness, w, h):
    angle = random.choice([0, math.pi/4, -math.pi/4, math.pi/2])

    for i in range(length):

        # Zig-zag direction change
        if random.random() < 0.1:
            angle += random.choice([
                math.pi/6, -math.pi/6,
                math.pi/4, -math.pi/4
            ])

        step = random.randint(2, 5)

        dx = int(math.cos(angle) * step)
        dy = int(math.sin(angle) * step)

        x2 = max(0, min(w - 1, x + dx))
        y2 = max(0, min(h - 1, y + dy))

        # Slight thickness variation
        t = max(1, thickness - random.randint(0, 1))

        draw.line((x, y, x2, y2), fill=255, width=t)

        x, y = x2, y2

        # Rare branching
        if random.random() < 0.01:
            branch_angle = angle + random.choice([-math.pi/4, math.pi/4])
            draw_crack(draw, x, y, length // 4, 1, w, h)


# -------------------------------
# Crack mask generator (UPDATED)
# -------------------------------
def crack_mask(size):
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    # Mostly single crack
    num_cracks = 1 if random.random() < 0.9 else 2

    for _ in range(num_cracks):

        # Start from edges (realistic wall cracks)
        edge = random.choice(["top", "bottom", "left", "right"])

        if edge == "top":
            x, y = random.randint(0, w), 0
        elif edge == "bottom":
            x, y = random.randint(0, w), h - 1
        elif edge == "left":
            x, y = 0, random.randint(0, h)
        else:
            x, y = w - 1, random.randint(0, h)

        length = random.randint(300, 700)
        thickness = random.randint(1, 3)

        draw_crack(draw, x, y, length, thickness, w, h)

    return mask


# -------------------------------
# Main
# -------------------------------
def generate_masks():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(list(input_dir.glob("*.jpg")))

    print(f"\nFound {len(images)} images")
    print("Generating crack masks...\n")
    i =1
    for img_path in tqdm(images, desc="crack masks"):
        img = Image.open(img_path)
        size = img.size

        mask = crack_mask(size)
        mask.save(output_dir / f"mask_{i}.png")
        i+=1

    print(f"\nDone ✅ Masks saved to {output_dir}\n")


# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    generate_masks()