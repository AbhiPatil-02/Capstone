"""
resize_normalize.py  —  FINAL VERSION
====================================

✔ Reads ALL images (including subfolders)
✔ Sorts them properly
✔ Renames sequentially: img_1.jpg → img_N.jpg
✔ Continuous numbering across ALL images
✔ Deletes old output (no leftovers)
"""

import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import shutil

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
TARGET_SIZE = 768


def resize_images(input_dir: str, output_dir: str):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / "images_768"

    # 🔥 Clean old output
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 🔥 Get ALL images and SORT them
    all_images = sorted([
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTS
    ])

    print(f"\nFound {len(all_images)} images")
    print("Processing and renaming sequentially...\n")

    img_counter = 1
    ok, failed = 0, 0

    for img_path in tqdm(all_images, desc="Processing"):
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)

            # 🔥 Sequential naming across ALL folders
            out_path = output_dir / f"img_{img_counter}.jpg"
            img.save(out_path, "JPEG", quality=95)

            img_counter += 1
            ok += 1

        except Exception as e:
            print(f"[ERROR] {img_path}: {e}")
            failed += 1

    print(f"\nDone ✅ Saved: {ok} | Failed: {failed}")
    print(f"Output → {output_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Input root folder (can contain subfolders)")
    parser.add_argument("--output_dir", required=True, help="Output folder")
    args = parser.parse_args()

    resize_images(args.input_dir, args.output_dir)