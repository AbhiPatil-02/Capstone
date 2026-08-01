"""
patch_extractor.py  —  TRAINING-TIME
============================================================
Hybrid patch sampler:
  50% of BATCHES  -> full 768x768 images  (global structure)
  50% of BATCHES  -> 384x384 patches      (detailed reconstruction)
      -> 50% of patch batches: mask-centered crop
      -> 50% of patch batches: random crop

IMPORTANT — decision is per BATCH, not per sample.
  If each sample independently chose full vs patch, a batch
  could mix 768x768 and 384x384 tensors, which cannot be stacked.
  By deciding once per batch, every sample in the batch has
  the same spatial size -> stacking works correctly.

Patch size = 384 = 768 / 2  (same ratio as 256/512).
Nothing saved to disk.
"""

import random
import torch
import torch.nn.functional as F


class HybridSampler:
    def __init__(self, patch_size: int = 384, full_prob: float = 0.5):
        self.patch_size = patch_size
        self.full_prob  = full_prob

    # ------------------------------------------------------------------
    # Batch-level API  (use this in the training loop)
    # ------------------------------------------------------------------

    def sample_batch(
        self,
        images:        torch.Tensor,   # (B, 3, H, W)
        masked_images: torch.Tensor,   # (B, 3, H, W)
        masks:         torch.Tensor,   # (B, 1, H, W)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Processes the entire batch with the SAME mode (full or patch).
        One random coin-flip decides for the whole batch.

        Returns:
            orig_out   (B, 3, S, S)  -- original image crops
            img_out    (B, 3, S, S)  -- masked image crops
            mask_out   (B, 1, S, S)  -- mask crops
        where S = 768 (full) or 384 (patch), consistent across all B samples.
        """
        use_full = (random.random() < self.full_prob)

        if use_full:
            return images, masked_images, masks

        # Patch mode — use the same crop strategy for every sample
        # but each sample gets its own crop coordinates
        orig_list, img_list, mask_list = [], [], []
        B = images.shape[0]

        for i in range(B):
            o, im, mk = self._extract_patch(images[i], masked_images[i], masks[i])
            orig_list.append(o)
            img_list.append(im)
            mask_list.append(mk)

        return (
            torch.stack(orig_list),
            torch.stack(img_list),
            torch.stack(mask_list),
        )

    # ------------------------------------------------------------------
    # Single-sample patch extraction  (internal)
    # ------------------------------------------------------------------

    def _extract_patch(
        self,
        image:        torch.Tensor,   # (3, H, W)
        masked_image: torch.Tensor,   # (3, H, W)
        mask:         torch.Tensor,   # (1, H, W)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extracts a patch_size x patch_size crop from one sample.
        50% chance: crop centred on the masked region.
        50% chance: random crop.
        """
        _, H, W = image.shape
        P = self.patch_size

        # Fallback: if image is smaller than patch, upscale
        if H < P or W < P:
            def up(t, mode):
                return F.interpolate(
                    t.unsqueeze(0), (P, P), mode=mode,
                    align_corners=False if mode == "bilinear" else None,
                ).squeeze(0)
            return up(image, "bilinear"), up(masked_image, "bilinear"), up(mask, "nearest")

        # Choose crop origin
        if random.random() < 0.5:
            y, x = self._mask_center_origin(mask, H, W, P)
        else:
            y = random.randint(0, H - P)
            x = random.randint(0, W - P)

        return (
            image       [:, y:y+P, x:x+P],
            masked_image[:, y:y+P, x:x+P],
            mask        [:, y:y+P, x:x+P],
        )

    def _mask_center_origin(self, mask: torch.Tensor, H: int, W: int, P: int):
        """Returns top-left (y, x) that centres the patch on the mask centroid."""
        idx = mask.squeeze(0).nonzero()
        if idx.numel() == 0:
            return random.randint(0, H - P), random.randint(0, W - P)
        cy = int(idx[:, 0].float().mean().item())
        cx = int(idx[:, 1].float().mean().item())
        y  = max(0, min(cy - P // 2, H - P))
        x  = max(0, min(cx - P // 2, W - P))
        return y, x
