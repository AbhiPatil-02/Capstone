"""
mask_generator.py  —  TRAINING-TIME
============================================================
Generates binary masks per sample. Called inside the training loop.
Nothing saved to disk.

6 mask types:
  irregular, object_part, edge, crack, erosion, large_structure

Progressive masking (curriculum):
  early epochs → small masks (20-30%)
  late  epochs → large masks (45-60%)

img_size default updated to 768 to match training resolution.
"""

import random
import math
import numpy as np
import cv2
import torch


class MaskGenerator:
    def __init__(self, img_size: int = 768):
        self.img_size = img_size

        self._type_weights = {
            "crack":           0.12,
            "erosion":         0.13,
            "object_part":     0.35,
            "irregular":       0.20,
            "edge":            0.10,
            "large_structure": 0.10,
        }

    # ── Public ───────────────────────────────────────────────────────────────

    def get_mask(self, epoch: int = 0, max_epoch: int = 50) -> torch.Tensor:
        """Returns float32 tensor (1, H, W)  — 1.0=masked, 0.0=keep"""
        progress  = min(epoch / max(max_epoch, 1), 1.0)
        min_ratio = 0.20 + 0.20 * progress   # 0.20 → 0.40
        max_ratio = 0.30 + 0.30 * progress   # 0.30 → 0.60
        ratio     = random.uniform(min_ratio, max_ratio)

        mask_type = random.choices(
            list(self._type_weights.keys()),
            weights=list(self._type_weights.values()), k=1
        )[0]

        mask = self._generate(mask_type, ratio)
        return torch.from_numpy(mask).unsqueeze(0).float()

    # ── Dispatch ─────────────────────────────────────────────────────────────

    def _generate(self, mask_type: str, ratio: float) -> np.ndarray:
        fn = {
            "irregular":       self._irregular,
            "object_part":     self._object_part,
            "edge":            self._edge,
            "crack":           self._crack,
            "erosion":         self._erosion,
            "large_structure": self._large_structure,
        }[mask_type]
        mask = fn(ratio)
        return self._enforce_ratio(mask, ratio)

    # ── Mask types ───────────────────────────────────────────────────────────

    def _irregular(self, ratio: float) -> np.ndarray:
        S, mask = self.img_size, np.zeros((self.img_size, self.img_size), np.uint8)
        for _ in range(random.randint(4, 10)):
            x, y   = random.randint(0, S), random.randint(0, S)
            angle  = random.uniform(0, 2 * math.pi)
            length = random.randint(S // 6, S // 2)
            width  = random.randint(10, 40)
            for step in range(0, length, max(1, width // 4)):
                angle += random.uniform(-0.5, 0.5)
                nx = max(0, min(S-1, int(x + step * math.cos(angle))))
                ny = max(0, min(S-1, int(y + step * math.sin(angle))))
                cv2.circle(mask, (nx, ny), width // 2, 1, -1)
        return np.clip(mask, 0, 1)

    def _object_part(self, ratio: float) -> np.ndarray:
        S = self.img_size
        mask = np.zeros((S, S), np.uint8)
        area = int(S * S * ratio)
        ar   = random.uniform(0.4, 2.5)
        w    = min(int(math.sqrt(area * ar)), S - 10)
        h    = min(int(math.sqrt(area / ar)), S - 10)
        x, y = random.randint(0, S - w), random.randint(0, S - h)
        sub  = np.zeros((S, S), np.uint8)
        cv2.rectangle(sub, (x, y), (x + w, y + h), 1, -1)
        M    = cv2.getRotationMatrix2D((x + w//2, y + h//2),
                                       random.uniform(-15, 15), 1)
        return np.clip(cv2.warpAffine(sub, M, (S, S)), 0, 1)

    def _edge(self, ratio: float) -> np.ndarray:
        S = self.img_size
        mask  = np.zeros((S, S), np.uint8)
        edges = random.sample(["top","bottom","left","right"],
                              k=random.randint(1, 2))
        t_base = int(S * ratio / len(edges))
        for edge in edges:
            t = max(10, min(int(t_base * random.uniform(0.6, 1.4)), S // 2))
            if edge == "top":
                for c in range(S):
                    mask[:int(t * random.uniform(0.7,1.3)), c] = 1
            elif edge == "bottom":
                for c in range(S):
                    mask[S-int(t*random.uniform(0.7,1.3)):, c] = 1
            elif edge == "left":
                for r in range(S):
                    mask[r, :int(t*random.uniform(0.7,1.3))] = 1
            elif edge == "right":
                for r in range(S):
                    mask[r, S-int(t*random.uniform(0.7,1.3)):] = 1
        return np.clip(mask, 0, 1)

    def _crack(self, ratio: float) -> np.ndarray:
        S, mask = self.img_size, np.zeros((self.img_size, self.img_size), np.uint8)
        for _ in range(random.randint(3, 8)):
            x, y   = random.randint(0, S), random.randint(0, S)
            angle  = random.uniform(0, 2 * math.pi)
            length = random.randint(S // 4, S // 2)
            pts    = [(x, y)]
            for _ in range(length // 5):
                angle += random.uniform(-0.3, 0.3)
                x = max(0, min(S-1, int(x + 5*math.cos(angle))))
                y = max(0, min(S-1, int(y + 5*math.sin(angle))))
                pts.append((x, y))
            cv2.polylines(mask, [np.array(pts, np.int32)],
                          False, 1, random.randint(2, 6))
        return np.clip(mask, 0, 1)

    def _erosion(self, ratio: float) -> np.ndarray:
        S    = self.img_size
        mask = np.zeros((S, S), np.float32)
        for _ in range(random.randint(3, 7)):
            cx, cy = random.randint(0, S), random.randint(0, S)
            rx, ry = random.randint(S//12, S//5), random.randint(S//12, S//5)
            Y, X   = np.ogrid[:S, :S]
            mask  += np.exp(-((X-cx)**2/(2*rx**2) + (Y-cy)**2/(2*ry**2)))
        flat   = mask.flatten()
        thresh = np.sort(flat)[int(len(flat) * (1 - ratio))]
        return (mask >= thresh).astype(np.uint8)

    def _large_structure(self, ratio: float) -> np.ndarray:
        S    = self.img_size
        mask = np.zeros((S, S), np.uint8)
        style = random.choice(["top_half", "corner", "rectangle"])
        if style == "top_half":
            mask[:int(S * random.uniform(0.3, 0.6)), :] = 1
        elif style == "corner":
            cx, cy = random.choice([(0,0),(0,S),(S,0),(S,S)])
            sz     = int(S * random.uniform(0.3, 0.55))
            mask[max(cy-sz,0):min(cy+sz,S), max(cx-sz,0):min(cx+sz,S)] = 1
        else:
            w = random.randint(S//3, int(S*0.8))
            h = min(int(S*S*ratio//max(w,1)), S)
            x, y = random.randint(0, S-w), random.randint(0, S-h)
            mask[y:y+h, x:x+w] = 1
        return np.clip(mask, 0, 1)

    # ── Ratio enforcer ────────────────────────────────────────────────────────

    def _enforce_ratio(self, mask: np.ndarray, target: float,
                       tol: float = 0.05) -> np.ndarray:
        S       = self.img_size
        current = mask.sum() / (S * S)
        kern    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for _ in range(10):
            if abs(current - target) <= tol:
                break
            if current < target:
                mask = cv2.dilate(mask.astype(np.uint8), kern, iterations=1)
            else:
                mask = cv2.erode(mask.astype(np.uint8), kern, iterations=1)
            current = mask.sum() / (S * S)
        return np.clip(mask, 0, 1)
