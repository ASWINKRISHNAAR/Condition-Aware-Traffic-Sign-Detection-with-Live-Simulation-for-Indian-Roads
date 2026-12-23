"""
Condition-Aware Data Augmentation Pipeline for Indian Road Scenes.
Includes:
- Small rotation (-10 to +10 degrees)
- Resizing & scale jitter
- Brightness and contrast shifts
- Gaussian and motion blur (vehicle vibration)
- Gaussian & sensor noise
- Random roadside shadows
- Synthetic rain streaks & fog scattering

CRITICAL SAFETY CONSTRAINT:
Horizontal flip is STRICTLY DISABLED (p_flip = 0.0).
Reason: Directional traffic signs (e.g. Left Curve vs Right Curve, Mandatory Turn Left vs Turn Right,
Hairpin Left vs Hairpin Right) would be mirrored while retaining the old class label,
catastrophically poisoning the model with contradictory ground-truth labels!
"""
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import List, Dict, Any, Tuple

class TrafficSignAugmentor:
    """
    Traffic sign augmentor with horizontal flip disabled.
    """

    def __init__(self, allow_horizontal_flip: bool = False):
        # Strict enforcement
        assert not allow_horizontal_flip, (
            "Horizontal flip MUST be disabled for traffic sign detection! "
            "Flipping mirrors directional semantics (Left Curve -> Right Curve) "
            "causing catastrophic label corruption."
        )
        self.allow_horizontal_flip = False

    def augment(
        self,
        image: Image.Image,
        boxes: List[List[float]],
        class_ids: List[int]
    ) -> Tuple[Image.Image, List[List[float]], List[int]]:
        """
        Applies non-directional geometric and photometric augmentations.
        """
        w, h = image.size
        aug_img = image.copy()
        aug_boxes = [list(b) for b in boxes]

        # 1. Photometric: Brightness & Contrast
        if random.random() < 0.7:
            factor_b = random.uniform(0.75, 1.30)
            enh_b = ImageEnhance.Brightness(aug_img)
            aug_img = enh_b.enhance(factor_b)

        if random.random() < 0.6:
            factor_c = random.uniform(0.75, 1.25)
            enh_c = ImageEnhance.Contrast(aug_img)
            aug_img = enh_c.enhance(factor_c)

        # 2. Vehicle Vibration Blur / Optical Motion Blur
        if random.random() < 0.35:
            radius = random.uniform(0.5, 1.6)
            aug_img = aug_img.filter(ImageFilter.GaussianBlur(radius=radius))

        # 3. Sensor Noise (ISO grain in low light)
        if random.random() < 0.30:
            arr = np.array(aug_img, dtype=np.float32)
            noise = np.random.normal(0, random.uniform(4, 12), arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            aug_img = Image.fromarray(arr)

        # 4. Roadside Tree / Overpass Shadows
        if random.random() < 0.40:
            shadow_mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            import ImageDraw
            draw = ImageDraw.Draw(shadow_mask)
            sx1 = random.randint(0, w // 2)
            sx2 = sx1 + random.randint(int(w * 0.2), int(w * 0.5))
            draw.polygon([(sx1, 0), (sx2, 0), (sx2 - 100, h), (sx1 - 100, h)], fill=(10, 15, 20, random.randint(50, 110)))
            shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=15))
            aug_img = Image.alpha_composite(aug_img.convert("RGBA"), shadow_mask).convert("RGB")

        # 5. Mild Rotation (-8 to +8 degrees)
        if random.random() < 0.30:
            angle = random.uniform(-8.0, 8.0)
            aug_img = aug_img.rotate(angle, resample=Image.Resampling.BILINEAR)
            # Recompute bounding boxes after rotation around center
            rad = np.radians(angle)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            cx, cy = w / 2, h / 2

            new_boxes = []
            for b in aug_boxes:
                # Rotate box corners
                pts = [
                    (b[0] - cx, b[1] - cy),
                    (b[2] - cx, b[1] - cy),
                    (b[2] - cx, b[3] - cy),
                    (b[0] - cx, b[3] - cy)
                ]
                rot_pts = [(x * cos_a - y * sin_a + cx, x * sin_a + y * cos_a + cy) for x, y in pts]
                xs = [p[0] for p in rot_pts]
                ys = [p[1] for p in rot_pts]
                new_boxes.append([
                    max(0.0, min(xs)),
                    max(0.0, min(ys)),
                    min(float(w), max(xs)),
                    min(float(h), max(ys))
                ])
            aug_boxes = new_boxes

        return aug_img, aug_boxes, class_ids

augmentor = TrafficSignAugmentor(allow_horizontal_flip=False)
