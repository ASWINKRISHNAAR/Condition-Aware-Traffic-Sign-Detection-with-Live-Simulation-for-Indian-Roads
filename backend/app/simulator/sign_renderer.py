"""
Sign Renderer for Indian Traffic Signs.
Procedurally renders high-fidelity IRC-standard Indian traffic signs as transparent RGBA PIL Images.
Includes realistic degradation effects: sun-fading, dirt/mud splatters, and partial occlusion.
"""
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from typing import Tuple, Optional

def get_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    """Load system font with fallback."""
    font_names = ["arialbd.ttf" if bold else "arial.ttf", "segoeui.ttf", "tahoma.ttf"]
    for fn in font_names:
        try:
            return ImageFont.truetype(fn, size)
        except Exception:
            continue
    return ImageFont.load_default()

class SignRenderer:
    """Renders Indian road signs procedurally at high resolution (e.g. 256x256)."""

    def __init__(self, canvas_size: int = 256):
        self.size = canvas_size

    def render_sign(self, class_id: int, size: int = 256, condition: str = "normal", seed: Optional[int] = None) -> Image.Image:
        """
        Renders a traffic sign by class ID at specified size, with optional condition degradation.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # Base high-res rendering
        base_size = self.size
        img = Image.new("RGBA", (base_size, base_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Dispatch by class ID
        if class_id == 0:  # Stop (Octagon)
            self._draw_stop(draw, base_size)
        elif class_id == 1:  # Give Way (Inverted triangle)
            self._draw_give_way(draw, base_size)
        elif class_id == 2:  # No Entry (Red circle with white bar)
            self._draw_no_entry(draw, base_size)
        elif class_id == 3:  # Speed Limit 50
            self._draw_speed_limit(draw, base_size, 50)
        elif class_id == 4:  # Pedestrian Crossing
            self._draw_pedestrian(draw, base_size)
        elif class_id == 5:  # School Ahead
            self._draw_school(draw, base_size)
        elif class_id == 6:  # Speed Breaker
            self._draw_speed_breaker(draw, base_size)
        elif class_id == 7:  # Hairpin Bend
            self._draw_hairpin_bend(draw, base_size, right=True)
        elif class_id in [8, 9, 10, 11, 12, 13, 14]:  # Speed limits 20, 30, 40, 60, 70, 80, 100
            limits = {8: 20, 9: 30, 10: 40, 11: 60, 12: 70, 13: 80, 14: 100}
            self._draw_speed_limit(draw, base_size, limits[class_id])
        elif class_id == 15:  # Right Curve
            self._draw_curve(draw, base_size, right=True)
        elif class_id == 16:  # Left Curve
            self._draw_curve(draw, base_size, right=False)
        elif class_id == 17:  # Steep Ascent
            self._draw_steep_ascent(draw, base_size)
        elif class_id == 18:  # Steep Descent
            self._draw_steep_descent(draw, base_size)
        elif class_id == 19:  # Narrow Road Ahead
            self._draw_narrow_road(draw, base_size)
        elif class_id in [20, 23]:  # Road Work / Men at Work
            self._draw_men_work(draw, base_size)
        elif class_id == 21:  # Cattle Crossing
            self._draw_cattle(draw, base_size)
        elif class_id == 22:  # Cycle Crossing
            self._draw_cycle(draw, base_size)
        elif class_id == 24:  # Horn Prohibited
            self._draw_horn_prohibited(draw, base_size)
        elif class_id in [25, 26, 27]:  # Mandatory Ahead / Left / Right
            direction = "ahead" if class_id == 25 else ("left" if class_id == 26 else "right")
            self._draw_mandatory_arrow(draw, base_size, direction)
        elif class_id == 28:  # No Overtaking
            self._draw_no_overtaking(draw, base_size)
        elif class_id == 29:  # Roundabout
            self._draw_roundabout(draw, base_size)
        else:
            self._draw_speed_limit(draw, base_size, 50)

        # Apply realistic physical condition degradation
        if condition == "faded":
            img = self._apply_fading(img)
        elif condition == "dirty_damaged":
            img = self._apply_dirt_and_damage(img)
        elif condition == "occluded":
            img = self._apply_occlusion(img)

        # Resize to requested target dimensions
        if size != base_size:
            img = img.resize((size, size), Image.Resampling.LANCZOS)

        return img

    def _draw_stop(self, draw: ImageDraw.ImageDraw, s: int):
        pad = s * 0.06
        r = s - pad * 2
        cx, cy = s / 2, s / 2
        # Octagon points
        angles = [math.radians(22.5 + i * 45) for i in range(8)]
        radius = r / 2
        pts = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
        
        # Outer red octagon
        draw.polygon(pts, fill=(220, 38, 38, 255))
        # Inner white border
        inner_pts = [(cx + (radius - s * 0.04) * math.cos(a), cy + (radius - s * 0.04) * math.sin(a)) for a in angles]
        draw.polygon(inner_pts, outline=(255, 255, 255, 255), width=int(s * 0.035))
        
        # "STOP" text
        font = get_font(int(s * 0.28), bold=True)
        text = "STOP"
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw / 2, cy - th / 2 - s * 0.02), text, font=font, fill=(255, 255, 255, 255))

    def _draw_give_way(self, draw: ImageDraw.ImageDraw, s: int):
        # Inverted equilateral triangle
        pad = s * 0.08
        pts = [
            (pad, pad),
            (s - pad, pad),
            (s / 2, s - pad * 1.1)
        ]
        # Red outer triangle
        draw.polygon(pts, fill=(239, 68, 68, 255))
        # White inner triangle
        scale = 0.72
        cx, cy = s / 2, (pad + pad + (s - pad * 1.1)) / 3
        inner_pts = [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in pts]
        draw.polygon(inner_pts, fill=(255, 255, 255, 255))

    def _draw_no_entry(self, draw: ImageDraw.ImageDraw, s: int):
        pad = s * 0.06
        # Solid red circle
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=int(s * 0.02))
        # Horizontal white bar
        bh = s * 0.20
        bw = s * 0.72
        draw.rounded_rectangle([s / 2 - bw / 2, s / 2 - bh / 2, s / 2 + bw / 2, s / 2 + bh / 2], radius=int(s * 0.02), fill=(255, 255, 255, 255))

    def _draw_speed_limit(self, draw: ImageDraw.ImageDraw, s: int, speed: int):
        pad = s * 0.06
        # White circle with thick red border
        border_w = int(s * 0.12)
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(255, 255, 255, 255), outline=(220, 38, 38, 255), width=border_w)
        # Black speed numerals
        font_size = int(s * 0.38) if speed < 100 else int(s * 0.32)
        font = get_font(font_size, bold=True)
        text = str(speed)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((s / 2 - tw / 2, s / 2 - th / 2 - s * 0.03), text, font=font, fill=(20, 20, 20, 255))

    def _draw_warning_base(self, draw: ImageDraw.ImageDraw, s: int) -> Tuple[float, float]:
        """Draws standard equilateral warning triangle (yellow/amber with red/black border)."""
        pad = s * 0.08
        pts = [
            (s / 2, pad),
            (pad, s - pad * 1.1),
            (s - pad, s - pad * 1.1)
        ]
        # Red outer border
        draw.polygon(pts, fill=(239, 68, 68, 255))
        # Amber/Yellow inner
        scale = 0.74
        cx = s / 2
        cy = (pad + (s - pad * 1.1) * 2) / 3
        inner_pts = [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in pts]
        draw.polygon(inner_pts, fill=(254, 243, 199, 255))
        return cx, cy

    def _draw_pedestrian(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Walking person silhouette on zebra stripes
        # Head
        draw.ellipse([cx - s * 0.05, cy - s * 0.14, cx + s * 0.05, cy - s * 0.04], fill=(20, 20, 20, 255))
        # Body and limbs
        draw.line([(cx, cy - s * 0.04), (cx - s * 0.02, cy + s * 0.08)], fill=(20, 20, 20, 255), width=int(s * 0.06))
        # Legs walking
        draw.line([(cx - s * 0.02, cy + s * 0.08), (cx - s * 0.12, cy + s * 0.22)], fill=(20, 20, 20, 255), width=int(s * 0.05))
        draw.line([(cx - s * 0.02, cy + s * 0.08), (cx + s * 0.10, cy + s * 0.22)], fill=(20, 20, 20, 255), width=int(s * 0.05))
        # Arms
        draw.line([(cx - s * 0.01, cy), (cx - s * 0.12, cy + s * 0.08)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        draw.line([(cx - s * 0.01, cy), (cx + s * 0.08, cy + s * 0.05)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        # Zebra lines under feet
        for offset in [-s * 0.16, -s * 0.05, s * 0.06, s * 0.17]:
            draw.line([(cx + offset - s * 0.04, cy + s * 0.24), (cx + offset + s * 0.04, cy + s * 0.24)], fill=(20, 20, 20, 255), width=int(s * 0.03))

    def _draw_school(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Two children walking with school bag
        # Taller child
        draw.ellipse([cx - s * 0.09, cy - s * 0.14, cx - s * 0.01, cy - s * 0.06], fill=(20, 20, 20, 255))
        draw.line([(cx - s * 0.05, cy - s * 0.06), (cx - s * 0.06, cy + s * 0.08)], fill=(20, 20, 20, 255), width=int(s * 0.05))
        draw.line([(cx - s * 0.06, cy + s * 0.08), (cx - s * 0.14, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        draw.line([(cx - s * 0.06, cy + s * 0.08), (cx, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        # Shorter child holding hands
        draw.ellipse([cx + s * 0.06, cy - s * 0.08, cx + s * 0.13, cy - s * 0.01], fill=(20, 20, 20, 255))
        draw.line([(cx + s * 0.095, cy - s * 0.01), (cx + s * 0.09, cy + s * 0.10)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        draw.line([(cx + s * 0.09, cy + s * 0.10), (cx + s * 0.04, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.035))
        draw.line([(cx + s * 0.09, cy + s * 0.10), (cx + s * 0.15, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.035))
        # Hand holding
        draw.line([(cx - s * 0.05, cy + s * 0.02), (cx + s * 0.09, cy + s * 0.04)], fill=(20, 20, 20, 255), width=int(s * 0.03))
        # Bag on back of taller child
        draw.rectangle([cx - s * 0.12, cy - s * 0.03, cx - s * 0.07, cy + s * 0.07], fill=(20, 20, 20, 255))

    def _draw_speed_breaker(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Classic Indian speed breaker hump profile curve
        pts = [
            (cx - s * 0.25, cy + s * 0.15),
            (cx - s * 0.14, cy + s * 0.15),
            (cx - s * 0.08, cy + s * 0.02),
            (cx, cy - s * 0.05),
            (cx + s * 0.08, cy + s * 0.02),
            (cx + s * 0.14, cy + s * 0.15),
            (cx + s * 0.25, cy + s * 0.15)
        ]
        draw.line(pts, fill=(20, 20, 20, 255), width=int(s * 0.07), joint="curve")
        # Solid ground baseline
        draw.line([(cx - s * 0.26, cy + s * 0.19), (cx + s * 0.26, cy + s * 0.19)], fill=(20, 20, 20, 255), width=int(s * 0.04))

    def _draw_hairpin_bend(self, draw: ImageDraw.ImageDraw, s: int, right: bool = True):
        cx, cy = self._draw_warning_base(draw, s)
        # Sharp hairpin curve arrow
        # Stem coming from bottom
        sx = cx - s * 0.08 if right else cx + s * 0.08
        tx = cx + s * 0.08 if right else cx - s * 0.08
        
        # Arc up and back down
        pts = [
            (sx, cy + s * 0.18),
            (sx, cy - s * 0.05),
            (cx, cy - s * 0.13),
            (tx, cy - s * 0.05),
            (tx, cy + s * 0.08)
        ]
        draw.line(pts, fill=(20, 20, 20, 255), width=int(s * 0.06), joint="curve")
        # Arrowhead pointing downwards
        arrow_tip = (tx, cy + s * 0.14)
        if right:
            arrow_pts = [arrow_tip, (tx - s * 0.06, cy + s * 0.04), (tx + s * 0.06, cy + s * 0.04)]
        else:
            arrow_pts = [arrow_tip, (tx - s * 0.06, cy + s * 0.04), (tx + s * 0.06, cy + s * 0.04)]
        draw.polygon(arrow_pts, fill=(20, 20, 20, 255))

    def _draw_curve(self, draw: ImageDraw.ImageDraw, s: int, right: bool = True):
        cx, cy = self._draw_warning_base(draw, s)
        # Moderate curve arrow
        if right:
            pts = [(cx - s * 0.12, cy + s * 0.16), (cx - s * 0.04, cy + s * 0.04), (cx + s * 0.08, cy - s * 0.08)]
            arrow_tip = (cx + s * 0.14, cy - s * 0.12)
            arrow_pts = [arrow_tip, (cx + s * 0.02, cy - s * 0.14), (cx + s * 0.08, cy)]
        else:
            pts = [(cx + s * 0.12, cy + s * 0.16), (cx + s * 0.04, cy + s * 0.04), (cx - s * 0.08, cy - s * 0.08)]
            arrow_tip = (cx - s * 0.14, cy - s * 0.12)
            arrow_pts = [arrow_tip, (cx - s * 0.02, cy - s * 0.14), (cx - s * 0.08, cy)]
        draw.line(pts, fill=(20, 20, 20, 255), width=int(s * 0.06))
        draw.polygon(arrow_pts, fill=(20, 20, 20, 255))

    def _draw_steep_ascent(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Ramp going up from left to right
        draw.polygon([(cx - s * 0.20, cy + s * 0.15), (cx + s * 0.20, cy + s * 0.15), (cx + s * 0.20, cy - s * 0.08)], fill=(20, 20, 20, 255))

    def _draw_steep_descent(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Ramp going down from left to right
        draw.polygon([(cx - s * 0.20, cy - s * 0.08), (cx - s * 0.20, cy + s * 0.15), (cx + s * 0.20, cy + s * 0.15)], fill=(20, 20, 20, 255))

    def _draw_narrow_road(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Road narrows from wide bottom to narrow top
        draw.line([(cx - s * 0.16, cy + s * 0.16), (cx - s * 0.16, cy + s * 0.05), (cx - s * 0.06, cy - s * 0.02), (cx - s * 0.06, cy - s * 0.14)], fill=(20, 20, 20, 255), width=int(s * 0.05))
        draw.line([(cx + s * 0.16, cy + s * 0.16), (cx + s * 0.16, cy + s * 0.05), (cx + s * 0.06, cy - s * 0.02), (cx + s * 0.06, cy - s * 0.14)], fill=(20, 20, 20, 255), width=int(s * 0.05))

    def _draw_men_work(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Worker with shovel
        draw.ellipse([cx - s * 0.10, cy - s * 0.14, cx - s * 0.02, cy - s * 0.06], fill=(20, 20, 20, 255))
        draw.line([(cx - s * 0.06, cy - s * 0.06), (cx - s * 0.04, cy + s * 0.08)], fill=(20, 20, 20, 255), width=int(s * 0.05))
        draw.line([(cx - s * 0.04, cy + s * 0.08), (cx - s * 0.12, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        draw.line([(cx - s * 0.04, cy + s * 0.08), (cx + s * 0.02, cy + s * 0.20)], fill=(20, 20, 20, 255), width=int(s * 0.04))
        # Shovel
        draw.line([(cx - s * 0.04, cy), (cx + s * 0.14, cy + s * 0.18)], fill=(20, 20, 20, 255), width=int(s * 0.03))
        draw.rectangle([cx + s * 0.12, cy + s * 0.16, cx + s * 0.20, cy + s * 0.21], fill=(20, 20, 20, 255))

    def _draw_cattle(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Cow silhouette
        draw.ellipse([cx - s * 0.14, cy - s * 0.04, cx + s * 0.08, cy + s * 0.08], fill=(20, 20, 20, 255))
        # Cow head & horns
        draw.ellipse([cx + s * 0.06, cy - s * 0.08, cx + s * 0.16, cy + s * 0.02], fill=(20, 20, 20, 255))
        # Legs
        draw.line([(cx - s * 0.10, cy + s * 0.06), (cx - s * 0.10, cy + s * 0.18)], fill=(20, 20, 20, 255), width=int(s * 0.03))
        draw.line([(cx - s * 0.04, cy + s * 0.06), (cx - s * 0.04, cy + s * 0.18)], fill=(20, 20, 20, 255), width=int(s * 0.03))
        draw.line([(cx + s * 0.02, cy + s * 0.06), (cx + s * 0.02, cy + s * 0.18)], fill=(20, 20, 20, 255), width=int(s * 0.03))
        draw.line([(cx + s * 0.07, cy + s * 0.06), (cx + s * 0.07, cy + s * 0.18)], fill=(20, 20, 20, 255), width=int(s * 0.03))

    def _draw_cycle(self, draw: ImageDraw.ImageDraw, s: int):
        cx, cy = self._draw_warning_base(draw, s)
        # Bicycle wheels
        r = s * 0.06
        draw.ellipse([cx - s * 0.18, cy + s * 0.05, cx - s * 0.18 + r * 2, cy + s * 0.05 + r * 2], outline=(20, 20, 20, 255), width=int(s * 0.03))
        draw.ellipse([cx + s * 0.06, cy + s * 0.05, cx + s * 0.06 + r * 2, cy + s * 0.05 + r * 2], outline=(20, 20, 20, 255), width=int(s * 0.03))
        # Bicycle frame
        draw.line([(cx - s * 0.12, cy + s * 0.11), (cx - s * 0.03, cy + s * 0.11), (cx + s * 0.02, cy + s * 0.02), (cx - s * 0.07, cy + s * 0.02), (cx - s * 0.12, cy + s * 0.11)], fill=(20, 20, 20, 255), width=int(s * 0.03))

    def _draw_horn_prohibited(self, draw: ImageDraw.ImageDraw, s: int):
        pad = s * 0.06
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(255, 255, 255, 255), outline=(220, 38, 38, 255), width=int(s * 0.12))
        # Horn body
        draw.polygon([(s * 0.35, s * 0.44), (s * 0.60, s * 0.36), (s * 0.60, s * 0.64), (s * 0.35, s * 0.56)], fill=(20, 20, 20, 255))
        draw.ellipse([s * 0.22, s * 0.45, s * 0.36, s * 0.55], fill=(20, 20, 20, 255))
        # Red slash across
        draw.line([(s * 0.25, s * 0.75), (s * 0.75, s * 0.25)], fill=(220, 38, 38, 255), width=int(s * 0.08))

    def _draw_mandatory_arrow(self, draw: ImageDraw.ImageDraw, s: int, direction: str):
        pad = s * 0.06
        # Blue circle
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(37, 99, 235, 255), outline=(255, 255, 255, 255), width=int(s * 0.025))
        cx, cy = s / 2, s / 2
        # White arrow
        if direction == "ahead":
            draw.line([(cx, cy + s * 0.22), (cx, cy - s * 0.14)], fill=(255, 255, 255, 255), width=int(s * 0.09))
            draw.polygon([(cx, cy - s * 0.26), (cx - s * 0.14, cy - s * 0.10), (cx + s * 0.14, cy - s * 0.10)], fill=(255, 255, 255, 255))
        elif direction == "left":
            draw.line([(cx + s * 0.18, cy + s * 0.18), (cx - s * 0.05, cy + s * 0.18), (cx - s * 0.05, cy)], fill=(255, 255, 255, 255), width=int(s * 0.09))
            draw.polygon([(cx - s * 0.24, cy), (cx - s * 0.05, cy - s * 0.12), (cx - s * 0.05, cy + s * 0.12)], fill=(255, 255, 255, 255))
        elif direction == "right":
            draw.line([(cx - s * 0.18, cy + s * 0.18), (cx + s * 0.05, cy + s * 0.18), (cx + s * 0.05, cy)], fill=(255, 255, 255, 255), width=int(s * 0.09))
            draw.polygon([(cx + s * 0.24, cy), (cx + s * 0.05, cy - s * 0.12), (cx + s * 0.05, cy + s * 0.12)], fill=(255, 255, 255, 255))

    def _draw_no_overtaking(self, draw: ImageDraw.ImageDraw, s: int):
        pad = s * 0.06
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(255, 255, 255, 255), outline=(220, 38, 38, 255), width=int(s * 0.12))
        # Two cars: right car black, left car red
        draw.rectangle([s * 0.50, s * 0.42, s * 0.74, s * 0.58], fill=(20, 20, 20, 255))
        draw.rectangle([s * 0.26, s * 0.42, s * 0.48, s * 0.58], fill=(220, 38, 38, 255))

    def _draw_roundabout(self, draw: ImageDraw.ImageDraw, s: int):
        pad = s * 0.06
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(37, 99, 235, 255), outline=(255, 255, 255, 255), width=int(s * 0.025))
        # Circular arrows in counter-clockwise motion
        cx, cy = s / 2, s / 2
        r = s * 0.22
        draw.arc([cx - r, cy - r, cx + r, cy + r], start=30, end=330, fill=(255, 255, 255, 255), width=int(s * 0.07))
        # Arrowhead
        draw.polygon([(cx - r + s * 0.02, cy - s * 0.08), (cx - r - s * 0.08, cy + s * 0.02), (cx - r + s * 0.06, cy + s * 0.02)], fill=(255, 255, 255, 255))

    def _apply_fading(self, img: Image.Image) -> Image.Image:
        """Simulates sun bleach and pigment weathering."""
        # Separate alpha
        r, g, b, a = img.split()
        rgb = Image.merge("RGB", (r, g, b))
        
        # Desaturate and brighten
        enhancer = ImageEnhance.Color(rgb)
        rgb = enhancer.enhance(0.45)
        brightener = ImageEnhance.Brightness(rgb)
        rgb = brightener.enhance(1.22)
        contrast = ImageEnhance.Contrast(rgb)
        rgb = contrast.enhance(0.70)
        
        r2, g2, b2 = rgb.split()
        return Image.merge("RGBA", (r2, g2, b2, a))

    def _apply_dirt_and_damage(self, img: Image.Image) -> Image.Image:
        """Simulates dirt splatters, road mud, and dents."""
        w, h = img.size
        dirt_mask = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(dirt_mask)
        
        # Splatters of brown/grey mud
        for _ in range(random.randint(15, 30)):
            x = random.randint(0, w)
            y = random.randint(0, h)
            rad = random.randint(int(w * 0.02), int(w * 0.12))
            alpha = random.randint(120, 210)
            mud_color = (random.randint(60, 95), random.randint(45, 75), random.randint(30, 55), alpha)
            draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=mud_color)
        
        # Dent / scratch lines
        for _ in range(random.randint(2, 5)):
            x1, y1 = random.randint(0, w), random.randint(0, h)
            x2, y2 = x1 + random.randint(-int(w * 0.2), int(w * 0.2)), y1 + random.randint(-int(h * 0.2), int(h * 0.2))
            draw.line([(x1, y1), (x2, y2)], fill=(40, 40, 40, 180), width=random.randint(1, 3))
            
        dirt_mask = dirt_mask.filter(ImageFilter.GaussianBlur(radius=1.2))
        return Image.alpha_composite(img, dirt_mask)

    def _apply_occlusion(self, img: Image.Image) -> Image.Image:
        """Simulates partial foliage/branch or roadside post occlusion."""
        w, h = img.size
        occ_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(occ_layer)
        
        # Tree foliage / leaves crossing 25-40% of the sign
        foliage_color = (34, 70, 34, 255)
        for _ in range(random.randint(10, 18)):
            lx = random.randint(int(w * 0.65), w + 20)
            ly = random.randint(-10, int(h * 0.65))
            r = random.randint(int(w * 0.08), int(w * 0.22))
            draw.ellipse([lx - r, ly - r, lx + r, ly + r], fill=foliage_color)
            
        return Image.alpha_composite(img, occ_layer)

renderer = SignRenderer()
