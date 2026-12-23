"""
Realistic Procedural Indian Road Scene Generator.
Renders synthetic road environments with realistic lighting (daylight, cloudy, evening, night, headlight glare, backlighting)
and weather conditions (clear, rain, fog, wet road) with IRC standard signs placed at controlled distances.
"""
import math
import random
import io
import base64
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from typing import List, Dict, Any, Optional, Tuple

from app.classes import CLASSES, CLASS_MAP, PRIORITY_IDS
from app.simulator.sign_renderer import renderer

class SceneGenerator:
    """Generates procedural Indian driving scenes with ground-truth traffic signs."""

    def __init__(self, width: int = 1280, height: int = 720):
        self.w = width
        self.h = height

    def generate_scene(
        self,
        road_type: str = "highway",
        lighting: str = "daylight",
        weather: str = "clear",
        num_signs: int = 2,
        sign_classes: Optional[List[int]] = None,
        sign_distances: Optional[List[str]] = None,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generates a synthetic scene and returns the image, ground truth bounding boxes, and scene metadata.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # 1. Base canvas & horizon geometry
        horizon_y = int(self.h * 0.44)
        scene = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 255))
        draw = ImageDraw.Draw(scene)

        # 2. Render Sky
        self._render_sky(draw, horizon_y, lighting, weather)

        # 3. Render Terrain / Backdrop
        self._render_backdrop(draw, horizon_y, road_type, lighting)

        # 4. Render Road Surface & Lane Markings
        self._render_road(draw, horizon_y, road_type, lighting, weather)

        # 5. Place Traffic Signs & Track Ground Truth
        ground_truth = []
        sign_candidates = sign_classes or random.choices(PRIORITY_IDS, k=num_signs)
        
        # Prepare distance options
        dist_options = sign_distances or (["medium", "far"] if num_signs > 1 else ["medium"])
        while len(dist_options) < len(sign_candidates):
            dist_options.append(random.choice(["near", "medium", "far"]))

        # Possible roadside placement slots
        slots = self._get_placement_slots(road_type, horizon_y)
        random.shuffle(slots)

        for i, class_id in enumerate(sign_candidates):
            if i >= len(slots):
                break
            slot = slots[i]
            dist_cat = dist_options[i] if i < len(dist_options) else "medium"
            
            # Map distance category to pixel size
            if dist_cat == "near":
                sign_size = random.randint(110, 140)
                y_offset = int(self.h * 0.58)
            elif dist_cat == "far":
                sign_size = random.randint(22, 34)  # Small distant target (<32px)
                y_offset = int(horizon_y + 20)
            else:  # medium
                sign_size = random.randint(52, 75)
                y_offset = int(self.h * 0.50)

            # Determine position
            x_pos = slot["x"] + random.randint(-15, 15)
            y_pos = y_offset + random.randint(-10, 10)

            # Choose sign condition
            condition_roll = random.random()
            if condition_roll < 0.20:
                sign_cond = "faded"
            elif condition_roll < 0.35:
                sign_cond = "dirty_damaged"
            elif condition_roll < 0.50:
                sign_cond = "occluded"
            else:
                sign_cond = "normal"

            # Render sign graphic
            sign_img = renderer.render_sign(class_id, size=sign_size, condition=sign_cond, seed=seed)

            # Draw metallic post / mounting pole
            pole_color = (130, 135, 140, 255) if lighting != "night" else (50, 55, 60, 255)
            pole_w = max(2, int(sign_size * 0.08))
            pole_x = x_pos + sign_size // 2 - pole_w // 2
            pole_base_y = min(self.h - 10, y_pos + sign_size + int(sign_size * 0.75))
            draw.rectangle([pole_x, y_pos + sign_size // 2, pole_x + pole_w, pole_base_y], fill=pole_color)

            # Paste sign onto scene
            scene.paste(sign_img, (x_pos, y_pos), sign_img)

            # Record exact ground truth bbox
            cls_info = CLASS_MAP.get(class_id, CLASSES[0])
            ground_truth.append({
                "id": i,
                "class_id": class_id,
                "class_name": cls_info.name,
                "box": [float(x_pos), float(y_pos), float(x_pos + sign_size), float(y_pos + sign_size)],
                "distance": dist_cat,
                "sign_condition": sign_cond,
                "is_priority": cls_info.is_priority,
                "size_px": sign_size
            })

        # 6. Apply Global Environmental Lighting Shaders
        scene = self._apply_lighting_shader(scene, lighting, horizon_y)

        # 7. Apply Weather Overlays (Rain / Fog / Wet Road Reflections)
        scene = self._apply_weather_shader(scene, weather, horizon_y)

        # Convert to RGB
        final_rgb = scene.convert("RGB")

        # Encode to Base64
        buffered = io.BytesIO()
        final_rgb.save(buffered, format="JPEG", quality=88)
        img_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode('utf-8')}"

        return {
            "image": final_rgb,
            "image_b64": img_b64,
            "width": self.w,
            "height": self.h,
            "ground_truth": ground_truth,
            "scene_tags": {
                "road_type": road_type,
                "lighting": lighting,
                "weather": weather,
                "seed": seed
            }
        }

    def _render_sky(self, draw: ImageDraw.ImageDraw, horizon_y: int, lighting: str, weather: str):
        """Draws sky gradient based on lighting and weather."""
        if lighting == "daylight":
            c_top = (100, 160, 235) if weather != "cloudy" else (160, 175, 190)
            c_bot = (185, 215, 245) if weather != "cloudy" else (205, 215, 225)
        elif lighting == "cloudy":
            c_top = (120, 130, 140)
            c_bot = (180, 188, 195)
        elif lighting == "evening":
            c_top = (75, 55, 110)    # Deep purple
            c_bot = (235, 120, 60)   # Vivid sunset orange/amber
        elif lighting == "night":
            c_top = (10, 12, 22)
            c_bot = (22, 26, 38)
        elif lighting == "headlight_glare":
            c_top = (12, 14, 25)
            c_bot = (28, 30, 42)
        elif lighting == "backlighting":
            c_top = (210, 190, 160)
            c_bot = (255, 245, 215)
        else:
            c_top = (120, 170, 240)
            c_bot = (190, 220, 250)

        # Vertical linear gradient
        for y in range(horizon_y):
            ratio = y / horizon_y
            r = int(c_top[0] * (1 - ratio) + c_bot[0] * ratio)
            g = int(c_top[1] * (1 - ratio) + c_bot[1] * ratio)
            b = int(c_top[2] * (1 - ratio) + c_bot[2] * ratio)
            draw.line([(0, y), (self.w, y)], fill=(r, g, b, 255))

    def _render_backdrop(self, draw: ImageDraw.ImageDraw, horizon_y: int, road_type: str, lighting: str):
        """Renders mountains, cityscape silhouette, or rural trees on the horizon."""
        base_color = (65, 80, 50, 255) if lighting != "night" else (18, 22, 18, 255)
        
        if road_type == "mountain_ghat":
            # Ghat mountains in background
            pts = [(0, horizon_y)]
            for x in range(0, self.w + 50, 80):
                peak_h = random.randint(40, 140)
                pts.append((x, horizon_y - peak_h))
            pts.append((self.w, horizon_y))
            draw.polygon(pts, fill=base_color)
        elif road_type == "city":
            # Urban building silhouettes
            x = 0
            while x < self.w:
                bw = random.randint(30, 90)
                bh = random.randint(30, 110)
                col = (45, 50, 60, 255) if lighting != "night" else (15, 18, 24, 255)
                draw.rectangle([x, horizon_y - bh, x + bw, horizon_y], fill=col)
                # Building window lights at night
                if lighting in ["night", "headlight_glare"]:
                    for wy in range(horizon_y - bh + 10, horizon_y - 10, 15):
                        for wx in range(x + 8, x + bw - 8, 12):
                            if random.random() > 0.4:
                                draw.rectangle([wx, wy, wx + 4, wy + 6], fill=(245, 220, 130, 255))
                x += bw + random.randint(5, 20)
        else:  # Highway or rural
            # Distant tree line
            x = 0
            while x < self.w:
                rad = random.randint(25, 45)
                draw.ellipse([x - rad, horizon_y - rad * 1.3, x + rad, horizon_y + rad * 0.3], fill=base_color)
                x += random.randint(20, 40)

    def _render_road(self, draw: ImageDraw.ImageDraw, horizon_y: int, road_type: str, lighting: str, weather: str):
        """Draws perspective road polygon with lane dividers, shoulders, and surface texture."""
        # Road shoulder / ground
        ground_col = (70, 75, 60, 255) if road_type != "city" else (55, 60, 65, 255)
        if lighting == "night":
            ground_col = (15, 18, 15, 255)
        draw.rectangle([0, horizon_y, self.w, self.h], fill=ground_col)

        # Vanishing point
        vp_x = self.w // 2 + (40 if road_type == "mountain_ghat" else 0)
        vp_y = horizon_y

        # Road surface
        asphalt_col = (50, 52, 55, 255) if weather != "wet_road" else (35, 38, 42, 255)
        if lighting == "night":
            asphalt_col = (20, 22, 25, 255)

        road_poly = [
            (vp_x - 30, vp_y),
            (vp_x + 30, vp_y),
            (self.w + 100, self.h),
            (-100, self.h)
        ]
        draw.polygon(road_poly, fill=asphalt_col)

        # Center lane markings (Broken white / Solid yellow lines)
        center_pts = []
        num_segments = 14
        for i in range(num_segments):
            t1 = i / num_segments
            t2 = (i + 0.55) / num_segments
            # Exponential perspective scaling
            y1 = int(vp_y + (self.h - vp_y) * (t1 ** 1.8))
            y2 = int(vp_y + (self.h - vp_y) * (t2 ** 1.8))
            x1 = int(vp_x + (self.w // 2 - vp_x) * (t1 ** 1.8))
            x2 = int(vp_x + (self.w // 2 - vp_x) * (t2 ** 1.8))
            width = max(2, int(1 + 10 * (t2 ** 1.8)))
            
            line_color = (255, 255, 255, 230)
            if road_type == "highway":
                # Double yellow line or center barrier
                draw.line([(x1 - width, y1), (x2 - width, y2)], fill=(245, 190, 30, 240), width=width // 2 or 1)
                draw.line([(x1 + width, y1), (x2 + width, y2)], fill=(245, 190, 30, 240), width=width // 2 or 1)
            else:
                draw.line([(x1, y1), (x2, y2)], fill=line_color, width=width)

        # Outer edge lines (solid white)
        draw.line([(vp_x - 30, vp_y), (-100, self.h)], fill=(240, 240, 240, 220), width=4)
        draw.line([(vp_x + 30, vp_y), (self.w + 100, self.h)], fill=(240, 240, 240, 220), width=4)

        # Ghat road crash barrier or guard stones
        if road_type == "mountain_ghat":
            for gy in range(horizon_y + 30, self.h, 45):
                ratio = (gy - horizon_y) / (self.h - horizon_y)
                gx = int((vp_x + 30) * (1 - ratio) + (self.w + 80) * ratio)
                gw = int(8 + 18 * ratio)
                gh = int(12 + 25 * ratio)
                draw.rectangle([gx, gy - gh, gx + gw, gy], fill=(220, 38, 38, 255))
                draw.rectangle([gx, gy - gh // 2, gx + gw, gy], fill=(255, 255, 255, 255))

    def _get_placement_slots(self, road_type: str, horizon_y: int) -> List[Dict[str, Any]]:
        """Precomputes realistic sign mounting slots along the left and right shoulders."""
        return [
            {"x": int(self.w * 0.82), "side": "right_near"},
            {"x": int(self.w * 0.12), "side": "left_near"},
            {"x": int(self.w * 0.72), "side": "right_medium"},
            {"x": int(self.w * 0.22), "side": "left_medium"},
            {"x": int(self.w * 0.62), "side": "right_far"},
            {"x": int(self.w * 0.35), "side": "left_far"}
        ]

    def _apply_lighting_shader(self, scene: Image.Image, lighting: str, horizon_y: int) -> Image.Image:
        """Applies realistic lighting optics and ambient color filters."""
        if lighting == "daylight":
            return scene

        if lighting == "cloudy":
            enh = ImageEnhance.Color(scene)
            scene = enh.enhance(0.78)
            bright = ImageEnhance.Brightness(scene)
            return bright.enhance(0.92)

        if lighting == "evening":
            # Golden hour warm overlay
            overlay = Image.new("RGBA", (self.w, self.h), (255, 140, 30, 45))
            scene = Image.alpha_composite(scene, overlay)
            contrast = ImageEnhance.Contrast(scene)
            return contrast.enhance(1.15)

        if lighting in ["night", "headlight_glare"]:
            # Dark ambient vignette
            night_mask = Image.new("RGBA", (self.w, self.h), (12, 14, 22, 215))
            
            # Car headlight illumination beam cone
            hl_draw = ImageDraw.Draw(night_mask)
            # Beam expands from bottom hood to center road
            beam_poly = [
                (self.w // 2 - 220, self.h),
                (self.w // 2 + 220, self.h),
                (self.w // 2 + 80, int(horizon_y + 40)),
                (self.w // 2 - 80, int(horizon_y + 40))
            ]
            hl_draw.polygon(beam_poly, fill=(255, 250, 220, 30))
            
            # Side beam splash (illuminates roadside signs)
            hl_draw.ellipse([self.w * 0.65, self.h * 0.40, self.w * 0.95, self.h * 0.85], fill=(255, 250, 220, 20))
            night_mask = night_mask.filter(ImageFilter.GaussianBlur(radius=25))
            scene = Image.alpha_composite(scene, night_mask)

            # Oncoming high-beam headlight glare
            if lighting == "headlight_glare":
                glare_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
                g_draw = ImageDraw.Draw(glare_layer)
                gx, gy = int(self.w * 0.44), int(horizon_y + 25)
                # Intense white-yellow hot spot
                g_draw.ellipse([gx - 35, gy - 25, gx + 35, gy + 25], fill=(255, 255, 250, 250))
                # Large optical halo
                g_draw.ellipse([gx - 180, gy - 120, gx + 180, gy + 120], fill=(255, 240, 180, 120))
                # Horizontal anamorphic lens flare streaks
                g_draw.line([(gx - 320, gy), (gx + 320, gy)], fill=(220, 235, 255, 180), width=6)
                g_draw.line([(gx - 500, gy), (gx + 500, gy)], fill=(200, 220, 255, 90), width=2)
                glare_layer = glare_layer.filter(ImageFilter.GaussianBlur(radius=8))
                scene = Image.alpha_composite(scene, glare_layer)

            return scene

        if lighting == "backlighting":
            # Sun directly behind horizon / sign silhouette
            sun_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            s_draw = ImageDraw.Draw(sun_layer)
            sx, sy = int(self.w * 0.65), int(horizon_y - 20)
            s_draw.ellipse([sx - 120, sy - 120, sx + 120, sy + 120], fill=(255, 245, 210, 160))
            sun_layer = sun_layer.filter(ImageFilter.GaussianBlur(radius=20))
            scene = Image.alpha_composite(scene, sun_layer)
            # Wash out global contrast
            bright = ImageEnhance.Brightness(scene)
            scene = bright.enhance(1.20)
            cont = ImageEnhance.Contrast(scene)
            return cont.enhance(0.75)

        return scene

    def _apply_weather_shader(self, scene: Image.Image, weather: str, horizon_y: int) -> Image.Image:
        """Applies rain streaks, fog scattering, or wet asphalt specular reflections."""
        if weather == "clear":
            return scene

        if weather == "fog":
            # Atmospheric depth fog (exponential contrast loss with distance)
            fog_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            f_draw = ImageDraw.Draw(fog_layer)
            # Density greatest at horizon, fading towards car hood
            for y in range(self.h):
                if y < horizon_y:
                    alpha = 180
                else:
                    dist_ratio = 1.0 - (y - horizon_y) / (self.h - horizon_y)
                    alpha = int(195 * (dist_ratio ** 1.3))
                f_draw.line([(0, y), (self.w, y)], fill=(220, 225, 230, alpha))
            
            fog_layer = fog_layer.filter(ImageFilter.GaussianBlur(radius=5))
            return Image.alpha_composite(scene, fog_layer)

        if weather == "rain":
            # Angled rain streaks
            rain_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            r_draw = ImageDraw.Draw(rain_layer)
            angle_dx = 8
            for _ in range(1200):
                rx = random.randint(-50, self.w + 50)
                ry = random.randint(0, self.h - 40)
                r_len = random.randint(18, 38)
                alpha = random.randint(70, 160)
                r_draw.line([(rx, ry), (rx + angle_dx, ry + r_len)], fill=(200, 220, 245, alpha), width=1)
                
            rain_layer = rain_layer.filter(ImageFilter.GaussianBlur(radius=0.7))
            scene = Image.alpha_composite(scene, rain_layer)
            
            # Lower contrast slightly
            cont = ImageEnhance.Contrast(scene)
            return cont.enhance(0.88)

        if weather == "wet_road":
            # Specular wet road sheen
            wet_layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            w_draw = ImageDraw.Draw(wet_layer)
            # Glossy streaks on road surface
            for _ in range(35):
                wy = random.randint(horizon_y + 40, self.h - 10)
                wx = random.randint(self.w // 4, int(self.w * 0.75))
                w_len = random.randint(40, 120)
                w_draw.line([(wx, wy), (wx + w_len, wy)], fill=(240, 245, 255, random.randint(35, 75)), width=random.randint(2, 5))
            wet_layer = wet_layer.filter(ImageFilter.GaussianBlur(radius=3.5))
            return Image.alpha_composite(scene, wet_layer)

        return scene

scene_generator = SceneGenerator()
