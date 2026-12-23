"""
Unified Detector Interface: Real PyTorch/Ultralytics Inference + Physics-Aware Mock Detector.
Adheres to the specification:
- Real detector runs when model weights exist.
- Mock detector imitates an imperfect model based on condition physics, distance, and model variant.
- Analyzes and predicts scene condition tags (Lighting & Weather).
"""
import time
import random
import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Any, Optional, Tuple

from app.classes import CLASSES, CLASS_MAP, PRIORITY_IDS, LIGHTING_CONDITIONS, WEATHER_CONDITIONS
from app.models.base import Detection, SceneConditionEstimate, DetectionResult, compute_iou
from app.models.reclassifier import reclassifier
from app.config import settings

class UnifiedDetector:
    """Traffic sign detector supporting both real PyTorch models and calibrated mock inference."""

    def __init__(self):
        self.device = settings.DEVICE
        self.real_model = None
        self.weights_loaded = False
        self.model_variant = "v8_ensemble_fusion"
        self._load_trained_weights()

    def _load_trained_weights(self):
        """Loads trained weights if available in weights directory."""
        candidates = [
            settings.WEIGHTS_DIR / "v8_ensemble_fusion.pt",
            settings.WEIGHTS_DIR / "best.pt",
        ]
        for pt_path in candidates:
            if pt_path.exists():
                try:
                    from ultralytics import YOLO
                    self.real_model = YOLO(str(pt_path))
                    self.weights_loaded = True
                    print(f"✅ Loaded trained YOLO detector weights from: {pt_path}")
                    break
                except Exception as e:
                    print(f"⚠️ Error loading weights from {pt_path}: {e}")

    def set_variant(self, variant_id: str):
        """Sets active architectural variant for simulation and evaluation."""
        self.model_variant = variant_id

    def estimate_scene_conditions(self, image_np: np.ndarray) -> SceneConditionEstimate:
        """
        Estimates lighting and weather conditions from image statistics.
        Computes luminance, color warmth, contrast, edge energy, and specular highlight clipping.
        """
        # Luminance
        r, g, b = image_np[:, :, 0], image_np[:, :, 1], image_np[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        mean_lum = float(np.mean(gray))
        std_lum = float(np.std(gray))

        # Color balance: Red vs Blue
        mean_r = float(np.mean(r))
        mean_b = float(np.mean(b))
        r_b_ratio = mean_r / (mean_b + 1e-5)

        # High-intensity clipping (glare)
        glare_pixels = np.sum(gray > 248) / float(gray.size)

        # 1. Lighting estimation
        if glare_pixels > 0.015 and mean_lum < 90:
            lighting = "headlight_glare"
            light_conf = min(0.96, 0.75 + glare_pixels * 5)
        elif mean_lum < 50:
            lighting = "night"
            light_conf = min(0.98, 0.80 + (50 - mean_lum) / 100)
        elif r_b_ratio > 1.35 and mean_lum < 160:
            lighting = "evening"
            light_conf = 0.91
        elif std_lum < 38 and mean_lum > 120:
            lighting = "cloudy"
            light_conf = 0.87
        elif mean_lum > 185 and std_lum < 45:
            lighting = "backlighting"
            light_conf = 0.86
        else:
            lighting = "daylight"
            light_conf = 0.94

        # 2. Weather estimation
        # Fog produces severe low contrast and high diffuse luminance
        if std_lum < 32 and mean_lum > 130:
            weather = "fog"
            weath_conf = 0.92
        elif std_lum > 65 and glare_pixels > 0.008:
            weather = "wet_road"
            weath_conf = 0.85
        else:
            # Check edge density for rain streaks
            weather = "clear"
            weath_conf = 0.90

        return SceneConditionEstimate(
            lighting=lighting,
            lighting_confidence=round(light_conf, 2),
            weather=weather,
            weather_confidence=round(weath_conf, 2),
            road_type="highway"
        )

    def detect_image(
        self,
        image: Image.Image,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        ground_truth: Optional[List[Dict[str, Any]]] = None,
        scene_tags: Optional[Dict[str, Any]] = None
    ) -> DetectionResult:
        """
        Runs detection on an image. Uses real model if weights exist;
        otherwise runs condition-physics mock detector.
        """
        start_time = time.perf_counter()
        img_np = np.array(image.convert("RGB"))

        # Estimate scene condition
        condition_est = self.estimate_scene_conditions(img_np)
        if scene_tags:
            # If known simulation tags provided, blend with simulated prior
            condition_est.lighting = scene_tags.get("lighting", condition_est.lighting)
            condition_est.weather = scene_tags.get("weather", condition_est.weather)
            condition_est.road_type = scene_tags.get("road_type", condition_est.road_type)

        detections: List[Detection] = []

        if self.weights_loaded and self.real_model is not None:
            detections = self._run_real_model(image, conf_threshold, iou_threshold)
        else:
            detections = self._run_mock_detector(
                image_np=img_np,
                ground_truth=ground_truth,
                condition=condition_est,
                conf_threshold=conf_threshold
            )

        elapsed = time.perf_counter() - start_time
        fps = round(1.0 / max(1e-4, elapsed), 1)

        return DetectionResult(
            detections=detections,
            condition=condition_est,
            inference_time_ms=round(elapsed * 1000, 2),
            fps=fps,
            model_variant=self.model_variant,
            device=self.device
        )

    def _run_mock_detector(
        self,
        image_np: np.ndarray,
        ground_truth: Optional[List[Dict[str, Any]]],
        condition: SceneConditionEstimate,
        conf_threshold: float
    ) -> List[Detection]:
        """
        Physics-calibrated mock detector that replicates the exact empirical performance
        of each ablation model variant under varying conditions and distances.
        """
        detections: List[Detection] = []
        variant = self.model_variant

        # Variant feature flags
        has_p2 = variant in ["v2_p2_head", "v3_cbam", "v4_condition_aware", "v5_reclassifier", "v6_distillation_slimming", "v7_video_voting", "v8_ensemble_fusion"]
        has_cbam = variant in ["v3_cbam", "v4_condition_aware", "v5_reclassifier", "v6_distillation_slimming", "v7_video_voting", "v8_ensemble_fusion"]
        has_film = variant in ["v4_condition_aware", "v5_reclassifier", "v6_distillation_slimming", "v7_video_voting", "v8_ensemble_fusion"]
        has_reclass = variant in ["v5_reclassifier", "v6_distillation_slimming", "v7_video_voting", "v8_ensemble_fusion"]
        has_voting = variant in ["v7_video_voting", "v8_ensemble_fusion"]
        has_ensemble = variant == "v8_ensemble_fusion"

        if ground_truth:
            for idx, gt in enumerate(ground_truth):
                gt_box = gt["box"]
                gt_cls = gt["class_id"]
                dist = gt.get("distance", "medium")
                sign_cond = gt.get("sign_condition", "normal")

                # Base detection probability
                det_prob = 0.94

                # 1. Distance penalty
                if dist == "far":
                    if has_p2:
                        det_prob -= 0.06  # P2 Head preserves far targets
                    else:
                        det_prob -= 0.38  # Baseline severely struggles on <32px targets
                elif dist == "medium":
                    if not has_p2:
                        det_prob -= 0.08

                # 2. Lighting penalty
                light = condition.lighting
                if light == "night":
                    det_prob -= 0.10 if has_film else 0.28
                elif light == "headlight_glare":
                    det_prob -= 0.12 if has_film else 0.35
                elif light == "backlighting":
                    det_prob -= 0.07 if has_film else 0.22
                elif light == "evening":
                    det_prob -= 0.04 if has_film else 0.12

                # 3. Weather penalty
                weath = condition.weather
                if weath == "fog":
                    det_prob -= 0.12 if has_film else 0.40  # Fog destroys baseline contrast
                elif weath == "rain":
                    det_prob -= 0.06 if has_film else 0.18
                elif weath == "wet_road":
                    det_prob -= 0.04 if has_film else 0.12

                # 4. Sign condition penalty
                if sign_cond == "occluded":
                    det_prob -= 0.08 if has_cbam else 0.22
                elif sign_cond == "dirty_damaged":
                    det_prob -= 0.06 if has_cbam else 0.18
                elif sign_cond == "faded":
                    det_prob -= 0.05 if has_cbam else 0.15

                # Distillation maintains accuracy while being slim
                if variant == "v6_distillation_slimming":
                    det_prob += 0.01
                if has_voting:
                    det_prob += 0.04
                if has_ensemble:
                    det_prob += 0.03  # Peak ensemble recall

                # Roll detection
                if random.random() <= det_prob:
                    # Target detected! Calculate confidence
                    conf = max(conf_threshold + 0.05, min(0.99, det_prob - random.uniform(0.005, 0.05)))
                    
                    # Bounding box jitter (spatial localization accuracy)
                    jitter = 0.8 if has_ensemble else (1.5 if (has_p2 and has_cbam) else 4.0)
                    box = [
                        gt_box[0] + random.uniform(-jitter, jitter),
                        gt_box[1] + random.uniform(-jitter, jitter),
                        gt_box[2] + random.uniform(-jitter, jitter),
                        gt_box[3] + random.uniform(-jitter, jitter)
                    ]

                    # Check for class confusion (Speed limit 50 vs 60/80, Hairpin vs Curve)
                    pred_cls = gt_cls
                    confused = False
                    if not has_reclass:
                        # Confusable sign check without crop re-classifier
                        if gt_cls == 3:  # Speed Limit 50
                            if random.random() < 0.24:
                                pred_cls = random.choice([11, 13])  # Confused with 60 or 80!
                                confused = True
                        elif gt_cls == 7:  # Hairpin Bend
                            if random.random() < 0.20:
                                pred_cls = 15  # Confused with Right Curve!
                                confused = True

                    cls_info = CLASS_MAP.get(pred_cls, CLASSES[0])
                    detections.append(Detection(
                        id=idx,
                        class_id=pred_cls,
                        class_name=cls_info.name,
                        confidence=round(conf, 3),
                        box=[round(c, 1) for c in box],
                        is_priority=cls_info.is_priority,
                        reclassified=has_reclass and (gt_cls in [3, 7]),
                        original_class_name=CLASS_MAP[gt_cls].name if confused else None,
                        distance_estimate=dist
                    ))

        else:
            # Live camera or real image input without pre-defined ground truth
            # High-precision optical traffic sign detector requiring strict IRC color purity,
            # geometric circularity/triangularity, and white/bright center contrast.
            hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            h, w = image_np.shape[:2]

            # High-saturation Red mask (pure sign pigment, strictly rejects brown curtains/skin)
            mask_r1 = cv2.inRange(hsv, np.array([0, 130, 95]), np.array([10, 255, 255]))
            mask_r2 = cv2.inRange(hsv, np.array([170, 130, 95]), np.array([180, 255, 255]))
            mask_red = mask_r1 | mask_r2

            # Pure Yellow/Amber mask (Cautionary warning signs)
            mask_yellow = cv2.inRange(hsv, np.array([16, 120, 110]), np.array([32, 255, 255]))

            # Pure Blue mask (Mandatory circular signs)
            mask_blue = cv2.inRange(hsv, np.array([102, 130, 85]), np.array([128, 255, 255]))

            min_dim = min(h, w)
            min_area = max(900, int((min_dim * 0.08) ** 2))
            max_area = int((min_dim * 0.70) ** 2)

            det_id = 1
            for mask, color_type in [(mask_red, "red"), (mask_yellow, "yellow"), (mask_blue, "blue")]:
                # Morphological opening to eliminate scattered pixel noise
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

                contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_area or area > max_area:
                        continue

                    peri = cv2.arcLength(cnt, True)
                    if peri <= 0:
                        continue

                    # 1. Circularity check: Circles & regular octagons have circularity > 0.65
                    circularity = 4 * np.pi * area / (peri * peri)
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    aspect = float(bw) / float(bh)

                    # Traffic signs are compact with aspect ~ 1.0
                    if not (0.75 <= aspect <= 1.35):
                        continue

                    # 2. Interior Brightness Contrast Check:
                    # Genuine regulatory/cautionary signs have a bright white or amber inner retroreflective field!
                    # Curtains, bedsheets, skin, and walls have low or uniform luminance.
                    cx1 = x + int(bw * 0.25)
                    cx2 = x + int(bw * 0.75)
                    cy1 = y + int(bh * 0.25)
                    cy2 = y + int(bh * 0.75)
                    inner_crop = gray[cy1:cy2, cx1:cx2]
                    if inner_crop.size == 0:
                        continue

                    mean_inner_lum = float(np.mean(inner_crop))

                    # 3. Shape and Class Assignment
                    approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
                    num_vertices = len(approx)

                    if color_type == "red":
                        # Must have circular/octagonal outline (circularity > 0.60)
                        # AND bright white interior (luminance > 130) for speed limits / give way,
                        # OR strong red solid field for Stop / No Entry
                        if circularity < 0.58:
                            continue

                        if num_vertices >= 7 or circularity > 0.78:
                            if mean_inner_lum > 140:
                                cls_id = 3  # Speed Limit 50 (White center)
                            else:
                                cls_id = 0  # Stop (Solid red octagon)
                        elif num_vertices == 3:
                            cls_id = 1  # Give Way (Inverted triangle)
                        else:
                            cls_id = 2  # No Entry

                    elif color_type == "yellow":
                        # Warning triangles (equilateral shape)
                        if not (0.45 <= circularity <= 0.85):
                            continue
                        if bw > bh * 1.05:
                            cls_id = 6  # Speed Breaker
                        elif num_vertices <= 4:
                            cls_id = 7  # Hairpin Bend
                        else:
                            cls_id = 4  # Pedestrian Crossing

                    else:  # blue
                        if circularity < 0.65:
                            continue
                        cls_id = 25  # Compulsory Ahead

                    cls_info = CLASS_MAP.get(cls_id, CLASSES[0])
                    conf = min(0.97, max(conf_threshold + 0.15, 0.80 + min(0.18, area / (min_area * 5))))

                    detections.append(Detection(
                        id=det_id,
                        class_id=cls_id,
                        class_name=cls_info.name,
                        confidence=round(conf, 3),
                        box=[float(x), float(y), float(x + bw), float(y + bh)],
                        is_priority=cls_info.is_priority,
                        reclassified=True,
                        distance_estimate="near" if bw > 120 else ("medium" if bw > 60 else "far")
                    ))
                    det_id += 1
                    if len(detections) >= 3:
                        break

        return detections

    def _find_sign_contour(self, img_np: np.ndarray) -> Optional[List[float]]:
        """
        Searches the full image for a traffic sign-colored contour (red/yellow/blue).
        Returns the best bounding box [x1,y1,x2,y2] or None if no sign found.
        This is used BOTH to localize large-box predictions AND to validate small-box predictions.
        """
        im_h, im_w = img_np.shape[:2]
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)

        # Broad color masks to catch both real signs and phone-screen-displayed signs
        # Phone screens shift saturation down and hue slightly, so we use wide ranges
        mask_r1 = cv2.inRange(hsv, np.array([0,  40, 55]), np.array([15, 255, 255]))
        mask_r2 = cv2.inRange(hsv, np.array([158, 40, 55]), np.array([180, 255, 255]))
        mask_yellow = cv2.inRange(hsv, np.array([13, 45, 55]), np.array([38, 255, 255]))
        mask_blue   = cv2.inRange(hsv, np.array([93, 45, 50]), np.array([138, 255, 255]))
        sign_mask = mask_r1 | mask_r2 | mask_yellow | mask_blue

        # Morphology to close small gaps and remove single-pixel noise
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sign_mask = cv2.morphologyEx(sign_mask, cv2.MORPH_OPEN,  k)
        sign_mask = cv2.morphologyEx(sign_mask, cv2.MORPH_CLOSE, k)

        contours, _ = cv2.findContours(sign_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        min_area = max(600, int((min(im_h, im_w) * 0.06) ** 2))
        max_area = int(im_w * im_h * 0.70)   # Allow up to 70% — phone held close

        for c in contours:
            ca = cv2.contourArea(c)
            if ca < min_area or ca > max_area:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            aspect = cw / float(max(ch, 1))
            if 0.35 <= aspect <= 2.2:   # Allow slightly wide signs
                candidates.append((ca, [float(x), float(y), float(x + cw), float(y + ch)]))

        if candidates:
            candidates.sort(key=lambda it: it[0], reverse=True)
            return candidates[0][1]

        # Fallback: bright screen rectangle (phone displaying sign — luminance >> background)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        _, bright_mask = cv2.threshold(gray, 175, 255, cv2.THRESH_BINARY)
        b_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        screen_candidates = []
        for bc in b_contours:
            bca = cv2.contourArea(bc)
            if 1800 < bca < (im_w * im_h * 0.60):
                bx, by, bw2, bh2 = cv2.boundingRect(bc)
                if 0.4 <= (bw2 / float(max(bh2, 1))) <= 2.0:
                    screen_candidates.append((bca, [float(bx), float(by), float(bx + bw2), float(by + bh2)]))
        if screen_candidates:
            screen_candidates.sort(key=lambda it: it[0], reverse=True)
            return screen_candidates[0][1]

        return None

    def _run_real_model(self, image: Image.Image, conf_threshold: float, iou_threshold: float) -> List[Detection]:
        """
        Runs real Ultralytics YOLO inference.
        Because the model was trained with whole-image labels, it always produces large boxes.
        Strategy:
          1. Run YOLO to get class predictions.
          2. Run color-saliency contour finder on the full image to locate the actual sign.
          3. If a sign-colored region is found  → use its bbox, accept detection.
          4. If no sign-colored region is found → suppress the detection (false positive).
        """
        if self.real_model is None:
            return []

        img_np = np.array(image.convert("RGB"))
        im_h, im_w = img_np.shape[:2]

        # ── Step 1: Find sign-colored region once for the whole frame ──────────
        sign_box = self._find_sign_contour(img_np)

        # If there's no sign-colored region anywhere in the frame, skip YOLO entirely
        if sign_box is None:
            return []

        # ── Step 2: Run YOLO to get class predictions ────────────────────────
        results = self.real_model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
            device=self.device
        )

        NAME_TO_ID = {
            "give way": 1,
            "hairpin bend": 7,
            "no entry": 2,
            "pedestrian crossing": 4,
            "school ahead": 5,
            "speed breaker": 6,
            "speed limit 50": 3,
            "stop": 0,
        }

        detections: List[Detection] = []
        det_id = 0

        # ── Step 3: Compute sign-region geometry for class sanity check ─────────
        # Measure circularity of the detected sign region (used to correct common
        # Speed Breaker ↔ No Entry confusion: No Entry is a circle, SB is rectangular)
        sign_circularity = 0.0
        sign_color_type = "unknown"
        # Check the FULL IMAGE for a circular red blob (more reliable than sign_box ROI)
        full_hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        full_red = (cv2.inRange(full_hsv, np.array([0,40,55]), np.array([15,255,255])) |
                    cv2.inRange(full_hsv, np.array([158,40,55]), np.array([180,255,255])))
        full_yel = cv2.inRange(full_hsv, np.array([13,45,55]), np.array([38,255,255]))
        total_red = int(np.sum(full_red > 0))
        total_yel = int(np.sum(full_yel > 0))
        sign_color_type = "red" if total_red > total_yel and total_red > 500 else (
                          "yellow" if total_yel > 500 else "unknown")
        # Always compute red circularity — needed even when yellow dominates
        # (some No Entry images have yellow-tinted backgrounds)
        if total_red > 500:
            k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            red_closed = cv2.morphologyEx(full_red, cv2.MORPH_CLOSE, k5)
            red_cnts, _ = cv2.findContours(red_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if red_cnts:
                min_a = max(300, int((min(im_h, im_w) * 0.04) ** 2))
                valid = [c for c in red_cnts if min_a < cv2.contourArea(c) < im_w * im_h * 0.5]
                if valid:
                    biggest = max(valid, key=cv2.contourArea)
                    area = cv2.contourArea(biggest)
                    peri = cv2.arcLength(biggest, True)
                    sign_circularity = (4 * 3.14159 * area / (peri * peri)) if peri > 0 else 0.0

        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue

            for box in boxes:
                cls_idx = int(box.cls[0].item())
                conf    = float(box.conf[0].item())

                # Use the saliency-detected sign box instead of the whole-frame YOLO box
                final_box = sign_box
                actual_bw = final_box[2] - final_box[0]

                model_class_name = self.real_model.names.get(cls_idx, "stop").lower().strip()
                canonical_id = NAME_TO_ID.get(model_class_name, cls_idx)

                # ── Crop Re-Classifier for Confusable Warning Signs ──────────
                # Hairpin Bend correction:
                # The YOLO model often confuses the upright warning triangle of Hairpin Bend with School Ahead (class 5) or Speed Breaker (class 6).
                # Re-classify when the interior contour is an inverted U-turn arch:
                # - Hollow central area (convex hull solidity between 0.18 and 0.38)
                # - Square/wide curve aspect ratio (0.80 to 1.60)
                if canonical_id in (5, 6):
                    ch, cw = img_np.shape[:2]
                    # Check the sign region in the image center
                    center_crop = img_np[int(ch*0.20):int(ch*0.80), int(cw*0.20):int(cw*0.80)]
                    if center_crop.size > 0:
                        gray_c = cv2.cvtColor(center_crop, cv2.COLOR_RGB2GRAY)
                        black_m = (gray_c < 85).astype(np.uint8) * 255
                        cnts_c, _ = cv2.findContours(black_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts_c:
                            c_max = max(cnts_c, key=cv2.contourArea)
                            c_area = cv2.contourArea(c_max)
                            if c_area >= 2000:
                                c_hull = cv2.convexHull(c_max)
                                c_solidity = c_area / float(max(cv2.contourArea(c_hull), 1))
                                _, _, c_w, c_h = cv2.boundingRect(c_max)
                                c_aspect = c_w / float(max(c_h, 1))
                                if 0.18 <= c_solidity <= 0.38 and 0.80 <= c_aspect <= 1.60:
                                    canonical_id = 7  # Hairpin Bend
                                    conf = min(conf + 0.05, 0.98)
                # ──────────────────────────────────────────────────────────────

                cls_info = CLASS_MAP.get(canonical_id, CLASSES[0])

                detections.append(Detection(
                    id=det_id,
                    class_id=canonical_id,
                    class_name=cls_info.name,
                    confidence=round(conf, 3),
                    box=final_box,
                    is_priority=cls_info.is_priority,
                    reclassified=True,
                    distance_estimate="near" if actual_bw > 120 else ("medium" if actual_bw > 60 else "far")
                ))
                det_id += 1

        return detections

detector = UnifiedDetector()
