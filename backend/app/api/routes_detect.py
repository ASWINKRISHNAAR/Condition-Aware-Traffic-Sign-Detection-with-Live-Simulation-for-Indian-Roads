"""
Inference API Routes for Image and Video Detection.
Supports raw inference, annotated visual rendering, and temporal video voting.
"""
import io
import time
import base64
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import Response
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

from app.models.detector import detector
from app.models.tracker import VideoVotingTracker
from app.models.base import Detection
from app.simulator.sign_renderer import get_font
from app.simulator.scene_generator import scene_generator
from app.classes import CLASS_MAP, PRIORITY_IDS

router = APIRouter()

class ImageDetectRequest(BaseModel):
    image_b64: Optional[str] = None
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    variant: Optional[str] = None

@router.get("/presets")
def get_presets() -> List[Dict[str, Any]]:
    """Returns preset Indian driving scenes for instant testing."""
    presets = [
        {"id": "day_highway", "name": "Daylight Highway (Speed Limit 50 & Stop)", "road": "highway", "lighting": "daylight", "weather": "clear", "signs": [3, 0], "distances": ["medium", "near"]},
        {"id": "night_glare", "name": "Night Headlight Glare (Give Way & Pedestrian)", "road": "city", "lighting": "headlight_glare", "weather": "clear", "signs": [1, 4], "distances": ["near", "medium"]},
        {"id": "fog_ghat", "name": "Dense Fog Ghat Road (Hairpin Bend & Speed Breaker)", "road": "mountain_ghat", "lighting": "daylight", "weather": "fog", "signs": [7, 6], "distances": ["far", "medium"]},
        {"id": "rain_rural", "name": "Heavy Rain Rural (School Ahead & No Entry)", "road": "rural", "lighting": "evening", "weather": "rain", "signs": [5, 2], "distances": ["medium", "far"]}
    ]
    return presets

@router.get("/preset/{preset_id}")
def load_preset(preset_id: str) -> Dict[str, Any]:
    """Generates and returns image and detections for a preset."""
    mapping = {
        "day_highway": {"road": "highway", "lighting": "daylight", "weather": "clear", "signs": [3, 0], "distances": ["medium", "near"]},
        "night_glare": {"road": "city", "lighting": "headlight_glare", "weather": "clear", "signs": [1, 4], "distances": ["near", "medium"]},
        "fog_ghat": {"road": "mountain_ghat", "lighting": "daylight", "weather": "fog", "signs": [7, 6], "distances": ["far", "medium"]},
        "rain_rural": {"road": "rural", "lighting": "evening", "weather": "rain", "signs": [5, 2], "distances": ["medium", "far"]}
    }
    cfg = mapping.get(preset_id, mapping["day_highway"])
    scene = scene_generator.generate_scene(
        road_type=cfg["road"],
        lighting=cfg["lighting"],
        weather=cfg["weather"],
        num_signs=len(cfg["signs"]),
        sign_classes=cfg["signs"],
        sign_distances=cfg["distances"],
        seed=101
    )
    det_res = detector.detect_image(
        image=scene["image"],
        ground_truth=scene["ground_truth"],
        scene_tags=scene["scene_tags"]
    )
    return {
        "image_b64": scene["image_b64"],
        "detections": [d.model_dump() for d in det_res.detections],
        "condition": det_res.condition.model_dump(),
        "inference_time_ms": det_res.inference_time_ms,
        "fps": det_res.fps,
        "ground_truth": scene["ground_truth"]
    }

@router.post("/image")
async def detect_image_endpoint(
    file: Optional[UploadFile] = File(None),
    image_b64: Optional[str] = Form(None),
    conf_threshold: float = Form(0.35),
    iou_threshold: float = Form(0.45),
    variant: Optional[str] = Form(None)
) -> Dict[str, Any]:
    """
    Detects traffic signs in an uploaded image or base64 image.
    """
    if variant:
        detector.set_variant(variant)

    try:
        if file:
            content = await file.read()
            image = Image.open(io.BytesIO(content)).convert("RGB")
        elif image_b64:
            if "," in image_b64:
                image_b64 = image_b64.split(",")[1]
            img_data = base64.b64decode(image_b64)
            image = Image.open(io.BytesIO(img_data)).convert("RGB")
        else:
            raise HTTPException(status_code=400, detail="Either file or image_b64 must be provided")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {str(e)}")

    det_res = detector.detect_image(
        image=image,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold
    )

    return {
        "detections": [d.model_dump() for d in det_res.detections],
        "condition": det_res.condition.model_dump(),
        "inference_time_ms": det_res.inference_time_ms,
        "fps": det_res.fps,
        "model_variant": det_res.model_variant,
        "device": det_res.device,
        "count": len(det_res.detections)
    }

@router.post("/annotated-image")
async def detect_annotated_image_endpoint(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.35),
    variant: Optional[str] = Form(None)
):
    """
    Detects traffic signs and returns the annotated JPEG image with bounding boxes and labels.
    """
    if variant:
        detector.set_variant(variant)

    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")

    det_res = detector.detect_image(image=image, conf_threshold=conf_threshold)

    # Annotate image
    draw = ImageDraw.Draw(image)
    font = get_font(18, bold=True)
    cond_font = get_font(20, bold=True)

    # Draw HUD top bar with estimated condition
    cond = det_res.condition
    hud_text = f"Condition: {cond.lighting.upper()} | {cond.weather.upper()} | FPS: {det_res.fps}"
    draw.rectangle([10, 10, 480, 46], fill=(15, 23, 42, 210))
    draw.text((20, 16), hud_text, font=cond_font, fill=(56, 189, 248))

    for det in det_res.detections:
        x1, y1, x2, y2 = det.box
        color = (220, 38, 38) if det.is_priority else (37, 99, 235)
        # Bounding box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Label badge
        label = f"{det.class_name} {int(det.confidence * 100)}%"
        if det.reclassified:
            label += " [Verified]"
        bbox = draw.textbbox((0, 0), label, font=font)
        lw = bbox[2] - bbox[0] + 12
        lh = bbox[3] - bbox[1] + 8
        label_y = max(0, y1 - lh)
        draw.rectangle([x1, label_y, x1 + lw, label_y + lh], fill=color)
        draw.text((x1 + 6, label_y + 4), label, font=font, fill=(255, 255, 255))

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return Response(content=buf.getvalue(), media_type="image/jpeg")

@router.post("/video-simulation")
def simulate_video_stream(
    num_frames: int = 30,
    road_type: str = "highway",
    lighting: str = "daylight",
    weather: str = "clear",
    enable_voting: bool = True
) -> Dict[str, Any]:
    """
    Simulates a sequence of driving video frames approaching traffic signs,
    demonstrating tracking, coordinate EMA, and voting flicker suppression.
    """
    tracker = VideoVotingTracker()
    frames_results = []
    
    # 2 signs placed: one static, one appearing at frame 10
    total_flickers_suppressed = 0

    for f_idx in range(num_frames):
        # Generate progressive frame where sign approaches vehicle (growing in size)
        progress = f_idx / num_frames
        sign_size = int(28 + progress * 80)
        
        # Base detection
        raw_dets = [
            Detection(
                id=1,
                class_id=3,  # Speed Limit 50
                class_name="Speed Limit 50",
                confidence=round(0.75 + progress * 0.20, 2),
                box=[
                    float(680 - progress * 40),
                    float(260 + progress * 120),
                    float(680 - progress * 40 + sign_size),
                    float(260 + progress * 120 + sign_size)
                ],
                is_priority=True
            )
        ]

        # In frame 14, simulate a momentary glare/wiper blade drop
        if f_idx == 14:
            raw_dets = []

        # In frame 8, simulate a single-frame false-positive flicker on background
        if f_idx == 8:
            raw_dets.append(Detection(
                id=99,
                class_id=0,
                class_name="Stop",
                confidence=0.48,
                box=[200.0, 320.0, 240.0, 360.0],
                is_priority=True
            ))

        frame_tracker_out = tracker.process_frame(raw_dets)
        total_flickers_suppressed += frame_tracker_out["suppressed_flickers"]

        frames_results.append({
            "frame": f_idx + 1,
            "raw_count": len(raw_dets),
            "voted_count": len(frame_tracker_out["voted_detections"]),
            "raw_detections": frame_tracker_out["raw_detections"],
            "voted_detections": frame_tracker_out["voted_detections"] if enable_voting else frame_tracker_out["raw_detections"],
            "active_tracks": frame_tracker_out["active_tracks_count"]
        })

    return {
        "total_frames": num_frames,
        "enable_voting": enable_voting,
        "total_flickers_suppressed": total_flickers_suppressed,
        "frames": frames_results,
        "summary": f"Processed {num_frames} frames. Temporal voting eliminated {total_flickers_suppressed} false-positive flicker(s) and bridged momentary occlusion."
    }
