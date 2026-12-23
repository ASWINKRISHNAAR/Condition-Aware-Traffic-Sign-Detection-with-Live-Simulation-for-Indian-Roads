"""
Simulation API Routes for Interactive Scene Generation and Condition Stress Testing.
"""
from fastapi import APIRouter
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from app.simulator.scene_generator import scene_generator
from app.simulator.stress_test import run_stress_sweep
from app.models.detector import detector
from app.models.base import match_gt_and_detections

router = APIRouter()

class SimulationGenerateRequest(BaseModel):
    road_type: str = Field("highway", description="highway, city, rural, mountain_ghat")
    lighting: str = Field("daylight", description="daylight, cloudy, evening, night, headlight_glare, backlighting")
    weather: str = Field("clear", description="clear, rain, fog, wet_road")
    num_signs: int = Field(2, ge=1, le=6)
    sign_classes: Optional[List[int]] = None
    sign_distances: Optional[List[str]] = None
    seed: Optional[int] = None
    model_variant: Optional[str] = None
    conf_threshold: float = 0.35

class StressSweepRequest(BaseModel):
    model_variant: str = "v7_video_voting"

@router.post("/generate")
def generate_simulation_scene(req: SimulationGenerateRequest) -> Dict[str, Any]:
    """
    Generates a synthetic Indian road scene with specified environmental parameters,
    runs the detector, and returns the image, ground truth boxes, detections,
    hit/miss diagnosis, and performance metrics.
    """
    if req.model_variant:
        detector.set_variant(req.model_variant)

    # 1. Procedurally generate scene
    scene = scene_generator.generate_scene(
        road_type=req.road_type,
        lighting=req.lighting,
        weather=req.weather,
        num_signs=req.num_signs,
        sign_classes=req.sign_classes,
        sign_distances=req.sign_distances,
        seed=req.seed
    )

    # 2. Run detector (real model or physics mock)
    det_res = detector.detect_image(
        image=scene["image"],
        conf_threshold=req.conf_threshold,
        ground_truth=scene["ground_truth"],
        scene_tags=scene["scene_tags"]
    )

    # 3. Match ground truth against detections
    match_analysis = match_gt_and_detections(
        ground_truth=scene["ground_truth"],
        detections=det_res.detections
    )

    return {
        "image_b64": scene["image_b64"],
        "width": scene["width"],
        "height": scene["height"],
        "scene_tags": scene["scene_tags"],
        "ground_truth": scene["ground_truth"],
        "detections": [d.model_dump() for d in det_res.detections],
        "condition_estimate": det_res.condition.model_dump(),
        "hit_miss_analysis": match_analysis,
        "summary": match_analysis["summary"],
        "inference_time_ms": det_res.inference_time_ms,
        "fps": det_res.fps,
        "model_variant": det_res.model_variant,
        "is_mock": not detector.weights_loaded
    }

@router.post("/stress-sweep")
def execute_stress_sweep(req: StressSweepRequest) -> Dict[str, Any]:
    """
    Executes a stress sweep across 6 challenging environmental conditions
    for all 8 priority classes, returning degradation analysis and charts data.
    """
    return run_stress_sweep(model_variant=req.model_variant)

class CustomSimulateRequest(BaseModel):
    lighting: str = "daylight"
    weather: str = "clear"
    conf_threshold: float = 0.25
    sample_index: Optional[int] = None
    class_filter: Optional[str] = None
    image_b64: Optional[str] = None

def _get_balanced_test_files(test_dir: Path) -> List[Path]:
    """Returns balanced representative samples across all 8 classes from test directory."""
    all_files = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    # Group by class prefix
    from collections import defaultdict
    class_groups = defaultdict(list)
    for f in all_files:
        # e.g. Give_Way_001.jpg -> Give_Way
        parts = f.stem.rsplit("_", 1)
        prefix = parts[0] if len(parts) > 1 else f.stem
        class_groups[prefix].append(f)
    
    # Sort files in each class
    for prefix in class_groups:
        class_groups[prefix].sort(key=lambda x: x.name)
    
    # Take up to 15 diverse samples per class (120 total samples covering all 8 classes)
    balanced_files: List[Path] = []
    for prefix in sorted(class_groups.keys()):
        balanced_files.extend(class_groups[prefix][:15])
    
    return balanced_files if balanced_files else sorted(all_files)

@router.get("/dataset-samples")
def get_dataset_samples() -> Dict[str, Any]:
    """Returns list of real dataset images available for simulation testing."""
    test_dir = Path("data/yolo/images/test")
    if not test_dir.exists():
        test_dir = Path("backend/data/yolo/images/test")
    
    files = _get_balanced_test_files(test_dir)
    total_in_dir = len(list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png")))
    samples = []
    for f in files:
        samples.append({
            "filename": f.name,
            "path": str(f.as_posix()),
            "name": f.stem.replace("dataset_set2__", "").replace("_", " ").title()
        })
    return {"total": total_in_dir, "samples": samples}

@router.post("/custom-simulate")
def custom_simulate_scene(req: CustomSimulateRequest) -> Dict[str, Any]:
    """
    Applies custom environmental condition shaders (rain, fog, night, glare)
    onto a real image from the dataset, user upload, or camera frame,
    and runs real-time inference with the trained model.
    """
    import io
    import glob
    import base64
    from pathlib import Path
    from PIL import Image

    # 1. Obtain base image
    if req.image_b64:
        img_data = base64.b64decode(req.image_b64.split(",")[-1])
        base_img = Image.open(io.BytesIO(img_data)).convert("RGBA")
    else:
        test_dir = Path("data/yolo/images/test")
        if not test_dir.exists():
            test_dir = Path("backend/data/yolo/images/test")
        files = _get_balanced_test_files(test_dir)
        if not files:
            # fallback to blank or generator
            scene = scene_generator.generate_scene(lighting=req.lighting, weather=req.weather)
            base_img = scene["image"].convert("RGBA")
        else:
            idx = req.sample_index if req.sample_index is not None and 0 <= req.sample_index < len(files) else 0
            base_img = Image.open(files[idx]).convert("RGBA")

    # Standardize image size for simulator shader rendering (1280x720)
    # Use letterbox (aspect-ratio preserving) to avoid distortion misclassification
    orig_w, orig_h = base_img.size
    target_w, target_h = 1280, 720
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    resized = base_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    sim_canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 255))
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    sim_canvas.paste(resized, (paste_x, paste_y))
    horizon_y = int(target_h * 0.44)

    # 2. Apply realistic condition shaders (lighting & weather) — for display only
    simulated_img = scene_generator._apply_lighting_shader(sim_canvas, req.lighting, horizon_y)
    simulated_img = scene_generator._apply_weather_shader(simulated_img, req.weather, horizon_y)
    simulated_rgb = simulated_img.convert("RGB")

    # 3. Run real detector directly on the unpadded, pre-shader base image
    #    (YOLO was trained on clean square images without black letterbox padding)
    det_res = detector.detect_image(
        image=base_img.convert("RGB"),
        conf_threshold=req.conf_threshold,
        scene_tags={"lighting": req.lighting, "weather": req.weather}
    )

    # Scale detection bounding boxes from base_img coordinates to sim_canvas letterbox coordinates
    scaled_detections = []
    for d in det_res.detections:
        d_dict = d.model_dump()
        d_dict["box"] = [
            round(d.box[0] * scale + paste_x, 1),
            round(d.box[1] * scale + paste_y, 1),
            round(d.box[2] * scale + paste_x, 1),
            round(d.box[3] * scale + paste_y, 1),
        ]
        scaled_detections.append(d_dict)

    # 4. Encode result image to base64
    buf = io.BytesIO()
    simulated_rgb.save(buf, format="JPEG", quality=90)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "image_b64": f"data:image/jpeg;base64,{b64_str}",
        "width": 1280,
        "height": 720,
        "lighting": req.lighting,
        "weather": req.weather,
        "detections": scaled_detections,
        "condition_estimate": det_res.condition.model_dump(),
        "inference_time_ms": det_res.inference_time_ms,
        "fps": det_res.fps,
        "model_variant": det_res.model_variant,
        "is_mock": not detector.weights_loaded
    }
