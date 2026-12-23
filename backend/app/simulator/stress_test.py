"""
Stress Test Sweep Runner.
Executes systematic condition stress tests across the 8 priority safety-critical classes,
evaluating performance degradation across lighting, weather, and distance permutations.
"""
from typing import Dict, Any, List
from app.classes import PRIORITY_CLASSES, PRIORITY_IDS
from app.simulator.scene_generator import scene_generator
from app.models.detector import detector
from app.models.base import match_gt_and_detections

CONDITIONS_SUITE = [
    {"name": "Daylight / Clear", "lighting": "daylight", "weather": "clear", "road_type": "highway"},
    {"name": "Daylight / Dense Fog", "lighting": "daylight", "weather": "fog", "road_type": "mountain_ghat"},
    {"name": "Evening / Rain", "lighting": "evening", "weather": "rain", "road_type": "rural"},
    {"name": "Night / Clear", "lighting": "night", "weather": "clear", "road_type": "highway"},
    {"name": "Night / Headlight Glare", "lighting": "headlight_glare", "weather": "clear", "road_type": "city"},
    {"name": "Backlighting / Clear", "lighting": "backlighting", "weather": "clear", "road_type": "highway"},
    {"name": "Night / Wet Road", "lighting": "night", "weather": "wet_road", "road_type": "city"}
]

def run_stress_sweep(model_variant: str = "v7_video_voting") -> Dict[str, Any]:
    """
    Runs a multi-condition stress sweep evaluating the 8 priority classes.
    """
    original_variant = detector.model_variant
    detector.set_variant(model_variant)

    condition_results = []
    class_stats: Dict[str, Dict[str, int]] = {
        cls.name: {"total": 0, "hits": 0, "misses": 0} for cls in PRIORITY_CLASSES
    }

    total_scenes = len(CONDITIONS_SUITE)
    all_hits = 0
    all_gt = 0

    for idx, cond in enumerate(CONDITIONS_SUITE):
        # Generate scene with 4 priority signs
        test_classes = PRIORITY_IDS[:4] if idx % 2 == 0 else PRIORITY_IDS[4:]
        distances = ["near", "medium", "far", "medium"]

        scene_data = scene_generator.generate_scene(
            road_type=cond["road_type"],
            lighting=cond["lighting"],
            weather=cond["weather"],
            num_signs=len(test_classes),
            sign_classes=test_classes,
            sign_distances=distances,
            seed=42 + idx
        )

        det_result = detector.detect_image(
            image=scene_data["image"],
            ground_truth=scene_data["ground_truth"],
            scene_tags=scene_data["scene_tags"]
        )

        match_res = match_gt_and_detections(scene_data["ground_truth"], det_result.detections)

        hits = match_res["hits"]
        total = match_res["total_gt"]
        recall = round(hits / total, 3) if total > 0 else 1.0

        all_hits += hits
        all_gt += total

        # Track per class
        for item in match_res["items"]:
            cname = item.get("class_name")
            if cname in class_stats:
                class_stats[cname]["total"] += 1
                if item.get("status") == "HIT":
                    class_stats[cname]["hits"] += 1
                else:
                    class_stats[cname]["misses"] += 1

        condition_results.append({
            "condition_name": cond["name"],
            "lighting": cond["lighting"],
            "weather": cond["weather"],
            "road_type": cond["road_type"],
            "total_signs": total,
            "hits": hits,
            "misses": match_res["misses"],
            "confusions": match_res["confusions"],
            "recall": recall,
            "fps": det_result.fps,
            "latency_ms": det_result.inference_time_ms,
            "sample_image": scene_data["image_b64"]
        })

    # Restore variant
    detector.set_variant(original_variant)

    # Calculate per-class breakdown
    class_breakdown = []
    for cname, stats in class_stats.items():
        tot = stats["total"]
        h = stats["hits"]
        rec = round(h / tot, 3) if tot > 0 else 0.0
        class_breakdown.append({
            "class_name": cname,
            "total_evaluated": tot,
            "hits": h,
            "misses": stats["misses"],
            "recall": rec
        })

    overall_recall = round(all_hits / all_gt, 3) if all_gt > 0 else 0.0

    return {
        "model_variant": model_variant,
        "total_conditions_tested": total_scenes,
        "overall_recall": overall_recall,
        "condition_results": condition_results,
        "class_breakdown": class_breakdown,
        "summary": f"Evaluated {all_gt} sign instances across {total_scenes} challenging Indian road conditions. Overall Recall: {overall_recall * 100:.1f}%."
    }
