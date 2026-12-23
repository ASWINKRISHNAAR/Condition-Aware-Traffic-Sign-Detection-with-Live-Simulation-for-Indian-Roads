"""
Base data structures and utility functions for detection and evaluation.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class Detection(BaseModel):
    id: int
    class_id: int
    class_name: str
    confidence: float
    box: List[float]  # [x1, y1, x2, y2]
    is_priority: bool
    reclassified: bool = False
    original_class_name: Optional[str] = None
    distance_estimate: Optional[str] = None  # near, medium, far
    track_id: Optional[int] = None

class SceneConditionEstimate(BaseModel):
    lighting: str
    lighting_confidence: float
    weather: str
    weather_confidence: float
    road_type: Optional[str] = None

class DetectionResult(BaseModel):
    detections: List[Detection]
    condition: SceneConditionEstimate
    inference_time_ms: float
    fps: float
    model_variant: str
    device: str

class GroundTruthSign(BaseModel):
    id: int
    class_id: int
    class_name: str
    box: List[float]
    distance: str
    sign_condition: str
    is_priority: bool
    size_px: int

class HitMissItem(BaseModel):
    gt_id: int
    class_id: int
    class_name: str
    gt_box: List[float]
    pred_box: Optional[List[float]] = None
    pred_class_id: Optional[int] = None
    pred_class_name: Optional[str] = None
    confidence: Optional[float] = None
    iou: float = 0.0
    status: str  # HIT, MISSED, CONFUSED, FALSE_POSITIVE
    distance: str
    sign_condition: str
    diagnosis: str

def compute_iou(boxA: List[float], boxB: List[float]) -> float:
    """Computes Intersection over Union between two [x1, y1, x2, y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interWidth = max(0.0, xB - xA)
    interHeight = max(0.0, yB - yA)
    interArea = interWidth * interHeight

    boxAArea = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    unionArea = boxAArea + boxBArea - interArea
    if unionArea <= 0.0:
        return 0.0
    return interArea / unionArea

def match_gt_and_detections(
    ground_truth: List[Dict[str, Any]],
    detections: List[Detection],
    iou_threshold: float = 0.45
) -> Dict[str, Any]:
    """
    Matches ground truth signs against detections to diagnose hits, misses, confusions, and false alarms.
    """
    matched_gt = set()
    matched_det = set()
    items: List[HitMissItem] = []

    # Sort detections by confidence descending
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)

    # 1. Match GT with Best Detections
    for gt in ground_truth:
        gt_box = gt["box"]
        gt_cls = gt["class_id"]
        gt_name = gt["class_name"]
        best_iou = 0.0
        best_det = None
        best_det_idx = None

        for idx, det in enumerate(sorted_dets):
            if idx in matched_det:
                continue
            iou = compute_iou(gt_box, det.box)
            if iou > best_iou:
                best_iou = iou
                best_det = det
                best_det_idx = idx

        if best_iou >= iou_threshold and best_det is not None:
            matched_gt.add(gt["id"])
            matched_det.add(best_det_idx)
            
            if best_det.class_id == gt_cls:
                status = "HIT"
                diag = f"Successfully detected with {best_det.confidence*100:.1f}% confidence."
            else:
                status = "CONFUSED"
                diag = f"Detected location (IoU {best_iou:.2f}) but misclassified as '{best_det.class_name}'."

            items.append(HitMissItem(
                gt_id=gt["id"],
                class_id=gt_cls,
                class_name=gt_name,
                gt_box=gt_box,
                pred_box=best_det.box,
                pred_class_id=best_det.class_id,
                pred_class_name=best_det.class_name,
                confidence=best_det.confidence,
                iou=round(best_iou, 3),
                status=status,
                distance=gt.get("distance", "medium"),
                sign_condition=gt.get("sign_condition", "normal"),
                diagnosis=diag
            ))
        else:
            # Missed sign
            diag_reason = []
            if gt.get("distance") == "far":
                diag_reason.append("small/distant target (<32px)")
            if gt.get("sign_condition") in ["faded", "occluded", "dirty_damaged"]:
                diag_reason.append(gt.get("sign_condition"))
            diag_str = f"Missed sign: {', '.join(diag_reason)}" if diag_reason else "Missed sign under low contrast."

            items.append(HitMissItem(
                gt_id=gt["id"],
                class_id=gt_cls,
                class_name=gt_name,
                gt_box=gt_box,
                pred_box=None,
                pred_class_id=None,
                pred_class_name=None,
                confidence=None,
                iou=0.0,
                status="MISSED",
                distance=gt.get("distance", "medium"),
                sign_condition=gt.get("sign_condition", "normal"),
                diagnosis=diag_str
            ))

    # 2. Check for unmatched false positives
    for idx, det in enumerate(sorted_dets):
        if idx not in matched_det:
            items.append(HitMissItem(
                gt_id=-1,
                class_id=-1,
                class_name="Background / None",
                gt_box=[0.0, 0.0, 0.0, 0.0],
                pred_box=det.box,
                pred_class_id=det.class_id,
                pred_class_name=det.class_name,
                confidence=det.confidence,
                iou=0.0,
                status="FALSE_POSITIVE",
                distance="unknown",
                sign_condition="none",
                diagnosis=f"False positive detection '{det.class_name}' on background texture."
            ))

    total_gt = len(ground_truth)
    hits = sum(1 for item in items if item.status == "HIT")
    misses = sum(1 for item in items if item.status == "MISSED")
    confusions = sum(1 for item in items if item.status == "CONFUSED")
    fps = sum(1 for item in items if item.status == "FALSE_POSITIVE")

    # Generate human readable concise summary
    if total_gt == 0:
        summary = "No ground-truth signs in scene."
    elif hits == total_gt and fps == 0:
        summary = f"Perfect detection: {hits} of {total_gt} signs found with high confidence."
    else:
        miss_reasons = []
        for item in items:
            if item.status in ["MISSED", "CONFUSED"]:
                miss_reasons.append(f"{item.distance}, {item.sign_condition}")
        reasons_text = f" ({'; '.join(set(miss_reasons))})" if miss_reasons else ""
        summary = f"{hits} of {total_gt} signs found, {misses + confusions} missed/confused{reasons_text}."
        if fps > 0:
            summary += f" ({fps} false positive{'s' if fps > 1 else ''})"

    return {
        "items": [item.model_dump() for item in items],
        "total_gt": total_gt,
        "hits": hits,
        "misses": misses,
        "confusions": confusions,
        "false_positives": fps,
        "recall": round(hits / total_gt, 3) if total_gt > 0 else 1.0,
        "precision": round(hits / (hits + fps), 3) if (hits + fps) > 0 else 0.0,
        "summary": summary
    }
