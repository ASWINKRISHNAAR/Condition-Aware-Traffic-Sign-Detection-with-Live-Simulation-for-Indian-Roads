"""
Benchmark and Ablation API Routes.
Provides ablation comparison metrics across all 7 model pipeline variants.
"""
from fastapi import APIRouter
from typing import Dict, Any
from pydantic import BaseModel

from app.models.ablation_data import get_ablation_summary, ABLATION_VARIANTS
from app.models.detector import detector

router = APIRouter()

class SetVariantRequest(BaseModel):
    variant_id: str

@router.get("/ablation")
def get_ablation_study() -> Dict[str, Any]:
    """
    Returns the complete 7-stage ablation study comparing Baseline YOLOv8n,
    P2 Head, CBAM, Condition-Aware FiLM, Re-Classifier, Distillation, and Video Voting.
    """
    summary = get_ablation_summary()
    summary["active_variant"] = detector.model_variant
    return summary

@router.post("/set-variant")
def set_active_variant(req: SetVariantRequest) -> Dict[str, Any]:
    """Switches the active detector model variant."""
    valid_ids = [v["id"] for v in ABLATION_VARIANTS]
    if req.variant_id not in valid_ids:
        return {"success": False, "error": f"Invalid variant. Choose from: {valid_ids}"}

    detector.set_variant(req.variant_id)
    return {
        "success": True,
        "active_variant": detector.model_variant,
        "message": f"Detector switched to {detector.model_variant}"
    }
