"""
Information and Metadata API Routes.
Provides health check, taxonomy classes, condition options, and model variants.
"""
from fastapi import APIRouter
from typing import Dict, Any, List

from app.classes import CLASSES, PRIORITY_CLASSES, ROAD_TYPES, LIGHTING_CONDITIONS, WEATHER_CONDITIONS, SIGN_CONDITIONS
from app.models.ablation_data import ABLATION_VARIANTS
from app.models.detector import detector
from app.config import settings

router = APIRouter()

@router.get("/health")
def get_health() -> Dict[str, Any]:
    """Returns system status, execution device, and active model variant."""
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "device": detector.device,
        "weights_loaded": detector.weights_loaded,
        "active_variant": detector.model_variant,
        "mode": "Real Model" if detector.weights_loaded else "Mock Detector (Physics-Calibrated Simulator)"
    }

@router.get("/classes")
def get_classes() -> Dict[str, Any]:
    """Returns all 30 classes with the 8 priority safety-critical classes tagged."""
    return {
        "total_classes": len(CLASSES),
        "priority_classes_count": len(PRIORITY_CLASSES),
        "priority_classes": [c.model_dump() for c in PRIORITY_CLASSES],
        "all_classes": [c.model_dump() for c in CLASSES]
    }

@router.get("/conditions")
def get_conditions() -> Dict[str, Any]:
    """Returns available road types, lighting conditions, and weather options."""
    return {
        "road_types": ROAD_TYPES,
        "lighting_conditions": LIGHTING_CONDITIONS,
        "weather_conditions": WEATHER_CONDITIONS,
        "sign_conditions": SIGN_CONDITIONS
    }

@router.get("/variants")
def get_variants() -> List[Dict[str, Any]]:
    """Returns all 7 pipeline variants with descriptions."""
    return [
        {
            "id": v["id"],
            "name": v["name"],
            "short_name": v["short_name"],
            "description": v["description"]
        }
        for v in ABLATION_VARIANTS
    ]
