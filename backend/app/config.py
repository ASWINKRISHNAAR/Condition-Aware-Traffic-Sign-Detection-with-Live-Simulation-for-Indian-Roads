"""
Configuration for Condition-Aware Indian Traffic Sign Detection and Live Simulation.
Allows customizing the focus priority classes, condition spaces, and model settings.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Condition-Aware Indian Traffic Sign Detector"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    
    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    WEIGHTS_DIR: Path = BASE_DIR / "weights"
    CACHE_DIR: Path = BASE_DIR / "cache"
    STATIC_DIR: Path = BASE_DIR / "static"
    
    # Default model configuration
    DEFAULT_CONF_THRESHOLD: float = 0.35
    DEFAULT_IOU_THRESHOLD: float = 0.45
    INPUT_SIZE: int = 640
    DEVICE: str = "cuda" if os.environ.get("USE_CUDA", "0") == "1" else "cpu"
    
    # Priority classes focus list (can be adjusted here dynamically)
    PRIORITY_CLASS_IDS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7]
    
    # Simulation settings
    SIM_WIDTH: int = 1280
    SIM_HEIGHT: int = 720
    
    class Config:
        env_file = ".env"

settings = Settings()

# Ensure directories exist
for folder in [settings.DATA_DIR, settings.WEIGHTS_DIR, settings.CACHE_DIR, settings.STATIC_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
