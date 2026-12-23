"""
Baseline YOLOv8n Training Script.
Sets fliplr=0.0 to strictly disable horizontal flipping.
"""
import os
import sys
from pathlib import Path

def train_baseline_yolov8(
    data_yaml: str = "data/synthetic_yolo/data.yaml",
    epochs: int = 50,
    batch_size: int = 16,
    imgsz: int = 640,
    device: str = "cpu"
):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics not installed. Install via: pip install ultralytics")
        return

    print("=== Launching YOLOv8n Baseline Training ===")
    print(f"Data YAML: {data_yaml}")
    print(f"Epochs: {epochs} | Batch: {batch_size} | Image Size: {imgsz}")
    print("Safety Check: Horizontal flip (fliplr) set to 0.0 to preserve curve semantics.")

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        fliplr=0.0,       # CRITICAL: Horizontal flip strictly disabled!
        flipud=0.0,       # Vertical flip disabled
        degrees=10.0,     # Small rotation
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        project="runs/train",
        name="yolov8n_baseline",
        exist_ok=True
    )
    print("Baseline training completed successfully.")
    return results

if __name__ == "__main__":
    yaml_path = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_yolo/data.yaml"
    train_baseline_yolov8(data_yaml=yaml_path, epochs=1, batch_size=4)
