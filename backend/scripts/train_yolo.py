# train_yolo.py
"""
Training script for YOLOv8 on structured dataset layout:
  backend/data/yolo/
    images/train, images/val, images/test
    labels/train, labels/val, labels/test
"""

import argparse
import shutil
import yaml
from pathlib import Path

def generate_yaml(dataset_dir: Path, output_yaml: Path) -> None:
    yaml_content = {
        "path": str(dataset_dir.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 8,
        "names": {
            0: "Give Way",
            1: "Hairpin Bend",
            2: "No Entry",
            3: "Pedestrian Crossing",
            4: "School Ahead",
            5: "Speed Breaker",
            6: "Speed Limit 50",
            7: "Stop",
        },
    }
    with output_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f)
    print(f"✅ Generated data config -> {output_yaml}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 model on traffic-sign dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("backend/data/yolo"),
                        help="Root dataset directory containing images/ and labels/ subdirectories.")
    parser.add_argument("--weights", type=str, default="yolov8n.pt",
                        help="Base model weights.")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of epochs.")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size.")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size.")
    parser.add_argument("--variant", type=str, default="v8_ensemble_fusion",
                        help="Variant identifier for weights.")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: '0' for GPU, 'cpu' for CPU.")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    yaml_path = data_dir / "data.yaml"
    generate_yaml(data_dir, yaml_path)

    device = args.device
    if device is None:
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    print(f"🖥️ Training on device: {device}")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    project_dir = Path("backend/runs").resolve()

    results = model.train(
        data=str(yaml_path.as_posix()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(project_dir.as_posix()),
        name=args.variant,
        patience=20,
        device=device,
        exist_ok=True,
    )

    output_dir = Path("backend/weights").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    best_pt = project_dir / args.variant / "weights" / "best.pt"
    last_pt = project_dir / args.variant / "weights" / "last.pt"
    source_pt = best_pt if best_pt.exists() else last_pt

    if source_pt.exists():
        final_pt = output_dir / f"{args.variant}.pt"
        shutil.copy2(source_pt, final_pt)
        shutil.copy2(source_pt, output_dir / "best.pt")
        print(f"✅ Training complete – best checkpoint saved to {final_pt} and {output_dir / 'best.pt'}")
    else:
        print(f"⚠️ Checkpoint not found in {project_dir / args.variant / 'weights'}")

if __name__ == "__main__":
    main()
