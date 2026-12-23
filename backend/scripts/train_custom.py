"""
train_custom.py
Standalone training script that trains a fresh YOLOv8 model on:
  - Training Set:   8,000 images (8 classes x 1,000 images each)
  - Validation Set: 1,200 images (8 classes x 150 images each)

Usage (from project root C:\\Users\\aswin\\Desktop\\LMP):
    python backend/scripts/train_custom.py --epochs 3 --batch 32 --imgsz 320
"""

import sys
import shutil
import argparse
from pathlib import Path
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(r"C:\Users\aswin\Desktop\LMP")
DATA_DIR = PROJECT_ROOT / "backend" / "data" / "yolo"
WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"
RUNS_DIR = PROJECT_ROOT / "backend" / "runs"

def verify_dataset():
    """Verifies image and label counts before starting training."""
    train_imgs = list((DATA_DIR / "images" / "train").glob("*.jpg"))
    val_imgs = list((DATA_DIR / "images" / "val").glob("*.jpg"))
    train_lbls = list((DATA_DIR / "labels" / "train").glob("*.txt"))
    val_lbls = list((DATA_DIR / "labels" / "val").glob("*.txt"))

    print("=" * 65)
    print("📊 DATASET VERIFICATION BEFORE TRAINING:")
    print(f"  • Training Images:   {len(train_imgs):,}  |  Labels: {len(train_lbls):,}")
    print(f"  • Validation Images: {len(val_imgs):,}  |  Labels: {len(val_lbls):,}")
    print("=" * 65)

    if len(train_imgs) != 8000 or len(val_imgs) != 1200:
        print(f"⚠️ Note: Expected 8000 train and 1200 val, found {len(train_imgs)} train and {len(val_imgs)} val.")
    else:
        print("✅ Dataset verified: Exactly 8,000 train and 1,200 validation images ready!")

def main():
    parser = argparse.ArgumentParser(description="Train new YOLO model on 8000 train + 1200 val images.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--imgsz", type=int, default=320, help="Image resolution in pixels (default: 320)")
    parser.add_argument("--device", type=str, default="cpu", help="Device: 'cpu' or '0' for GPU")
    parser.add_argument("--weights-name", type=str, default="indian_traffic_signs_v8", help="Output model name")
    args = parser.parse_args()

    # 1. Verify dataset
    verify_dataset()

    yaml_path = DATA_DIR / "data.yaml"
    if not yaml_path.exists():
        print(f"❌ Error: data.yaml not found at {yaml_path}")
        sys.exit(1)

    print(f"\n🚀 Initializing YOLOv8n base model...")
    model = YOLO("yolov8n.pt")

    print(f"🏋️ Starting training for {args.epochs} epochs on device '{args.device}'...")
    print(f"   Each epoch will train on all 8,000 images in batches of {args.batch}...")
    
    # 2. Train model
    results = model.train(
        data=str(yaml_path.as_posix()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(RUNS_DIR.as_posix()),
        name=args.weights_name,
        patience=10,
        exist_ok=True,
        verbose=True,
    )

    # 3. Save new weights (with safe automatic backup of old weights)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_weight = RUNS_DIR / args.weights_name / "weights" / "best.pt"
    
    if best_weight.exists():
        # Backup existing active weights so nothing is lost
        backup_dir = WEIGHTS_DIR / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for old_file in ["v8_ensemble_fusion.pt", "best.pt"]:
            src = WEIGHTS_DIR / old_file
            if src.exists():
                shutil.copy2(src, backup_dir / f"old_{old_file}")
                print(f"  📦 Backed up old {old_file} -> {backup_dir / f'old_{old_file}'}")

        # Save as dedicated named weight
        custom_target = WEIGHTS_DIR / f"{args.weights_name}.pt"
        shutil.copy2(best_weight, custom_target)
        
        # Also update active production weights for app
        shutil.copy2(best_weight, WEIGHTS_DIR / "v8_ensemble_fusion.pt")
        shutil.copy2(best_weight, WEIGHTS_DIR / "best.pt")

        print("\n" + "=" * 65)
        print("🎉 TRAINING COMPLETE & WEIGHTS SAVED!")
        print(f"  • New Model File: {custom_target} ({custom_target.stat().st_size / (1024*1024):.1f} MB)")
        print(f"  • App Active Model: {WEIGHTS_DIR / 'v8_ensemble_fusion.pt'}")
        print(f"  • Previous Model Safe in: {backup_dir}")
        print("=" * 65)
    else:
        print(f"⚠️ Checkpoint not found at {best_weight}")

if __name__ == "__main__":
    main()
