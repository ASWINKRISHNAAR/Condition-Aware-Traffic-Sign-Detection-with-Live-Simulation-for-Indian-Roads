"""
train_10_epochs.py
Trains a fresh 10-Epoch YOLOv8 model on:
  - 8,000 Training Images (8 classes x 1,000)
  - 1,200 Validation Images (8 classes x 150)

Generates:
  - New Model Brain: backend/weights/indian_traffic_signs_10ep.pt (and active app weights)
  - Visualizations: results.png, confusion_matrix.png, val_batch0_pred.jpg, PR curves

Run Command:
    python backend/scripts/train_10_epochs.py
"""

import sys
import shutil
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(r"C:\Users\aswin\Desktop\LMP")
DATA_DIR = PROJECT_ROOT / "backend" / "data" / "yolo"
WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"
RUNS_DIR = PROJECT_ROOT / "backend" / "runs"
RUN_NAME = "indian_traffic_signs_10ep"

def verify_dataset():
    """Verify train and validation image counts before starting."""
    train_imgs = list((DATA_DIR / "images" / "train").glob("*.jpg"))
    val_imgs = list((DATA_DIR / "images" / "val").glob("*.jpg"))
    
    print("=" * 65)
    print("🔍 PRE-TRAINING DATASET CHECK:")
    print(f"  • Training Images:   {len(train_imgs):,} (Goal: 8,000)")
    print(f"  • Validation Images: {len(val_imgs):,} (Goal: 1,200)")
    print("=" * 65)
    
    if len(train_imgs) == 0 or len(val_imgs) == 0:
        print("❌ Dataset missing! Ensure backend/data/yolo is populated.")
        sys.exit(1)

def main():
    verify_dataset()
    
    yaml_path = DATA_DIR / "data.yaml"
    if not yaml_path.exists():
        print(f"❌ Missing data.yaml at {yaml_path}")
        sys.exit(1)

    # 1. Initialize fresh YOLOv8n base model
    print("\n🚀 Initializing fresh YOLOv8n base model...")
    model = YOLO("yolov8n.pt")

    # 2. Train for 10 epochs
    print(f"\n🏋️ Starting 10-Epoch Training...")
    print(f"   • Dataset: 8,000 train + 1,200 val images")
    print(f"   • Batch Size: 32 (250 batches per epoch)")
    print(f"   • Image Resolution: 320x320 px")
    print(f"   • Output Folder: backend/runs/{RUN_NAME}")
    print("=" * 65)

    results = model.train(
        data=str(yaml_path.as_posix()),
        epochs=10,
        imgsz=320,
        batch=32,
        device="cpu",
        project=str(RUNS_DIR.as_posix()),
        name=RUN_NAME,
        patience=15,
        exist_ok=True,
        verbose=True,
        plots=True,  # Generates results.png, confusion matrix, PR curves
    )

    # 3. Save weights and backup previous
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    best_weight = RUNS_DIR / RUN_NAME / "weights" / "best.pt"

    if best_weight.exists():
        # Backup previous active weights
        backup_dir = WEIGHTS_DIR / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for old_file in ["v8_ensemble_fusion.pt", "best.pt"]:
            src = WEIGHTS_DIR / old_file
            if src.exists():
                shutil.copy2(src, backup_dir / f"prev_{old_file}")

        # Save dedicated 10-epoch model
        target_10ep = WEIGHTS_DIR / f"{RUN_NAME}.pt"
        shutil.copy2(best_weight, target_10ep)
        
        # Deploy as active model for app
        shutil.copy2(best_weight, WEIGHTS_DIR / "v8_ensemble_fusion.pt")
        shutil.copy2(best_weight, WEIGHTS_DIR / "best.pt")

        print("\n" + "=" * 65)
        print("🎉 10-EPOCH TRAINING COMPLETE!")
        print(f"  • New 10-Epoch Model: {target_10ep}")
        print(f"  • Active App Model:   {WEIGHTS_DIR / 'v8_ensemble_fusion.pt'}")
        print(f"  • Visualizations:     {RUNS_DIR / RUN_NAME}")
        print("    - results.png (loss & mAP curves)")
        print("    - confusion_matrix.png (accuracy per class)")
        print("    - val_batch0_pred.jpg (visual prediction examples)")
        print("=" * 65)
    else:
        print(f"⚠️ Checkpoint not found at {best_weight}")

if __name__ == "__main__":
    main()
