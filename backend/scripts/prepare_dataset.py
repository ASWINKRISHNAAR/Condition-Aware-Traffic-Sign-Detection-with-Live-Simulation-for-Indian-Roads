"""
prepare_dataset.py
Builds the complete YOLOv8 dataset from:
    MP dataset/train/       -> 8,000 images (8 classes x 1,000)
    MP dataset/validation/  -> 1,200 images (8 classes x 150)
    MP dataset/test/        -> 1,200 images (8 classes x 150)

Output layout (standard Ultralytics YOLO):
    backend/data/yolo/
        images/
            train/ (8,000 images)
            val/   (1,200 images)
            test/  (1,200 images)
        labels/
            train/ (8,000 .txt label files)
            val/   (1,200 .txt label files)
            test/  (1,200 .txt label files)
        data.yaml
"""

import shutil
from pathlib import Path
import yaml

PROJECT_ROOT = Path(r"C:\Users\aswin\Desktop\LMP")
DATASET_ROOT = PROJECT_ROOT / "MP dataset"
YOLO_DIR = PROJECT_ROOT / "backend" / "data" / "yolo"

CLASS_NAMES = {
    0: "Give Way",
    1: "Hairpin Bend",
    2: "No Entry",
    3: "Pedestrian Crossing",
    4: "School Ahead",
    5: "Speed Breaker",
    6: "Speed Limit 50",
    7: "Stop",
}

SPLIT_CONFIG = {
    "train": {
        "source_folder": DATASET_ROOT / "train",
        "yolo_split": "train",
        "class_mapping": {
            "indian_give_way": 0,
            "indian_hairpin_bend": 1,
            "indian_no_entry": 2,
            "indian_pedestrian_crossing": 3,
            "indian_school_ahead": 4,
            "indian_speed_breaker": 5,
            "indian_speed_limit_50": 6,
            "indian_stop_sign": 7,
        },
    },
    "validation": {
        "source_folder": DATASET_ROOT / "validation",
        "yolo_split": "val",
        "class_mapping": {
            "Give_Way": 0,
            "Hairpin_Bend": 1,
            "No_Entry": 2,
            "Pedestrian_Crossing": 3,
            "School_Ahead": 4,
            "Speed_Breaker": 5,
            "Speed_Limit_50": 6,
            "Stop": 7,
        },
    },
    "test": {
        "source_folder": DATASET_ROOT / "test",
        "yolo_split": "test",
        "class_mapping": {
            "Give_Way": 0,
            "Hairpin_Bend": 1,
            "No_Entry": 2,
            "Pedestrian_Crossing": 3,
            "School_Ahead": 4,
            "Speed_Breaker": 5,
            "Speed_Limit_50": 6,
            "Stop": 7,
        },
    },
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def clean_old_yolo_dir():
    """Cleans existing images, labels, and cache files to avoid mixing old and new data."""
    print("🧹 Cleaning old YOLO directory and cache...")
    for cache_file in YOLO_DIR.rglob("*.cache"):
        try:
            cache_file.unlink()
            print(f"  Removed cache: {cache_file.name}")
        except Exception as e:
            print(f"  Warning removing {cache_file}: {e}")

    for split in ("train", "val", "test"):
        img_dir = YOLO_DIR / "images" / split
        lbl_dir = YOLO_DIR / "labels" / split
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

def generate_data_yaml():
    """Generates data.yaml with proper relative paths and class taxonomy."""
    yaml_path = YOLO_DIR / "data.yaml"
    data = {
        "path": YOLO_DIR.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"✅ Generated data.yaml at {yaml_path}")

def main():
    print(f"🚀 Starting dataset preparation from: {DATASET_ROOT}")
    clean_old_yolo_dir()

    total_stats = {}

    for split_key, cfg in SPLIT_CONFIG.items():
        src_folder = cfg["source_folder"]
        yolo_split = cfg["yolo_split"]
        class_mapping = cfg["class_mapping"]

        img_dest = YOLO_DIR / "images" / yolo_split
        lbl_dest = YOLO_DIR / "labels" / yolo_split

        print(f"\n📂 Processing split '{split_key}' -> yolo '{yolo_split}'...")
        split_count = 0
        split_class_counts = {}

        for folder_name, class_id in class_mapping.items():
            class_dir = src_folder / folder_name
            if not class_dir.is_dir():
                print(f"  ⚠️ Folder not found: {class_dir}")
                continue

            count = 0
            for img_file in class_dir.iterdir():
                if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                # Copy image
                target_img = img_dest / img_file.name
                shutil.copy2(img_file, target_img)

                # Write YOLO label (class_id cx cy w h)
                target_lbl = lbl_dest / f"{img_file.stem}.txt"
                target_lbl.write_text(f"{class_id} 0.5 0.5 1.0 1.0\n", encoding="utf-8")

                count += 1

            split_class_counts[f"{CLASS_NAMES[class_id]} ({folder_name})"] = count
            split_count += count
            print(f"   - Class {class_id} [{CLASS_NAMES[class_id]}]: {count} images")

        total_stats[yolo_split] = split_count
        print(f"  Subtotal for '{yolo_split}': {split_count} images + labels")

    generate_data_yaml()

    print("\n" + "=" * 60)
    print("🎉 DATASET PREPARATION COMPLETE!")
    for split, count in total_stats.items():
        print(f"  - {split.upper():5s}: {count:,} images & {count:,} labels")
    grand_total = sum(total_stats.values())
    print(f"  - TOTAL: {grand_total:,} images across train (8,000), val (1,200), test (1,200)")
    print(f"Destination: {YOLO_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
