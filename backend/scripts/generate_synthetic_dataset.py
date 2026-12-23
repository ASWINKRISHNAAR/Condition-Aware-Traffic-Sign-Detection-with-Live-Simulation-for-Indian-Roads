"""
Synthetic Dataset Generator for Training and Pipeline Smoke Testing.
Generates images and YOLO-formatted label files (.txt) with normalized bounding boxes:
<class_id> <x_center> <y_center> <width> <height>
Also writes data.yaml with all 30 class names, highlighting the 8 priority classes.
"""
import os
import random
from pathlib import Path
from typing import Dict, Any

from app.classes import CLASSES, PRIORITY_IDS, CLASS_NAMES
from app.simulator.scene_generator import scene_generator

def generate_yolo_dataset(output_dir: str = "data/synthetic_yolo", n_train: int = 40, n_val: int = 10, seed: int = 42):
    """
    Generates a synthetic dataset for testing training and validation pipelines.
    """
    random.seed(seed)
    base = Path(output_dir)

    for split in ["train", "val"]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)

    conditions = [
        {"road": "highway", "lighting": "daylight", "weather": "clear"},
        {"road": "city", "lighting": "headlight_glare", "weather": "clear"},
        {"road": "mountain_ghat", "lighting": "daylight", "weather": "fog"},
        {"road": "rural", "lighting": "evening", "weather": "rain"},
        {"road": "city", "lighting": "night", "weather": "wet_road"}
    ]

    for split, count in [("train", n_train), ("val", n_val)]:
        print(f"Generating {count} synthetic scenes for {split} split...")
        for i in range(count):
            cond = random.choice(conditions)
            k_signs = random.randint(1, 4)
            chosen_classes = random.choices(PRIORITY_IDS, k=k_signs)
            
            scene = scene_generator.generate_scene(
                road_type=cond["road"],
                lighting=cond["lighting"],
                weather=cond["weather"],
                num_signs=k_signs,
                sign_classes=chosen_classes,
                seed=seed + (100 if split == "val" else 0) + i
            )

            img_filename = f"{split}_{i:04d}.jpg"
            lbl_filename = f"{split}_{i:04d}.txt"

            # Save JPEG
            img_path = base / "images" / split / img_filename
            scene["image"].save(img_path, format="JPEG", quality=90)

            # Save YOLO normalized coordinates
            lbl_path = base / "labels" / split / lbl_filename
            w, h = float(scene["width"]), float(scene["height"])
            lines = []
            for gt in scene["ground_truth"]:
                cid = gt["class_id"]
                box = gt["box"]
                bw = (box[2] - box[0]) / w
                bh = (box[3] - box[1]) / h
                xc = (box[0] + box[2]) / (2.0 * w)
                yc = (box[1] + box[3]) / (2.0 * h)
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            with open(lbl_path, "w") as f:
                f.write("\n".join(lines) + "\n")

    # Generate data.yaml
    yaml_content = f"""# Condition-Aware Indian Traffic Sign Dataset (Synthetic Smoke Test)
path: {base.resolve().as_posix()}
train: images/train
val: images/val

# 30 Classes total (Classes 0-7 are Priority Safety-Critical)
names:
"""
    for idx, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {idx}: {name}\n"

    with open(base / "data.yaml", "w") as f:
        f.write(yaml_content)

    print(f"Dataset successfully created at: {base.resolve()}")
    print(f"data.yaml configured with {len(CLASS_NAMES)} classes.")

if __name__ == "__main__":
    generate_yolo_dataset(output_dir="data/synthetic_yolo", n_train=20, n_val=6)
