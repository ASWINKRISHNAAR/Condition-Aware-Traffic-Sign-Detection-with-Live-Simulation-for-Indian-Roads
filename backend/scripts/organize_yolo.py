"""
organize_yolo.py
Organizes images and labels from backend/data/training (using train.txt, val.txt, test.txt)
into standard Ultralytics YOLO directory layout:
    backend/data/yolo/
        images/
            train/
            val/
            test/
        labels/
            train/
            val/
            test/
"""
import shutil
from pathlib import Path

SRC_DIR = Path(r"C:\Users\aswin\Desktop\LMP\backend\data\training")
YOLO_DIR = Path(r"C:\Users\aswin\Desktop\LMP\backend\data\yolo")

def main():
    for split in ("train", "val", "test"):
        manifest = SRC_DIR / f"{split}.txt"
        if not manifest.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest}")

        img_out = YOLO_DIR / "images" / split
        lbl_out = YOLO_DIR / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        moved = 0
        for rel_path in lines:
            src_img = SRC_DIR / rel_path
            src_lbl = src_img.with_suffix(".txt")
            if src_img.exists():
                shutil.move(str(src_img), str(img_out / src_img.name))
                if src_lbl.exists():
                    shutil.move(str(src_lbl), str(lbl_out / src_lbl.name))
                moved += 1
        print(f"  {split}: moved {moved} image/label pairs")

    print(f"YOLO dataset ready at {YOLO_DIR}")

if __name__ == "__main__":
    main()
