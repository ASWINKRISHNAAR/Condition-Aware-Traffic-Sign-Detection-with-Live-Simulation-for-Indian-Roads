# split_dataset.py
"""Utility to split a folder of images (and corresponding label files) into
train / val / test manifests.

The project currently stores all images under a single ``training`` directory.
We create three text files (``train.txt``, ``val.txt`` and ``test.txt``) containing
relative paths to the images.  The split ratios are 70% train, 15% val, 15% test.
A fixed random seed ensures reproducibility.

Usage::
    python -m scripts.split_dataset --data-dir path/to/training --output-dir path/to/output

If ``--output-dir`` is omitted the files are written next to the data directory.
"""

import argparse
import os
import random
from pathlib import Path
from typing import List

def collect_image_paths(data_dir: Path) -> List[Path]:
    """Return a list of all image files (png/jpg/jpeg) under ``data_dir``.
    """
    exts = {".png", ".jpg", ".jpeg"}
    return [p for p in data_dir.rglob("*") if p.suffix.lower() in exts]

def write_manifest(paths: List[Path], out_file: Path, base_dir: Path) -> None:
    """Write one path per line, relative to ``base_dir``.
    """
    with out_file.open("w", encoding="utf-8") as fh:
        for p in paths:
            rel = p.relative_to(base_dir).as_posix()
            fh.write(rel + "\n")

def split_dataset(image_paths: List[Path], ratios=(0.70, 0.15, 0.15)) -> tuple:
    """Shuffle and split according to ratios.
    Returns three lists: train, val, test.
    """
    random.shuffle(image_paths)
    total = len(image_paths)
    train_end = int(total * ratios[0])
    val_end = train_end + int(total * ratios[1])
    train = image_paths[:train_end]
    val = image_paths[train_end:val_end]
    test = image_paths[val_end:]
    return train, val, test

def main() -> None:
    parser = argparse.ArgumentParser(description="Split image dataset into train/val/test manifests.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the raw images.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory where manifest files will be written.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    random.seed(args.seed)
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        raise RuntimeError(f"{data_dir} is not a directory")

    image_paths = collect_image_paths(data_dir)
    if not image_paths:
        raise RuntimeError(f"No image files found under {data_dir}")

    train, val, test = split_dataset(image_paths)
    out_dir = (args.output_dir or data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    write_manifest(train, out_dir / "train.txt", data_dir)
    write_manifest(val, out_dir / "val.txt", data_dir)
    write_manifest(test, out_dir / "test.txt", data_dir)

    print(f"✅ Split {len(image_paths)} images → {len(train)} train, {len(val)} val, {len(test)} test")
    print(f"Manifests written to {out_dir}")

if __name__ == "__main__":
    main()
