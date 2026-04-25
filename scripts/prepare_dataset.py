"""
prepare_dataset.py — Download and prepare drone detection datasets
==================================================================
Usage:
  # Verify existing dataset structure
  python scripts/prepare_dataset.py --verify --data-dir /Users/shreyassharma/Work/Drone_Dataset/dataset

  # Analyze label statistics
  python scripts/prepare_dataset.py --analyze --data-dir /Users/shreyassharma/Work/Drone_Dataset/dataset

Supported datasets:
  - Roboflow drone datasets (auto-download via roboflow API)
  - VisDrone (manual download from https://github.com/VisDrone/VisDrone-Dataset)
  - Custom datasets in YOLO format

Expected YOLO format directory structure:
  dataset/
    train/images/   train/labels/
    valid/images/   valid/labels/
    test/images/    test/labels/

Each label file: one line per object, format: class_id cx cy w h (normalized)
"""

import argparse
import os
from pathlib import Path
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare drone detection dataset")
    parser.add_argument("--data-dir", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--verify", action="store_true", help="Verify dataset structure")
    parser.add_argument("--analyze", action="store_true", help="Analyze label statistics")
    return parser.parse_args()


def verify_dataset(data_dir):
    """Check dataset structure and report issues."""
    root = Path(data_dir)
    print(f"\n{'='*50}")
    print(f"VERIFYING DATASET: {root}")
    print(f"{'='*50}")

    splits = ["train", "valid", "test"]
    total_images = 0
    total_labels = 0
    issues = []

    for split in splits:
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"

        if not img_dir.exists():
            issues.append(f"Missing: {img_dir}")
            print(f"  [{split}] images: MISSING")
        else:
            images = list(img_dir.glob("*.*"))
            image_exts = Counter(p.suffix.lower() for p in images)
            n_imgs = len(images)
            total_images += n_imgs
            print(f"  [{split}] images: {n_imgs} files {dict(image_exts)}")

        if not lbl_dir.exists():
            issues.append(f"Missing: {lbl_dir}")
            print(f"  [{split}] labels: MISSING")
        else:
            labels = list(lbl_dir.glob("*.txt"))
            n_lbls = len(labels)
            total_labels += n_lbls
            print(f"  [{split}] labels: {n_lbls} files")

        # Check for mismatched image/label counts
        if img_dir.exists() and lbl_dir.exists():
            img_stems = {p.stem for p in img_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
            lbl_stems = {p.stem for p in lbl_dir.glob("*.txt")}
            missing_labels = img_stems - lbl_stems
            missing_images = lbl_stems - img_stems
            if missing_labels:
                issues.append(f"[{split}] {len(missing_labels)} images without labels")
            if missing_images:
                issues.append(f"[{split}] {len(missing_images)} labels without images")

    print(f"\n  Total: {total_images} images, {total_labels} labels")

    if issues:
        print(f"\n  ISSUES FOUND ({len(issues)}):")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print(f"\n  All checks passed.")

    return len(issues) == 0


def analyze_labels(data_dir):
    """Analyze bounding box statistics (size distribution, class balance)."""
    root = Path(data_dir)
    print(f"\n{'='*50}")
    print(f"LABEL ANALYSIS: {root}")
    print(f"{'='*50}")

    all_widths = []
    all_heights = []
    all_areas = []
    class_counts = Counter()
    boxes_per_image = []

    for split in ["train", "valid", "test"]:
        lbl_dir = root / split / "labels"
        if not lbl_dir.exists():
            continue

        for lbl_file in lbl_dir.glob("*.txt"):
            n_boxes = 0
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        w, h = float(parts[3]), float(parts[4])
                        all_widths.append(w)
                        all_heights.append(h)
                        all_areas.append(w * h)
                        class_counts[cls] += 1
                        n_boxes += 1
            boxes_per_image.append(n_boxes)

    if not all_widths:
        print("  No labels found!")
        return

    import numpy as np
    widths = np.array(all_widths)
    heights = np.array(all_heights)
    areas = np.array(all_areas)

    print(f"\n  Total annotations: {len(all_widths)}")
    print(f"  Class distribution: {dict(class_counts)}")
    print(f"  Boxes per image: mean={np.mean(boxes_per_image):.1f}, "
          f"max={max(boxes_per_image)}, min={min(boxes_per_image)}")

    print(f"\n  Bounding box sizes (normalized 0-1):")
    print(f"    Width:  mean={widths.mean():.4f}, median={np.median(widths):.4f}, "
          f"std={widths.std():.4f}")
    print(f"    Height: mean={heights.mean():.4f}, median={np.median(heights):.4f}, "
          f"std={heights.std():.4f}")
    print(f"    Area:   mean={areas.mean():.6f}, median={np.median(areas):.6f}")

    # Size categories
    small = (areas < 0.01).sum()    # < 1% of image
    medium = ((areas >= 0.01) & (areas < 0.1)).sum()
    large = (areas >= 0.1).sum()
    print(f"\n  Size distribution:")
    print(f"    Small  (< 1% of image area): {small} ({small/len(areas)*100:.1f}%)")
    print(f"    Medium (1-10%):               {medium} ({medium/len(areas)*100:.1f}%)")
    print(f"    Large  (> 10%):               {large} ({large/len(areas)*100:.1f}%)")

    if small / len(areas) > 0.5:
        print(f"\n  [RECOMMENDATION] >50% of objects are SMALL.")
        print(f"    -> Use imgsz=960 or 1280 for training (not 640)")
        print(f"    -> Enable copy_paste=0.3 augmentation")
        print(f"    -> Enable multi_scale=True")
        print(f"    -> Consider adding a P2 small-object detection head")


if __name__ == "__main__":
    args = parse_args()
    if args.verify:
        verify_dataset(args.data_dir)
    if args.analyze:
        analyze_labels(args.data_dir)
    if not args.verify and not args.analyze:
        print("Specify --verify and/or --analyze")
