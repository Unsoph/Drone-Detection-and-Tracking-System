"""
finetune_drone.py — Train/fine-tune YOLOv8 for drone detection on Apple M4 (MPS)
=================================================================================
Usage:
  # Fresh training with YOLOv8m (recommended upgrade from nano)
  python scripts/finetune_drone.py --model yolov8m.pt --epochs 150

  # Resume from your existing best.pt checkpoint
  python scripts/finetune_drone.py --model models/best.pt --epochs 80

  # Quick fine-tune with higher resolution
  python scripts/finetune_drone.py --model models/best.pt --imgsz 1280 --batch 4 --epochs 60

Key improvements over your original train_drone_yolo.py:
  1. Uses YOLOv8m (medium) instead of yolov8n (nano) — 3x more parameters, much better for small objects
  2. imgsz=960 (not 640) — drones are tiny, need higher resolution
  3. copy_paste=0.3 — critical augmentation that doubles small-object samples
  4. multi_scale=True — random resolution during training improves robustness
  5. cos_lr=True — cosine LR schedule for smoother convergence
  6. close_mosaic=15 — disables mosaic for final 15 epochs for fine-grained learning
  7. amp=False — MPS does NOT reliably support FP16/AMP, causes NaN losses
  8. AdamW optimizer with tuned lr0=0.001 — better than default SGD for fine-tuning
  9. degrees=10 — rotation augmentation since drones appear at any angle
  10. mixup=0.15 — additional regularization for better generalization
"""

import argparse
import os
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for drone detection")
    parser.add_argument("--model", type=str, default="yolov8m.pt",
                        help="Base model or checkpoint path (default: yolov8m.pt)")
    parser.add_argument("--data", type=str, default="configs/drone_data.yaml",
                        help="Dataset config YAML")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Total training epochs")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="Training image size (960 or 1280 recommended for drones)")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size (adjust based on RAM; 4-8 for M4 with 960px)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last.pt checkpoint")
    parser.add_argument("--name", type=str, default="yolov8m_drone_v1",
                        help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Device selection for M4 Mac ---
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"
    print(f"[INFO] Training device: {device}")
    print(f"[INFO] PyTorch version: {torch.__version__}")

    # --- Backup existing weights before training ---
    weights_dir = Path("models")
    if weights_dir.exists():
        for pt_file in weights_dir.glob("*.pt"):
            backup = pt_file.with_suffix(".pt.bak")
            if not backup.exists():
                shutil.copy2(pt_file, backup)
                print(f"[INFO] Backed up {pt_file} -> {backup}")

    # --- Handle resume ---
    if args.resume:
        checkpoint = Path(f"drone_training/{args.name}/weights/last.pt")
        if checkpoint.exists():
            print(f"[INFO] Resuming from {checkpoint}")
            model = YOLO(str(checkpoint))
        else:
            print(f"[WARN] No checkpoint found at {checkpoint}, starting from {args.model}")
            model = YOLO(args.model)
    else:
        model = YOLO(args.model)

    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Image size: {args.imgsz}")
    print(f"[INFO] Batch size: {args.batch}")
    print(f"[INFO] Epochs: {args.epochs}")

    # --- Train with drone-optimized hyperparameters ---
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,

        # --- Optimizer ---
        optimizer="AdamW",          # Better than SGD for fine-tuning
        lr0=0.001,                  # Lower initial LR (AdamW works best with lower LR)
        lrf=0.01,                   # Final LR = lr0 * lrf
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,            # Longer warmup for stability
        cos_lr=True,                # Cosine annealing — smoother than step decay

        # --- Augmentation (tuned for small drone objects) ---
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,               # Rotation — drones appear at any angle
        translate=0.1,
        scale=0.9,                  # Large scale variation (drones at different distances)
        shear=2.0,
        perspective=0.0,
        flipud=0.0,                 # No vertical flip (drones don't fly upside down)
        fliplr=0.5,
        mosaic=1.0,                 # Always use mosaic — critical for small objects
        mixup=0.15,                 # Extra regularization
        copy_paste=0.3,             # KEY: copy-paste augmentation doubles small-object samples
        close_mosaic=15,            # Disable mosaic for final 15 epochs for stability

        # --- Training config ---
        multi_scale=True,           # Random input scale — helps small object detection
        amp=False,                  # CRITICAL: MPS does NOT support FP16 reliably
        workers=4,                  # Reduce workers for macOS stability
        patience=30,                # Early stopping patience
        plots=True,                 # Save training plots

        # --- Saving ---
        save_period=10,             # Checkpoint every 10 epochs
        project="drone_training",
        name=args.name,
        exist_ok=True,
        seed=42,                    # Ensure reproducibility
        deterministic=True,         # Ensure reproducibility
        half=False,                 # CRITICAL: MPS does NOT support FP16 reliably
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best weights: drone_training/{args.name}/weights/best.pt")
    print(f"Last weights: drone_training/{args.name}/weights/last.pt")

    # --- Copy best weights to models/ ---
    best_src = Path(f"drone_training/{args.name}/weights/best.pt")
    best_dst = Path("models/best_new.pt")
    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"[INFO] Copied best weights to {best_dst}")

    # --- Run validation ---
    print("\n[INFO] Running validation on best weights...")
    best_model = YOLO(str(best_src) if best_src.exists() else args.model)
    metrics = best_model.val(
        data=args.data,
        imgsz=args.imgsz,
        conf=0.25,
        iou=0.45,
        device=device,
        split="test",
    )
    print(f"\n=== Test Set Metrics ===")
    print(f"mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95:  {metrics.box.map:.4f}")
    print(f"Precision:     {metrics.box.mp:.4f}")
    print(f"Recall:        {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
