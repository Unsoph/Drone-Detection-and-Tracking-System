"""
evaluate_tracker.py — Compute detection + tracking metrics for drone system
============================================================================
Usage:
  # Evaluate detection (mAP, precision, recall)
  python scripts/evaluate_tracker.py --mode detect --model models/best.pt --data configs/drone_data.yaml

  # Evaluate tracking (MOTA, IDF1) — requires ground truth MOT format
  python scripts/evaluate_tracker.py --mode track --gt data/gt_mot.txt --pred outputs/pred_mot.txt

  # Both
  python scripts/evaluate_tracker.py --mode both --model models/best.pt --data configs/drone_data.yaml \\
      --gt data/gt_mot.txt --pred outputs/pred_mot.txt

Dependencies:
  pip install ultralytics motmetrics
"""

import argparse
import sys
from pathlib import Path
import numpy as np

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate drone detection & tracking")
    parser.add_argument("--mode", type=str, choices=["detect", "track", "both"], default="detect")
    parser.add_argument("--model", type=str, default="models/best.pt", help="YOLO model weights")
    parser.add_argument("--data", type=str, default="configs/drone_data.yaml", help="Dataset YAML")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--gt", type=str, default=None, help="Ground truth MOT file")
    parser.add_argument("--pred", type=str, default=None, help="Predicted MOT file")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    return parser.parse_args()


def evaluate_detection(model_path, data_yaml, imgsz=960, conf=0.25, iou=0.45, split="test"):
    """Run YOLO validation to get mAP, precision, recall."""
    from ultralytics import YOLO

    print("=" * 60)
    print("DETECTION METRICS")
    print("=" * 60)

    # Device selection for M4
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = 0
    else:
        device = "cpu"
    print(f"[INFO] Evaluating on device: {device}")

    model = YOLO(model_path)
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        split=split,
        verbose=True,
    )

    print(f"\n--- Results ({split} set) ---")
    print(f"  mAP@0.5:       {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95:  {metrics.box.map:.4f}")
    print(f"  Precision:      {metrics.box.mp:.4f}")
    print(f"  Recall:         {metrics.box.mr:.4f}")

    # Per-class breakdown (useful if you add more classes later)
    if hasattr(metrics.box, 'ap50') and metrics.box.ap50 is not None:
        for i, name in model.names.items():
            ap50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
            print(f"  Class '{name}': AP50={ap50:.4f}")

    return metrics


def load_mot_file(filepath):
    """
    Load MOTChallenge format file.
    Format: frame_id, track_id, x, y, w, h, conf, -1, -1, -1
    Returns dict: {frame_id: [(track_id, x, y, w, h), ...]}
    """
    data = {}
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(parts[0])
            track_id = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if frame_id not in data:
                data[frame_id] = []
            data[frame_id].append((track_id, x, y, w, h))
    return data


def evaluate_tracking(gt_file, pred_file):
    """Compute MOTA, IDF1, ID switches using motmetrics."""
    try:
        import motmetrics as mm
    except ImportError:
        print("[ERROR] motmetrics not installed. Run: pip install motmetrics")
        return None

    print("\n" + "=" * 60)
    print("TRACKING METRICS")
    print("=" * 60)

    gt_data = load_mot_file(gt_file)
    pred_data = load_mot_file(pred_file)

    acc = mm.MOTAccumulator(auto_id=True)

    # Get all frame IDs from both GT and predictions
    all_frames = sorted(set(list(gt_data.keys()) + list(pred_data.keys())))

    for frame_id in all_frames:
        gt_entries = gt_data.get(frame_id, [])
        pred_entries = pred_data.get(frame_id, [])

        gt_ids = [e[0] for e in gt_entries]
        pred_ids = [e[0] for e in pred_entries]

        gt_boxes = np.array([[e[1], e[2], e[3], e[4]] for e in gt_entries]) if gt_entries else np.empty((0, 4))
        pred_boxes = np.array([[e[1], e[2], e[3], e[4]] for e in pred_entries]) if pred_entries else np.empty((0, 4))

        # Compute IoU distance matrix
        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
        else:
            distances = np.empty((len(gt_boxes), len(pred_boxes)))

        acc.update(gt_ids, pred_ids, distances)

    # Compute metrics
    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=["mota", "motp", "idf1", "num_switches", "mostly_tracked",
                 "partially_tracked", "mostly_lost", "num_fragmentations",
                 "precision", "recall"],
        name="DroneTracker",
    )

    print(mm.io.render_summary(summary, namemap=mm.io.motchallenge_metric_names))

    # Extract key values
    mota = summary["mota"].values[0]
    idf1 = summary["idf1"].values[0]
    num_switches = summary["num_switches"].values[0]
    print(f"\n--- Summary ---")
    print(f"  MOTA:          {mota:.4f}")
    print(f"  IDF1:          {idf1:.4f}")
    print(f"  ID Switches:   {num_switches}")

    return summary


def generate_mot_from_video(model_path, video_path, output_path, tracker_yaml,
                            conf=0.25, iou=0.45, imgsz=960):
    """
    Run tracking on a video and save results in MOTChallenge format.
    Useful for generating prediction files to compare against ground truth.
    """
    from ultralytics import YOLO
    import cv2

    print(f"\n[INFO] Generating MOT predictions from {video_path}...")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    frame_id = 0
    lines = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        results = model.track(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            tracker=tracker_yaml,
            persist=True,
            device=device,
            half=False,
            verbose=False,
        )

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # x1,y1,x2,y2
            track_ids = results[0].boxes.id.int().cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()

            for box, tid, c in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                # MOTChallenge format: frame, id, x, y, w, h, conf, -1, -1, -1
                lines.append(f"{frame_id},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{c:.4f},-1,-1,-1")

    cap.release()

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"[INFO] Saved MOT predictions ({len(lines)} detections across {frame_id} frames) to {output_path}")


if __name__ == "__main__":
    args = parse_args()

    if args.mode in ("detect", "both"):
        evaluate_detection(args.model, args.data, args.imgsz, args.conf, args.iou, args.split)

    if args.mode in ("track", "both"):
        if args.gt is None or args.pred is None:
            print("[ERROR] --gt and --pred are required for tracking evaluation")
            print("  To generate predictions from a video, use generate_mot_from_video()")
            sys.exit(1)
        evaluate_tracking(args.gt, args.pred)
