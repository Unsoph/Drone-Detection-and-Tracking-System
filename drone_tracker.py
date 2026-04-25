"""
drone_tracker.py — Complete ML Drone Detection & Tracking Pipeline
===================================================================
Hardware: Apple M4 (MPS) | Model: YOLOv8 + ByteTrack/BoTSORT
Author: Shreyas Sharma
Date: April 2026

Usage:
  # Track drones in a video file
  python drone_tracker.py --source test_drone_video.mp4 --save --show-fps --alert

  # Webcam (live)
  python drone_tracker.py --source 0 --show-fps --alert

  # RTSP stream
  python drone_tracker.py --source "rtsp://192.168.1.100:554/stream" --save

  # Use BoTSORT instead of ByteTrack (better Re-ID, slightly slower)
  python drone_tracker.py --source video.mp4 --tracker configs/botsort_drone.yaml

  # Custom model + high resolution
  python drone_tracker.py --source video.mp4 --model models/best_new.pt --imgsz 1280

Key features:
  - Real-time drone detection with YOLOv8 + ByteTrack/BoTSORT tracking
  - Trajectory visualization (colored track tails per drone ID)
  - Persistent alert system (warns when drone stays in frame > N seconds)
  - FPS overlay with rolling average
  - Video output saving
  - Kalman filter patch for fast-moving drone compensation
  - MPS (Apple Metal) GPU acceleration
"""

import cv2
import torch
import numpy as np
import time
import argparse
import logging
from pathlib import Path
from collections import defaultdict

# --- Patch Kalman filter BEFORE importing ultralytics tracker internals ---
# The default Kalman velocity noise is too low for fast-moving drones,
# causing the tracker to lose objects during rapid acceleration.
# We increase the velocity uncertainty so the filter adapts to erratic drone motion.
try:
    import ultralytics.trackers.utils.kalman_filter as kf
    # Original: 1/160 — too confident for drones that accelerate rapidly
    # Patched:  1/80  — allows more velocity uncertainty
    kf.KalmanFilterXYAH._std_weight_velocity = 1.0 / 80
    print("[INFO] Kalman filter velocity noise patched for drone tracking (1/80)")
except (ImportError, AttributeError) as e:
    print(f"[WARN] Could not patch Kalman filter: {e}")

from ultralytics import YOLO


# --- Logging setup ---
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("DroneTracker")


def parse_args():
    parser = argparse.ArgumentParser(
        description="ML Drone Detection & Tracking Pipeline (Apple M4 optimized)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python drone_tracker.py --source test_drone.mp4 --save --show-fps --alert
  python drone_tracker.py --source 0 --show-fps
  python drone_tracker.py --source video.mp4 --tracker configs/botsort_drone.yaml
        """
    )
    parser.add_argument("--source", type=str, default="0",
                        help="Video path, webcam index (0), or RTSP URL")
    parser.add_argument("--model", type=str, default="models/best.pt",
                        help="YOLO model weights (.pt, .onnx, or .mlpackage)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Detection confidence threshold (0.25 for drones — they're often faint)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold (0.45 — drones rarely overlap)")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="Inference image size (960 recommended; 1280 for max accuracy)")
    parser.add_argument("--tracker", type=str, default="configs/bytetrack_drone.yaml",
                        help="Tracker config YAML (bytetrack_drone.yaml or botsort_drone.yaml)")
    parser.add_argument("--save", action="store_true",
                        help="Save output video with annotations")
    parser.add_argument("--output", type=str, default="output_tracked.mp4",
                        help="Output video path (when --save is used)")
    parser.add_argument("--show-fps", action="store_true",
                        help="Display FPS counter on video")
    parser.add_argument("--alert", action="store_true",
                        help="Enable persistent drone alert system")
    parser.add_argument("--alert-seconds", type=float, default=3.0,
                        help="Seconds a drone must persist before triggering alert")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable GUI window (for headless/server mode)")
    parser.add_argument("--save-mot", type=str, default=None,
                        help="Save tracking results in MOTChallenge format to this file")
    return parser.parse_args()


class DroneTracker:
    """End-to-end drone detection and tracking pipeline."""

    # Deterministic color palette for track IDs
    COLORS = [
        (255, 50, 50),    # Red
        (50, 255, 50),    # Green
        (50, 50, 255),    # Blue
        (255, 165, 0),    # Orange
        (128, 0, 128),    # Purple
        (0, 255, 255),    # Cyan
        (255, 20, 147),   # Deep Pink
        (0, 128, 255),    # Light Blue
        (255, 255, 0),    # Yellow
        (0, 200, 100),    # Teal
    ]

    def __init__(self, args):
        self.args = args

        # --- Device selection (M4 Mac → MPS, else CPU) ---
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = 0  # int, not string — avoids Ultralytics parsing issues
        else:
            self.device = "cpu"
        logger.info(f"Using device: {self.device}")
        logger.info(f"PyTorch {torch.__version__}")

        # --- Load model ---
        model_path = Path(args.model)
        if not model_path.exists():
            logger.error(f"Model not found: {model_path}")
            raise FileNotFoundError(f"Model not found: {model_path}")

        logger.info(f"Loading model: {model_path}")
        self.model = YOLO(str(model_path))
        logger.info(f"Model loaded: {self.model.names}")

        # --- Verify tracker config exists ---
        tracker_path = Path(args.tracker)
        if not tracker_path.exists():
            logger.warning(f"Tracker config not found: {tracker_path}. Using default bytetrack.yaml")
            self.tracker_config = "bytetrack.yaml"
        else:
            self.tracker_config = str(tracker_path)
            logger.info(f"Tracker config: {self.tracker_config}")

        # --- State ---
        self.track_history = defaultdict(list)   # {track_id: [(x,y), ...]}
        self.fps_buffer = []                     # Rolling FPS measurements
        self.alert_counter = defaultdict(int)    # {track_id: frames_seen}
        self.frame_count = 0
        self.mot_lines = []                      # MOTChallenge format output

    def draw_tracks(self, frame, results):
        """
        Draw bounding boxes, track IDs, confidence, and trajectory tails.
        Returns annotated frame.
        """
        if results[0].boxes is None or results[0].boxes.id is None:
            return frame

        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()

        active_ids = set()

        for box, track_id, conf in zip(boxes, track_ids, confidences):
            x, y, w, h = box
            x1, y1 = int(x - w / 2), int(y - h / 2)
            x2, y2 = int(x + w / 2), int(y + h / 2)

            color = self.COLORS[track_id % len(self.COLORS)]
            active_ids.add(track_id)

            # --- Bounding box ---
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # --- Label with ID and confidence ---
            label = f"Drone #{track_id} {conf:.2f}"
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            # Background rectangle for label readability
            cv2.rectangle(frame,
                          (x1, y1 - label_size[1] - 6),
                          (x1 + label_size[0], y1),
                          color, -1)
            cv2.putText(frame, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # --- Trajectory tail (last 50 points) ---
            center = (int(x), int(y))
            self.track_history[track_id].append(center)
            if len(self.track_history[track_id]) > 50:
                self.track_history[track_id].pop(0)

            # Draw polyline with fading opacity
            points = self.track_history[track_id]
            if len(points) > 1:
                pts = np.array(points, np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

            # --- Alert counter ---
            if self.args.alert:
                self.alert_counter[track_id] += 1

            # --- MOT format output ---
            if self.args.save_mot:
                # MOTChallenge: frame, id, x, y, w, h, conf, -1, -1, -1
                self.mot_lines.append(
                    f"{self.frame_count},{track_id},{x1},{y1},{int(w)},{int(h)},{conf:.4f},-1,-1,-1"
                )

        # --- Clean up stale tracks (not seen this frame) ---
        stale = [tid for tid in self.track_history if tid not in active_ids]
        for tid in stale:
            # Keep history for 120 frames in case track reappears
            if len(self.track_history[tid]) > 0:
                self.track_history[tid].append(self.track_history[tid][-1])
                if len(self.track_history[tid]) > 120:
                    del self.track_history[tid]

        return frame

    def draw_hud(self, frame, avg_fps, num_drones):
        """Draw heads-up display: FPS, drone count, alerts."""
        h, w = frame.shape[:2]

        # --- FPS counter ---
        if self.args.show_fps:
            fps_text = f"FPS: {avg_fps:.1f}"
            cv2.putText(frame, fps_text, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # --- Drone count ---
        count_text = f"Drones: {num_drones}"
        cv2.putText(frame, count_text, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # --- Alert banners ---
        if self.args.alert:
            alert_y = 110
            for track_id, count in self.alert_counter.items():
                seconds = count / max(avg_fps, 1)
                if seconds > self.args.alert_seconds:
                    alert_text = f"ALERT: Drone #{track_id} detected {seconds:.1f}s"
                    # Red banner background
                    cv2.rectangle(frame, (15, alert_y - 25), (15 + len(alert_text) * 13, alert_y + 5),
                                  (0, 0, 180), -1)
                    cv2.putText(frame, alert_text, (20, alert_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    alert_y += 40

        return frame

    def run(self):
        """Main tracking loop."""
        # --- Parse source ---
        source = self.args.source
        if source.isdigit():
            source = int(source)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.error(f"Cannot open source: {self.args.source}")
            return

        # Get video properties
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Source: {self.args.source} ({width}x{height} @ {fps_in:.0f}fps"
                     f"{f', {total_frames} frames' if total_frames > 0 else ''})")

        # --- Video writer setup ---
        writer = None
        if self.args.save:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(self.args.output, fourcc, fps_in, (width, height))
            logger.info(f"Saving output to: {self.args.output}")

        logger.info("Starting drone detection & tracking... Press 'q' to quit.")
        logger.info(f"Config: conf={self.args.conf}, iou={self.args.iou}, "
                     f"imgsz={self.args.imgsz}, tracker={self.tracker_config}")

        # --- Main loop ---
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                logger.info("End of video / stream disconnected.")
                break

            self.frame_count += 1

            # --- Run YOLOv8 tracking ---
            # NOTE: persist=True is CRITICAL — without it, track IDs reset every frame
            # NOTE: half=False is CRITICAL — MPS does not support FP16 reliably
            # NOTE: augment=False for inference speed (enable for max accuracy offline)
            results = self.model.track(
                source=frame,
                conf=self.args.conf,
                iou=self.args.iou,
                imgsz=self.args.imgsz,
                tracker=self.tracker_config,
                persist=True,
                device=self.device,
                half=False,
                verbose=False,
                augment=False,
            )

            # --- Count active drones this frame ---
            num_drones = 0
            if results[0].boxes is not None and results[0].boxes.id is not None:
                num_drones = len(results[0].boxes.id)

            # --- Annotate frame ---
            frame = self.draw_tracks(frame, results)

            # --- FPS calculation (rolling 30-frame average) ---
            elapsed = time.perf_counter() - t0
            fps = 1.0 / max(elapsed, 1e-6)
            self.fps_buffer.append(fps)
            if len(self.fps_buffer) > 30:
                self.fps_buffer.pop(0)
            avg_fps = np.mean(self.fps_buffer)

            # --- HUD ---
            frame = self.draw_hud(frame, avg_fps, num_drones)

            # --- Progress log (every 100 frames) ---
            if self.frame_count % 100 == 0:
                pct = (self.frame_count / total_frames * 100) if total_frames > 0 else 0
                logger.info(f"Frame {self.frame_count}"
                            f"{f'/{total_frames} ({pct:.0f}%)' if total_frames > 0 else ''}"
                            f" | FPS: {avg_fps:.1f} | Drones: {num_drones}")

            # --- Write output ---
            if writer:
                writer.write(frame)

            # --- Display ---
            if not self.args.no_display:
                cv2.imshow("Drone Tracker", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("User quit.")
                    break
                elif key == ord("s"):
                    # Screenshot on 's' keypress
                    screenshot_path = f"screenshot_{self.frame_count}.jpg"
                    cv2.imwrite(screenshot_path, frame)
                    logger.info(f"Screenshot saved: {screenshot_path}")

        # --- Cleanup ---
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        # --- Save MOT results ---
        if self.args.save_mot and self.mot_lines:
            with open(self.args.save_mot, "w") as f:
                f.write("\n".join(self.mot_lines))
            logger.info(f"MOT results saved to {self.args.save_mot} ({len(self.mot_lines)} entries)")

        # --- Final stats ---
        logger.info("=" * 50)
        logger.info("SESSION COMPLETE")
        logger.info(f"Total frames processed: {self.frame_count}")
        logger.info(f"Average FPS: {np.mean(self.fps_buffer):.2f}")
        unique_tracks = len(set(tid for tid in self.alert_counter.keys()))
        logger.info(f"Unique drone tracks: {unique_tracks}")
        if self.args.alert:
            for tid, count in sorted(self.alert_counter.items()):
                seconds = count / max(np.mean(self.fps_buffer), 1)
                logger.info(f"  Drone #{tid}: visible for {seconds:.1f}s ({count} frames)")
        logger.info("=" * 50)


if __name__ == "__main__":
    args = parse_args()
    tracker = DroneTracker(args)
    tracker.run()
