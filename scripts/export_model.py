"""
export_model.py — Export YOLO model to CoreML / ONNX for maximum M4 performance
================================================================================
Usage:
  # Export to CoreML (best for M4 — uses Apple Neural Engine, 3-5x faster)
  python scripts/export_model.py --model models/best.pt --format coreml

  # Export to ONNX (fallback if CoreML has issues)
  python scripts/export_model.py --model models/best.pt --format onnx

  # Benchmark all formats
  python scripts/export_model.py --model models/best.pt --benchmark
"""

import argparse
import time
from pathlib import Path
import torch
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Export & benchmark drone YOLO model")
    parser.add_argument("--model", type=str, default="models/best.pt", help="YOLO .pt weights")
    parser.add_argument("--format", type=str, choices=["coreml", "onnx", "both"], default="coreml")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark")
    return parser.parse_args()


def export_coreml(model_path, imgsz):
    """Export to CoreML — uses M4's ANE (Apple Neural Engine) for fastest inference."""
    from ultralytics import YOLO

    print("=" * 50)
    print("EXPORTING TO COREML")
    print("=" * 50)

    model = YOLO(model_path)
    model.export(
        format="coreml",
        imgsz=imgsz,
        nms=True,          # Bake NMS into the model
        half=False,         # FP32 for reliability
    )
    print("[INFO] CoreML export complete.")
    print(f"[INFO] Look for .mlpackage file next to {model_path}")


def export_onnx(model_path, imgsz):
    """Export to ONNX — good cross-platform fallback."""
    from ultralytics import YOLO

    print("=" * 50)
    print("EXPORTING TO ONNX")
    print("=" * 50)

    model = YOLO(model_path)
    model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        half=False,
    )
    print("[INFO] ONNX export complete.")
    print(f"[INFO] Look for .onnx file next to {model_path}")


def benchmark_pytorch(model_path, imgsz, num_warmup=10, num_runs=100):
    """Benchmark PyTorch inference speed on MPS/CPU."""
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n--- PyTorch Benchmark ({device}) ---")

    model = YOLO(model_path)

    # Create a dummy frame (BGR, like OpenCV would produce)
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Warmup
    print(f"[INFO] Warming up ({num_warmup} runs)...")
    for _ in range(num_warmup):
        _ = model.predict(dummy, device=device, half=False, verbose=False, imgsz=imgsz)

    # Benchmark
    print(f"[INFO] Benchmarking ({num_runs} runs)...")
    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = model.predict(dummy, device=device, half=False, verbose=False, imgsz=imgsz)
        times.append(time.perf_counter() - t0)

    avg_ms = sum(times) / len(times) * 1000
    avg_fps = 1000 / avg_ms
    p50_ms = sorted(times)[len(times) // 2] * 1000
    p95_ms = sorted(times)[int(len(times) * 0.95)] * 1000

    print(f"  Avg:  {avg_ms:.1f}ms ({avg_fps:.1f} FPS)")
    print(f"  P50:  {p50_ms:.1f}ms")
    print(f"  P95:  {p95_ms:.1f}ms")
    print(f"  Min:  {min(times)*1000:.1f}ms  Max: {max(times)*1000:.1f}ms")

    return avg_fps


def main():
    args = parse_args()

    if args.benchmark:
        print("=" * 50)
        print(f"BENCHMARKING: {args.model} @ {args.imgsz}px")
        print("=" * 50)
        benchmark_pytorch(args.model, args.imgsz)
    else:
        if args.format in ("coreml", "both"):
            export_coreml(args.model, args.imgsz)
        if args.format in ("onnx", "both"):
            export_onnx(args.model, args.imgsz)


if __name__ == "__main__":
    main()
