"""Model warmup utility for TRITON AUV Jetson Orin Nano deployment."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "best_model.pt"


def warmup_model(weights_path: Path, imgsz: int = 640, iterations: int = 20, device: str | int = 0) -> float:
    """Load model and execute dummy forward passes to stabilize CUDA/TensorRT kernels."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    resolved_device = device if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    t_start = time.perf_counter()
    for _ in range(iterations):
        model.predict(source=dummy, imgsz=imgsz, device=resolved_device, verbose=False)
    if torch.cuda.is_available() and resolved_device != "cpu":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t_start
    print(f"Warmup complete: {iterations} passes on {weights_path.name} ({resolved_device}) in {elapsed_s:.2f}s")
    return elapsed_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm up TRITON AUV gate detector.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to .pt, .onnx, or .engine file")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--iters", type=int, default=20, help="Number of warmup iterations")
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu'")
    args = parser.parse_args()

    dev = int(args.device) if str(args.device).isdigit() else args.device
    warmup_model(args.weights, imgsz=args.imgsz, iterations=args.iters, device=dev)


if __name__ == "__main__":
    main()
