"""FPS, latency, and memory benchmark script for Jetson Orin Nano 4GB / GPU hosts."""

import argparse
import time
from pathlib import Path
import numpy as np
import psutil
import torch
from ultralytics import YOLO

from model_warmup import warmup_model


DEPLOY_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = DEPLOY_DIR / "best_model.pt"


def benchmark(weights_path: Path, imgsz: int = 640, runs: int = 200, warmup_iters: int = 30) -> None:
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    warmup_model(weights_path, imgsz=imgsz, iterations=warmup_iters, device=device)

    model = YOLO(str(weights_path))
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    latencies_ms = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(source=dummy, imgsz=imgsz, conf=0.25, iou=0.50, device=device, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    gpu_peak_mb = (torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0

    print("=" * 60)
    print(f"BENCHMARK: {weights_path.name} (imgsz={imgsz}, runs={runs}, device={device})")
    print(f"File size:      {weights_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"Mean latency:   {mean_ms:.2f} ms")
    print(f"Median latency: {np.median(arr):.2f} ms")
    print(f"P95 latency:    {np.percentile(arr, 95):.2f} ms")
    print(f"Throughput:     {fps:.1f} FPS")
    print(f"Process RSS:    {rss_mb:.1f} MB")
    if torch.cuda.is_available():
        print(f"Peak CUDA mem:  {gpu_peak_mb:.2f} MB")
    print("=" * 60)
    print("Jetson Orin Nano TensorRT build command (run ON Jetson):")
    print("  /usr/src/tensorrtx/bin/trtexec --onnx=best_model.onnx --saveEngine=best_model.engine --fp16")
    print("  (or: /usr/src/tensorrt/bin/trtexec --onnx=best_model.onnx --saveEngine=best_model.engine --fp16)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark model FPS, latency, and memory.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to .pt, .onnx, or .engine")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    args = parser.parse_args()
    benchmark(args.weights, imgsz=args.imgsz, runs=args.runs, warmup_iters=args.warmup)


if __name__ == "__main__":
    main()
