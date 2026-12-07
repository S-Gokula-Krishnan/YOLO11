"""Train YOLOv8n on the gate_COMBINED-1 dataset for TRITON AUV gate detection."""

import argparse
import gc
import json
from pathlib import Path
import torch
from ultralytics import YOLO


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = REPO_ROOT / "gate_COMBINED-1" / "data_abs.yaml"
PRETRAINED_WEIGHTS = REPO_ROOT / "yolov8n.pt"
PROJECT_DIR = REPO_ROOT / "runs" / "detect" / "gate_detection"
RUN_NAME = "yolov8n_gates"


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if an exception indicates CUDA out-of-memory."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def train_with_batch(batch_size: int, exist_ok: bool, workers: int = 4, resume_ckpt: Path | None = None) -> object:
    """Run YOLOv8n training with the specified batch size on GPU 0."""
    if resume_ckpt is not None:
        model = YOLO(str(resume_ckpt))
        return model.train(
            resume=str(resume_ckpt),
            batch=batch_size,
            device=0,
            workers=workers,
        )

    weights_arg = str(PRETRAINED_WEIGHTS) if PRETRAINED_WEIGHTS.exists() else "yolov8n.pt"
    model = YOLO(weights_arg)

    return model.train(
        data=str(DATA_YAML),
        epochs=150,
        imgsz=640,
        batch=batch_size,
        device=0,
        patience=25,
        workers=workers,
        seed=0,
        deterministic=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,
        amp=True,
        cache=False,
        close_mosaic=15,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.3,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        box=9.0,
        cls=0.5,
        dfl=1.5,
        resume=False,
        plots=True,
        save=True,
        val=True,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=exist_ok,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on gate_COMBINED-1.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted yolov8n_gates run from last.pt")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (use 0-2 if Windows RAM is low)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training; CPU fallback is disabled.")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    last_ckpt = PROJECT_DIR / RUN_NAME / "weights" / "last.pt"
    if args.resume and last_ckpt.exists():
        print("=" * 60)
        print(f"RESUMING YOLOv8n TRAINING FROM: {last_ckpt} (workers={args.workers})")
        print("=" * 60)
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True, workers=args.workers)
        save_dir = Path(results.save_dir)
        meta = {
            "batch_size_used": getattr(results, "args", None) and getattr(results.args, "batch", 16) or 16,
            "workers_used": args.workers,
            "resumed_from": str(last_ckpt),
            "save_dir": str(save_dir),
            "best_weights": str(save_dir / "weights" / "best.pt"),
        }
        (Path(__file__).resolve().parent / "train_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"Resumed training completed! Results saved to: {save_dir}")
        return

    print("=" * 60)
    print("TRITON AUV - YOLOv8n GATE DETECTION TRAINING")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Data: {DATA_YAML}")
    print(f"Output: {PROJECT_DIR / RUN_NAME}")
    print("=" * 60)

    batch_candidates = [16, 8, 4]
    last_error = None
    for idx, batch_size in enumerate(batch_candidates):
        try:
            print(f"Starting training with batch={batch_size}...")
            results = train_with_batch(batch_size=batch_size, exist_ok=(idx > 0))
            save_dir = Path(results.save_dir)
            meta = {
                "batch_size_used": batch_size,
                "save_dir": str(save_dir),
                "best_weights": str(save_dir / "weights" / "best.pt"),
            }
            meta_path = Path(__file__).resolve().parent / "train_metadata.json"
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Training completed! Actual batch size used: {batch_size}")
            print(f"Results saved to: {save_dir}")
            return
        except RuntimeError as exc:
            if not is_cuda_oom(exc):
                raise
            last_error = exc
            print(f"CUDA OOM at batch={batch_size}: {exc}")
            gc.collect()
            torch.cuda.empty_cache()

    raise RuntimeError(f"Training failed due to CUDA OOM even at batch=4: {last_error}")


if __name__ == "__main__":
    main()
