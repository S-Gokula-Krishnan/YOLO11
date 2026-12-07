"""Fine-tune the existing YOLOv8n checkpoint into an isolated new run."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/detect/gate_detection/yolov8n_gates/weights/best.pt"
PROJECT = ROOT / "runs/detect/gate_detection"


def train(batch: int, name: str):
    model = YOLO(str(SOURCE))
    return model.train(
        data=str(ROOT / "gate_COMBINED-1/data_abs.yaml"),
        epochs=100, imgsz=640, batch=batch, device=0, workers=4, seed=42,
        deterministic=True, optimizer="AdamW", lr0=0.0005, lrf=0.001,
        momentum=0.937, weight_decay=0.0005, warmup_epochs=3, cos_lr=True,
        amp=True, patience=30, close_mosaic=10,
        hsv_h=0.02, hsv_s=0.75, hsv_v=0.45, flipud=0.4, fliplr=0.5,
        mosaic=1.0, mixup=0.2, copy_paste=0.15, degrees=15.0,
        translate=0.15, scale=0.6, shear=3.0, perspective=0.0001,
        box=10.0, cls=0.5, dfl=1.8,
        resume=False, plots=True, save=True, val=True,
        project=str(PROJECT), name=name, exist_ok=False, verbose=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU training is disabled.")
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    if (PROJECT / "yolov8n_gates_improved_v1").exists():
        raise FileExistsError("Improved v1 output already exists; refusing to overwrite it.")
    print(f"Source checkpoint: {SOURCE}")
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB)")
    last_error = None
    for batch in (16, 8, 4):
        name = "yolov8n_gates_improved_v1" if batch == 16 else f"yolov8n_gates_improved_v1_batch{batch}"
        if (PROJECT / name).exists():
            raise FileExistsError(f"Refusing to overwrite existing run: {PROJECT / name}")
        print(f"Starting separate fine-tune with batch={batch}, output={name}", flush=True)
        try:
            result = train(batch, name)
            save_dir = Path(result.save_dir)
            meta = {"source_checkpoint": str(SOURCE), "batch": batch,
                    "save_dir": str(save_dir), "best_checkpoint": str(save_dir / "weights/best.pt"),
                    "epochs_logged": len(list(__import__('csv').DictReader((save_dir / 'results.csv').open(encoding='utf-8'))))}
            (save_dir / "fine_tune_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Fine-tune completed: {meta['best_checkpoint']}", flush=True)
            return
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            last_error = exc
            print(f"CUDA out of memory at batch={batch}; retrying with a fresh smaller-batch run.", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("Training failed at batch sizes 16, 8, and 4") from last_error


if __name__ == "__main__":
    main()
