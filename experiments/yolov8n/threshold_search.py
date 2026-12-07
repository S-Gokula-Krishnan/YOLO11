"""Find a confidence threshold using validation images only."""
import csv
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "runs/detect/gate_detection/yolov8n_gates/weights/best.pt")
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPU detector evaluation.")
    print("Evaluating the validation split to obtain the detector's confidence curves…")
    model = YOLO(str(weights))
    result = model.val(data=str(ROOT / "gate_COMBINED-1/data_abs.yaml"), split="val",
                       imgsz=640, conf=0.001, iou=0.50, device=0, batch=16,
                       workers=0, plots=True,
                       project=str(ROOT / "experiments/yolov8n/eval_artifacts"),
                       name="yolov8n_val_threshold", exist_ok=True, verbose=False)
    confidence, per_class_f1 = result.box.curves_results[1][:2]
    macro_f1 = np.asarray(per_class_f1).mean(axis=0)
    best_idx = int(np.argmax(macro_f1))
    rows = [{"confidence": float(conf), "macro_f1": round(float(f1) * 100, 4)}
            for conf, f1 in zip(confidence, macro_f1)]
    best = {"confidence": round(float(confidence[best_idx]), 4),
            "macro_f1": round(float(macro_f1[best_idx]) * 100, 2),
            "per_class_f1": {name: round(float(per_class_f1[i, best_idx]) * 100, 2)
                             for i, name in enumerate(model.names.values())}}
    OUT.mkdir(exist_ok=True)
    summary = {"model": str(weights), "split": "valid", "images": 327,
               "matching_iou": 0.5, "best_confidence": best["confidence"],
               "best_metrics": best, "sweep": rows}
    (OUT / f"yolov8n_threshold_search_{args.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / f"yolov8n_threshold_search_{args.tag}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["confidence", "macro_f1"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation images: 327")
    print(f"Best confidence: {best['confidence']:.3f}; Macro-F1={best['macro_f1']:.2f}%; per-class F1={best['per_class_f1']}")
    print(f"Saved to {OUT / f'yolov8n_threshold_search_{args.tag}.json'}")


if __name__ == "__main__":
    main()
