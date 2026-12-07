"""Final, one-pass held-out test evaluation at a validation-frozen threshold."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/detect/gate_detection/yolov8n_gates_improved_v1/weights/best.pt")
    parser.add_argument("--threshold", type=Path, default=REPORTS / "yolov8n_threshold_search_improved_v1.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation.")
    frozen = json.loads(args.threshold.read_text(encoding="utf-8"))
    conf = float(frozen["best_confidence"])
    model = YOLO(str(args.weights))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # This is the only test-split pass for this candidate. Keep the threshold frozen from val.
    result = model.val(data=str(ROOT / "gate_COMBINED-1/data_abs.yaml"), split="test",
                       imgsz=640, conf=conf, iou=0.50, device=0, batch=16,
                       workers=0, plots=True,
                       project=str(ROOT / "experiments/yolov8n/eval_artifacts"),
                       name="yolov8n_improved_v1_test_final", exist_ok=False, verbose=False)
    classes = list(model.names.values())
    per_class = {}
    for index, name in enumerate(classes):
        per_class[name] = {
            "precision_percent": round(float(result.box.p[index]) * 100, 2),
            "recall_percent": round(float(result.box.r[index]) * 100, 2),
            "f1_percent": round(float(result.box.f1[index]) * 100, 2),
            "ap50_percent": round(float(result.box.ap50[index]) * 100, 2),
            "ap50_95_percent": round(float(result.box.ap[index]) * 100, 2),
        }
    map75 = float(result.box.all_ap[:, 5].mean()) * 100 if len(result.box.all_ap) else 0.0
    speed = {key: round(float(value), 3) for key, value in result.speed.items()}
    total_ms = speed.get("preprocess", 0) + speed.get("inference", 0) + speed.get("postprocess", 0)
    params = sum(p.numel() for p in model.model.parameters())
    evaluated = {
        "model": "YOLOv8n improved v1",
        "weights": str(args.weights.resolve()),
        "split": "test (held out; evaluated once)",
        "images": 163,
        "instances": 534,
        "imgsz": 640,
        "confidence_threshold_frozen_from_validation": conf,
        "comparison_note": "Original test confidence was not recorded in its existing report. Test metrics here use the frozen validation threshold; threshold-dependent values are not a fully like-for-like comparison. mAP also reflects the confidence cutoff used for this one-pass test.",
        "iou_threshold": 0.5,
        "precision_percent": round(float(result.box.mp) * 100, 2),
        "recall_percent": round(float(result.box.mr) * 100, 2),
        "f1_percent": round(float(result.box.f1.mean()) * 100, 2),
        "macro_f1_percent": round(sum(x["f1_percent"] for x in per_class.values()) / max(len(per_class), 1), 2),
        "map50_percent": round(float(result.box.map50) * 100, 2),
        "map50_95_percent": round(float(result.box.map) * 100, 2),
        "map75_percent": round(map75, 2),
        "per_class": per_class,
        "runtime_ms_per_image": speed,
        "total_pipeline_ms": round(total_ms, 3),
        "fps_inference": round(1000 / speed["inference"], 2) if speed.get("inference", 0) else None,
        "fps_pipeline": round(1000 / total_ms, 2) if total_ms else None,
        "model_size_mb": round(args.weights.stat().st_size / (1024 * 1024), 2),
        "parameters_millions": round(params / 1e6, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "validation_threshold_search": str(args.threshold.resolve()),
        "evaluation_artifacts": str(result.save_dir),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "improved_metrics.json").write_text(json.dumps(evaluated, indent=2), encoding="utf-8")

    baseline = json.loads((REPORTS / "yolov8n_test_metrics.json").read_text(encoding="utf-8"))
    def pct(obj, key):
        return obj.get(key)
    rows = [
        ("Precision", baseline["precision_percent"], evaluated["precision_percent"], "≥91%"),
        ("Recall", baseline["recall_percent"], evaluated["recall_percent"], "≥88%"),
        ("F1-score", baseline["f1_percent"], evaluated["f1_percent"], "≥89%"),
        ("Macro-F1", None, evaluated["macro_f1_percent"], "≥89%"),
        ("mAP@50", baseline["map50_percent"], evaluated["map50_percent"], "≥92%"),
        ("mAP@50–95", baseline["map50_95_percent"], evaluated["map50_95_percent"], "≥86%"),
        ("mAP@75", baseline["map75_percent"], evaluated["map75_percent"], "≥87%"),
        ("Green gate AP50", baseline["per_class"]["green gate"]["ap50_percent"], per_class["green gate"]["ap50_percent"], "≥93%"),
        ("Red gate AP50", baseline["per_class"]["red gate"]["ap50_percent"], per_class["red gate"]["ap50_percent"], "≥91%"),
        ("Green gate F1", baseline["per_class"]["green gate"]["f1_percent"], per_class["green gate"]["f1_percent"], "≥90%"),
        ("Red gate F1", baseline["per_class"]["red gate"]["f1_percent"], per_class["red gate"]["f1_percent"], "≥88%"),
        ("Inference (ms)", baseline["speed_ms_per_image"]["inference"], speed["inference"], "≤5 ms"),
        ("FPS (pipeline)", None, evaluated["fps_pipeline"], "≥150"),
        ("Model size (MB)", baseline.get("model_size_mb", 23.37), evaluated["model_size_mb"], "≤25 MB"),
    ]
    with (REPORTS / "improved_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Original", "Improved v1", "Target", "Met?"])
        for label, old, new, target in rows:
            threshold = float(target.strip("≥≤ %msMB"))
            met = "Yes" if new is not None and ((new <= threshold) if target.startswith("≤") else (new >= threshold)) else "No"
            writer.writerow([label, old if old is not None else "N/A", new if new is not None else "N/A", target, met])
    lines = ["# Improved YOLOv8n comparison", "",
             f"Validation-selected confidence threshold: **{conf:.4f}**. Test was evaluated once at this frozen threshold.",
             "Original test metrics are carried forward from the existing baseline report; baseline confidence metadata was not recorded. The candidate’s test mAP reflects the confidence cutoff, so direct mAP comparison is limited.", "",
             "| Metric | Original | Improved v1 | Target | Met? |", "|---|---:|---:|---:|:---:|"]
    for label, old, new, target in rows:
        threshold = float(target.strip("≥≤ %msMB"))
        met = "Yes" if new is not None and ((new <= threshold) if target.startswith("≤") else (new >= threshold)) else "No"
        def fmt(value): return "N/A" if value is None else f"{value:.2f}"
        lines.append(f"| {label} | {fmt(old)} | {fmt(new)} | {target} | {met} |")
    lines.extend(["", f"Best checkpoint: `{args.weights.resolve()}`", f"Test output: `{result.save_dir}`", ""])
    (REPORTS / "improved_yolov8n_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(evaluated, indent=2))
    print(f"Saved {REPORTS / 'improved_yolov8n_comparison.md'} and improved_metrics.csv/json")


if __name__ == "__main__":
    main()
