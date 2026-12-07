"""Export the best currently verified YOLOv8n detector for deployment."""
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/detect/gate_detection/yolov8n_gates/weights/best.pt"
DEST = ROOT / "deploy_best"


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    DEST.mkdir(exist_ok=True)
    pt = DEST / "gate_yolov8n_best.pt"
    shutil.copy2(SOURCE, pt)
    model = YOLO(str(pt))
    exported = Path(model.export(format="onnx", imgsz=640, simplify=True, opset=12, dynamic=False))
    onnx = DEST / "gate_yolov8n_best.onnx"
    if exported.resolve() != onnx.resolve():
        shutil.copy2(exported, onnx)
    metrics = json.loads((ROOT / "reports/yolov8n_test_metrics.json").read_text(encoding="utf-8"))
    threshold = json.loads((ROOT / "reports/yolov8n_threshold_search.json").read_text(encoding="utf-8"))["best_confidence"]
    config = {
        "model": "YOLOv8n gate detector (best verified model)",
        "source": "original baseline checkpoint; fine-tuned v1 was not promoted after held-out evaluation",
        "classes": ["green gate", "red gate"],
        "imgsz": 640,
        "conf_threshold_validation": threshold,
        "iou_threshold": 0.5,
        "historical_test_metrics": {
            "precision_percent": metrics["precision_percent"],
            "recall_percent": metrics["recall_percent"],
            "f1_percent": metrics["f1_percent"],
            "map50_percent": metrics["map50_percent"],
            "map50_95_percent": metrics["map50_95_percent"],
            "baseline_confidence_not_recorded": True,
        },
        "deploy_target": "Jetson Dev Kit 4GB",
        "jetson_note": "Build TensorRT engine on the Jetson device; do not copy an engine from Windows.",
        "pt_file": pt.name,
        "onnx_file": onnx.name,
    }
    (DEST / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"PyTorch: {pt} ({pt.stat().st_size / 1024**2:.2f} MB)")
    print(f"ONNX: {onnx} ({onnx.stat().st_size / 1024**2:.2f} MB)")
    print(f"Config: {DEST / 'model_config.json'}")


if __name__ == "__main__":
    main()
