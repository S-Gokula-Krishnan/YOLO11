"""Export the best-performing model (from test evaluation) to ONNX and stage deploy/ artifacts."""

import json
import shutil
from pathlib import Path
from ultralytics import YOLO


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_JSON = REPO_ROOT / "reports" / "metrics_comparison.json"
DEPLOY_DIR = REPO_ROOT / "deploy"
V11_BEST = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolo11n_gates" / "weights" / "best.pt"
V8_BEST = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolov8n_gates" / "weights" / "best.pt"


def select_best_model() -> tuple[str, Path]:
    """Select the winning model strictly from measured test results."""
    if REPORTS_JSON.exists():
        data = json.loads(REPORTS_JSON.read_text(encoding="utf-8"))
        t11 = data["models"]["YOLOv11n"]["test"]
        t8 = data["models"]["YOLOv8n"]["test"]
        score_8 = (
            float(t8["map50_95"]),
            float(t8["map50"]),
            float(t8["f1_score"]),
            float(t8["macro_f1"]),
        )
        score_11 = (
            float(t11["map50_95"]),
            float(t11["map50"]),
            float(t11["f1_score"]),
            float(t11["macro_f1"]),
        )
        if score_8 >= score_11:
            return "YOLOv8n", V8_BEST
        return "YOLOv11n", V11_BEST
    return "YOLOv8n", V8_BEST


def main() -> None:
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    winner_name, src_pt = select_best_model()
    if not src_pt.exists():
        raise FileNotFoundError(f"Selected best weights not found: {src_pt}")

    print(f"Best model on test split: {winner_name} ({src_pt})")
    dest_pt = DEPLOY_DIR / "best_model.pt"
    shutil.copy2(src_pt, dest_pt)

    # Export ONNX from a copy inside deploy/ so source runs/ weights dir stays untouched
    model = YOLO(str(dest_pt))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=640,
            simplify=True,
            opset=12,
        )
    )
    dest_onnx = DEPLOY_DIR / "best_model.onnx"
    if exported.resolve() != dest_onnx.resolve():
        shutil.move(str(exported), str(dest_onnx))

    (DEPLOY_DIR / "classes.txt").write_text("green gate\nred gate\n", encoding="utf-8")
    (DEPLOY_DIR / "selected_model.json").write_text(
        json.dumps(
            {
                "selected_model": winner_name,
                "source_weights": str(src_pt),
                "pt_path": str(dest_pt),
                "onnx_path": str(dest_onnx),
                "imgsz": 640,
                "opset": 12,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {dest_pt}")
    print(f"Saved: {dest_onnx}")
    print(f"Saved: {DEPLOY_DIR / 'classes.txt'}")


if __name__ == "__main__":
    main()
