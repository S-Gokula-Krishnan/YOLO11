"""Single-image inference script for TRITON AUV gate detection."""

import argparse
import time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


DEPLOY_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = DEPLOY_DIR / "best_model.pt"
CLASSES_FILE = DEPLOY_DIR / "classes.txt"
CLASS_COLORS = {
    "green gate": (80, 220, 100),
    "red gate": (60, 70, 240),
}


def load_classes(path: Path) -> list[str]:
    if path.exists():
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ["green gate", "red gate"]


def run_image_inference(
    image_path: Path,
    weights_path: Path,
    output_path: Path | None,
    conf: float = 0.25,
    iou: float = 0.50,
    imgsz: int = 640,
) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    classes = load_classes(CLASSES_FILE)
    model = YOLO(str(weights_path))

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Failed to decode image: {image_path}")

    # Single warmup pass
    model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    results = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    annotated = frame.copy()
    detections = []
    res = results[0]
    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = classes[cls_id] if cls_id < len(classes) else res.names.get(cls_id, str(cls_id))
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            detections.append((cls_name, score, (x1, y1, x2, y2)))

            color = CLASS_COLORS.get(cls_name, (0, 178, 190))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{cls_name} {score * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ly = max(y1 - th - 8, 0)
            cv2.rectangle(annotated, (x1, ly), (x1 + tw + 10, ly + th + 8), color, -1)
            cv2.putText(annotated, label, (x1 + 5, ly + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out_file = output_path or image_path.with_name(f"{image_path.stem}_pred{image_path.suffix}")
    cv2.imwrite(str(out_file), annotated)

    print(f"Model: {weights_path.name} | Device: {device} | Latency: {latency_ms:.2f} ms")
    print(f"Detections ({len(detections)}):")
    for cls_name, score, coords in detections:
        print(f"  - {cls_name}: {score:.4f} box={coords}")
    print(f"Saved annotated output to: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TRITON AUV single-image gate inference")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to .pt, .onnx, or .engine")
    parser.add_argument("--output", type=Path, default=None, help="Output annotated image path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    args = parser.parse_args()
    run_image_inference(args.image, args.weights, args.output, args.conf, args.iou, args.imgsz)


if __name__ == "__main__":
    main()
