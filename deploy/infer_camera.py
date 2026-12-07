"""Live camera inference script for TRITON AUV / Jetson Orin Nano."""

import argparse
import time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


DEPLOY_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = DEPLOY_DIR / "best_model.pt"
CLASS_COLORS = {
    "green gate": (80, 220, 100),
    "red gate": (60, 70, 240),
}


def gstreamer_csi_pipeline(width: int = 1280, height: int = 720, fps: int = 30) -> str:
    """Return GStreamer pipeline string for IMX219/CSI camera on Jetson."""
    return (
        f"nvarguscamerasrc ! video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"format=NV12, framerate={fps}/1 ! nvvidconv ! video/x-raw, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TRITON AUV live camera gate detection")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to .pt, .onnx, or .engine")
    parser.add_argument("--source", default="0", help="Camera index, video path, or 'csi' for Jetson CSI camera")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--headless", action="store_true", help="Disable cv2.imshow (for SSH/AUV headless mode)")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))

    if args.source == "csi":
        cap = cv2.VideoCapture(gstreamer_csi_pipeline(), cv2.CAP_GSTREAMER)
    elif str(args.source).isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    prev_t = time.perf_counter()
    print(f"Streaming started with {args.weights.name} on device={device}. Press 'q' to exit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t0 = time.perf_counter()
            results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-4)
            prev_t = now

            res = results[0]
            annotated = frame.copy()
            count = 0
            if res.boxes is not None:
                count = len(res.boxes)
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = res.names.get(cls_id, str(cls_id))
                    score = float(box.conf[0].item())
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    color = CLASS_COLORS.get(cls_name, (0, 178, 190))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(
                        annotated,
                        f"{cls_name} {score*100:.1f}%",
                        (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )

            hud = f"FPS: {fps:.1f} | Latency: {infer_ms:.1f}ms | Gates: {count}"
            cv2.putText(annotated, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

            if args.headless:
                print(hud)
            else:
                cv2.imshow("TRITON AUV Gate Detection", annotated)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
