"""Local YOLOv8n gate detection studio (keeps all existing checkpoints intact)."""
from __future__ import annotations

import base64
import io
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/detect/gate_detection/yolov8n_gates_improved_v1/weights/best.pt"
if not WEIGHTS.exists():
    raise FileNotFoundError(f"Improved checkpoint not found: {WEIGHTS}")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU mode"
model = YOLO(str(WEIGHTS))
COMPARE_WEIGHTS = ROOT / "runs/detect/gate_detection/yolov8n_gates/weights/best.pt"
compare_model = None
compare_lock = threading.Lock()


def image_to_bgr(file_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def infer(frame: np.ndarray, conf: float, imgsz: int, detector=model) -> dict:
    start = time.perf_counter()
    result = detector.predict(frame, conf=conf, imgsz=imgsz, device=DEVICE, verbose=False)[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    annotated = result.plot(line_width=3, labels=True, conf=True)
    ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode annotated image")
    detections = []
    counts = {"green gate": 0, "red gate": 0}
    for box in result.boxes:
        class_id = int(box.cls.item())
        name = result.names.get(class_id, f"class {class_id}")
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        counts[name] = counts.get(name, 0) + 1
        detections.append({"class": name, "confidence": round(float(box.conf.item()), 4),
                           "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                   "width": round(x2-x1, 1), "height": round(y2-y1, 1)}})
    return {"annotated_image": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii"),
            "detections": detections, "counts": counts, "total": len(detections),
            "inference_ms": round(elapsed, 1)}


def get_compare_model():
    global compare_model
    with compare_lock:
        if compare_model is None and COMPARE_WEIGHTS.is_file():
            compare_model = YOLO(str(COMPARE_WEIGHTS))
    return compare_model


@app.get("/")
def index():
    samples = sorted((ROOT / "gate_COMBINED-1/test/images").glob("*.jpg"))[:16]
    return render_template("app_improved.html", samples=[p.name for p in samples],
                           device=DEVICE_NAME, model_name=WEIGHTS.parent.parent.name)


@app.post("/api/detect")
def detect():
    try:
        conf = min(0.95, max(0.05, float(request.form.get("conf", 0.4))))
        imgsz = int(request.form.get("imgsz", 640))
        if imgsz not in (320, 480, 640, 800, 1024):
            return jsonify(error="Unsupported image size"), 400
        if "file" in request.files and request.files["file"].filename:
            raw = request.files["file"].read()
        elif request.form.get("image"):
            raw = base64.b64decode(request.form["image"].split(",")[-1])
        elif request.form.get("sample"):
            sample = Path(request.form["sample"]).name
            sample_path = ROOT / "gate_COMBINED-1/test/images" / sample
            if not sample_path.is_file():
                return jsonify(error="Sample image not found"), 404
            raw = sample_path.read_bytes()
        else:
            return jsonify(error="Choose an image or sample"), 400
        frame = image_to_bgr(raw)
        output = infer(frame, conf, imgsz)
        if request.form.get("compare") == "1":
            candidate = get_compare_model()
            if candidate is None:
                return jsonify(error="Fine-tune comparison checkpoint is unavailable"), 404
            candidate_output = infer(frame, conf, imgsz, candidate)
            output["comparison"] = {
                "baseline": {key: candidate_output[key] for key in ("annotated_image", "detections", "counts", "total")},
                "improved_v1": {key: output[key] for key in ("annotated_image", "detections", "counts", "total")},
            }
        return jsonify(output)
    except Exception as exc:
        return jsonify(error=str(exc)), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8502"))
    print(f"YOLOv8n Vision Studio ready at http://127.0.0.1:{port} ({DEVICE_NAME})")
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
