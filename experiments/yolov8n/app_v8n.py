"""Localhost Flask testing web app for TRITON AUV YOLOv8n gate detection (port 5001)."""

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parents[1]
OUTPUT_DIR = APP_DIR / "static" / "outputs"
PLOTS_DIR = APP_DIR / "static" / "plots"
REPORTS_JSON = REPO_ROOT / "reports" / "metrics_comparison.json"

V8_WEIGHTS = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolov8n_gates" / "weights" / "best.pt"
V11_WEIGHTS = REPO_ROOT / "runs" / "detect" / "gate_detection" / "yolo11n_gates" / "weights" / "best.pt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    "green gate": (80, 220, 100),
    "red gate": (60, 70, 240),
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

_models: Dict[str, YOLO] = {}
_locks: Dict[str, threading.Lock] = {
    "yolov8n": threading.Lock(),
    "yolo11n": threading.Lock(),
}


def get_model(key: str) -> YOLO:
    """Lazy-load and cache YOLO models safely."""
    if key not in _models:
        if key == "yolov8n":
            path = V8_WEIGHTS if V8_WEIGHTS.exists() else (REPO_ROOT / "yolov8n.pt")
        else:
            path = V11_WEIGHTS if V11_WEIGHTS.exists() else (REPO_ROOT / "yolo11n.pt")
        model = YOLO(str(path))
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        model.predict(source=dummy, imgsz=640, device=DEVICE, verbose=False)
        _models[key] = model
    return _models[key]


def get_v8_info() -> Dict[str, Any]:
    """Return metadata for the active YOLOv8n checkpoint."""
    path = V8_WEIGHTS if V8_WEIGHTS.exists() else (REPO_ROOT / "yolov8n.pt")
    model = get_model("yolov8n")
    params = sum(p.numel() for p in model.model.parameters())
    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 2) if path.exists() else 0.0
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    return {
        "name": f"YOLOv8n ({path.name})",
        "size_mb": size_mb,
        "params_str": f"{params / 1e6:.2f}M ({params:,})",
        "classes": names,
        "device_name": DEVICE_NAME,
    }


def get_default_conf() -> float:
    if REPORTS_JSON.exists():
        try:
            data = json.loads(REPORTS_JSON.read_text(encoding="utf-8"))
            return float(data.get("settings", {}).get("conf_threshold", 0.25))
        except Exception:
            pass
    return 0.25


def run_inference_on_frame(
    model_key: str,
    frame: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.50,
) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
    """Run inference with the requested model and draw clean bounding boxes."""
    model = get_model(model_key)
    lock = _locks[model_key]
    with lock:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = model.predict(source=frame, imgsz=640, conf=conf, iou=iou, device=DEVICE, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    res = results[0]
    annotated = frame.copy()
    detections: List[Dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = res.names.get(cls_id, f"class_{cls_id}")
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            detections.append(
                {
                    "class_name": cls_name,
                    "confidence": round(score, 4),
                    "box": f"({x1}, {y1}, {x2}, {y2})",
                }
            )
            color = CLASS_COLORS.get(cls_name, (0, 178, 190))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"{cls_name.upper()} {score * 100:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ly = max(y1 - th - 10, 0)
            cv2.rectangle(annotated, (x1, ly), (x1 + tw + 12, ly + th + 10), color, -1)
            cv2.putText(annotated, label, (x1 + 6, ly + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return annotated, detections, round(elapsed_ms, 2)


def decode_uploaded_image(file_storage) -> np.ndarray | None:
    raw = np.frombuffer(file_storage.read(), np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


@app.route("/")
def index():
    return render_template("index.html", model_info=get_v8_info(), default_conf=get_default_conf())


@app.route("/detect/image", methods=["GET", "POST"])
def detect_image():
    conf = float(request.form.get("conf", get_default_conf()))
    if request.method == "GET":
        return render_template("detect.html", mode="image", page_title="Image Detection", conf=conf, result=None, error=None)

    file = request.files.get("file")
    if not file or not file.filename:
        return render_template("detect.html", mode="image", page_title="Image Detection", conf=conf, result=None, error="Please upload an image file.")

    frame = decode_uploaded_image(file)
    if frame is None:
        return render_template("detect.html", mode="image", page_title="Image Detection", conf=conf, result=None, error="Could not decode uploaded image.")

    annotated, detections, infer_ms = run_inference_on_frame("yolov8n", frame, conf=conf)
    out_name = f"img_{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(str(OUTPUT_DIR / out_name), annotated)

    return render_template(
        "detect.html",
        mode="image",
        page_title="Image Detection",
        conf=conf,
        error=None,
        result={
            "image_url": url_for("static", filename=f"outputs/{out_name}"),
            "download_url": url_for("download_output", filename=out_name),
            "detections": detections,
            "inference_ms": infer_ms,
        },
    )


def create_video_writer(base_stem: str, fps: float, size: Tuple[int, int]) -> Tuple[cv2.VideoWriter, Path]:
    """Open a VideoWriter choosing the most browser-compatible codec available."""
    for ext, fourcc_str in [("webm", "VP80"), ("mp4", "avc1"), ("mp4", "mp4v")]:
        out_path = OUTPUT_DIR / f"{base_stem}.{ext}"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*fourcc_str), fps, size)
        if writer.isOpened():
            return writer, out_path
        writer.release()
    raise RuntimeError("Failed to initialize OpenCV VideoWriter for output video.")


@app.route("/detect/video", methods=["GET", "POST"])
def detect_video():
    conf = float(request.form.get("conf", get_default_conf()))
    if request.method == "GET":
        return render_template("detect.html", mode="video", page_title="Video Detection", conf=conf, result=None, error=None)

    file = request.files.get("file")
    if not file or not file.filename:
        return render_template("detect.html", mode="video", page_title="Video Detection", conf=conf, result=None, error="Please upload a video file.")

    suffix = Path(file.filename).suffix or ".mp4"
    in_path = OUTPUT_DIR / f"in_{uuid.uuid4().hex[:10]}{suffix}"
    file.save(str(in_path))

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        in_path.unlink(missing_ok=True)
        return render_template("detect.html", mode="video", page_title="Video Detection", conf=conf, result=None, error="Could not open uploaded video.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer, out_path = create_video_writer(f"vid_{uuid.uuid4().hex[:10]}", src_fps, (width, height))

    frames = 0
    total_det = 0
    t_total = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            annotated, dets, infer_ms = run_inference_on_frame("yolov8n", frame, conf=conf)
            frames += 1
            total_det += len(dets)
            t_total += infer_ms / 1000.0
            cv2.putText(annotated, f"YOLOv8n | {infer_ms:.1f}ms | Gates: {len(dets)}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 178, 190), 2)
            writer.write(annotated)
    finally:
        cap.release()
        writer.release()
        in_path.unlink(missing_ok=True)

    avg_fps = round(frames / max(t_total, 1e-4), 1)
    return render_template(
        "detect.html",
        mode="video",
        page_title="Video Detection",
        conf=conf,
        error=None,
        result={
            "video_url": url_for("static", filename=f"outputs/{out_path.name}"),
            "download_url": url_for("download_output", filename=out_path.name),
            "fps": avg_fps,
            "total_time_s": round(t_total, 2),
            "frames": frames,
            "total_detections": total_det,
        },
    )


@app.route("/webcam")
def webcam():
    return render_template("detect.html", mode="webcam", page_title="Live Webcam Feed", conf=get_default_conf(), result=None, error=None)


@app.route("/api/detect_frame", methods=["POST"])
def api_detect_frame():
    data = request.get_json(silent=True) or {}
    if "image" not in data:
        return jsonify({"error": "No image provided"}), 400
    b64_part = data["image"].split(",")[1] if "," in data["image"] else data["image"]
    raw = np.frombuffer(base64.b64decode(b64_part), np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid frame"}), 400
    conf = float(data.get("conf", get_default_conf()))
    annotated, dets, infer_ms = run_inference_on_frame("yolov8n", frame, conf=conf)
    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    encoded = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
    return jsonify({"annotated_image": encoded, "inference_ms": infer_ms, "count": len(dets)})


def generate_server_mjpeg(detect: bool, conf: float):
    cap = cv2.VideoCapture(0)
    prev_t = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            if not ok or frame is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "NO SERVER CAMERA DETECTED", (120, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 178, 190), 2)
                _, jpg = cv2.imencode(".jpg", blank)
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(0.5)
                continue

            if detect:
                out_frame, _, infer_ms = run_inference_on_frame("yolov8n", frame, conf=conf)
            else:
                out_frame, infer_ms = frame.copy(), 0.0
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-4)
            prev_t = now
            cv2.putText(out_frame, f"FPS: {fps:.1f} | {infer_ms:.1f}ms", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 178, 190), 2)
            _, jpg = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    detect = request.args.get("detect", "1") == "1"
    conf = float(request.args.get("conf", get_default_conf()))
    return Response(generate_server_mjpeg(detect, conf), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/compare", methods=["GET", "POST"])
def compare():
    conf = float(request.form.get("conf", get_default_conf()))
    if request.method == "GET":
        return render_template("compare.html", conf=conf, comparison=None, error=None)

    file = request.files.get("file")
    if not file or not file.filename:
        return render_template("compare.html", conf=conf, comparison=None, error="Please upload an image to compare.")

    frame = decode_uploaded_image(file)
    if frame is None:
        return render_template("compare.html", conf=conf, comparison=None, error="Failed to decode uploaded image.")

    uid = uuid.uuid4().hex[:10]
    ann_11, det_11, ms_11 = run_inference_on_frame("yolo11n", frame, conf=conf)
    ann_8, det_8, ms_8 = run_inference_on_frame("yolov8n", frame, conf=conf)

    name_11 = f"cmp11_{uid}.jpg"
    name_8 = f"cmp8_{uid}.jpg"
    cv2.imwrite(str(OUTPUT_DIR / name_11), ann_11)
    cv2.imwrite(str(OUTPUT_DIR / name_8), ann_8)

    avg_11 = round(float(np.mean([d["confidence"] for d in det_11]) * 100.0), 2) if det_11 else 0.0
    avg_8 = round(float(np.mean([d["confidence"] for d in det_8]) * 100.0), 2) if det_8 else 0.0

    faster = "YOLOv8n" if ms_8 < ms_11 else "YOLOv11n"
    confident = "YOLOv8n" if avg_8 > avg_11 else ("YOLOv11n" if avg_11 > avg_8 else "Tie")

    comparison = {
        "faster_model": f"{faster} ({min(ms_8, ms_11):.2f} ms)",
        "confident_model": f"{confident} ({max(avg_8, avg_11):.2f}%)" if confident != "Tie" else "Tie",
        "models": [
            {
                "name": "YOLOv11n (Baseline)",
                "image_url": url_for("static", filename=f"outputs/{name_11}"),
                "inference_ms": ms_11,
                "avg_conf_pct": avg_11,
                "detections": det_11,
                "is_winner": (faster == "YOLOv11n" or confident == "YOLOv11n"),
            },
            {
                "name": "YOLOv8n (Challenger)",
                "image_url": url_for("static", filename=f"outputs/{name_8}"),
                "inference_ms": ms_8,
                "avg_conf_pct": avg_8,
                "detections": det_8,
                "is_winner": (faster == "YOLOv8n" or confident == "YOLOv8n"),
            },
        ],
    }
    return render_template("compare.html", conf=conf, comparison=comparison, error=None)


@app.route("/metrics")
def metrics_dashboard():
    metrics = None
    test_rows = []
    val_rows = []
    if REPORTS_JSON.exists():
        metrics = json.loads(REPORTS_JSON.read_text(encoding="utf-8"))
        m11 = metrics["models"]["YOLOv11n"]
        m8 = metrics["models"]["YOLOv8n"]

        def make_rows(split: str):
            s11, s8 = m11[split], m8[split]
            r11, r8 = m11["runtime"], m8["runtime"]
            items = [
                ("Precision", s11["precision"], s8["precision"], "%", True),
                ("Recall", s11["recall"], s8["recall"], "%", True),
                ("F1-score", s11["f1_score"], s8["f1_score"], "%", True),
                ("Macro-F1", s11["macro_f1"], s8["macro_f1"], "%", True),
                ("mAP@50", s11["map50"], s8["map50"], "%", True),
                ("mAP@50-95", s11["map50_95"], s8["map50_95"], "%", True),
                ("Green Gate AP@50", s11["per_class_ap50"]["green gate"], s8["per_class_ap50"]["green gate"], "%", True),
                ("Red Gate AP@50", s11["per_class_ap50"]["red gate"], s8["per_class_ap50"]["red gate"], "%", True),
                ("Inference (ms)", r11["inference_ms_mean"], r8["inference_ms_mean"], " ms", False),
                ("FPS", r11["fps"], r8["fps"], "", True),
                ("Model size (MB)", r11["model_size_mb"], r8["model_size_mb"], " MB", False),
                ("Params (M)", r11["params_millions"], r8["params_millions"], "M", False),
            ]
            out = []
            for label, a, b, unit, hi in items:
                if abs(a - b) < 1e-6:
                    w = "Tie"
                elif (b > a and hi) or (b < a and not hi):
                    w = "YOLOv8n"
                else:
                    w = "YOLOv11n"
                out.append({"metric": label, "v11": f"{a}{unit}", "v8": f"{b}{unit}", "winner": w})
            return out

        test_rows = make_rows("test")
        val_rows = make_rows("val")

    plot_titles = {
        "model_comparison_chart.png": "Side-by-Side Model Comparison",
        "yolov8n_loss_curves.png": "YOLOv8n Training vs Validation Loss Curves",
        "yolov8n_pr_curve.png": "YOLOv8n Precision-Recall Curve",
        "yolov8n_f1_curve.png": "YOLOv8n F1 Confidence Curve",
        "yolov8n_confusion_matrix.png": "YOLOv8n Validation Confusion Matrix",
        "yolov8n_test_confusion_matrix.png": "YOLOv8n Test Confusion Matrix",
        "yolov8n_val_examples.png": "YOLOv8n Validation Examples (TP / FP / FN)",
        "yolov8n_test_examples.png": "YOLOv8n Test Examples (TP / FP / FN)",
    }
    plots = []
    for fname, title in plot_titles.items():
        if (PLOTS_DIR / fname).exists():
            plots.append({"title": title, "url": url_for("static", filename=f"plots/{fname}")})

    return render_template("metrics.html", metrics=metrics, test_rows=test_rows, val_rows=val_rows, plots=plots)


@app.route("/download/<path:filename>")
def download_output(filename: str):
    return send_from_directory(str(OUTPUT_DIR), filename, as_attachment=True)


if __name__ == "__main__":
    print("=" * 60)
    print("TRITON AUV - YOLOv8n Gate Detection Test App")
    print("Open in Browser: http://localhost:5001")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
