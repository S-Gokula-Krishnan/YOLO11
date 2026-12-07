import os
import cv2
import time
import base64
import numpy as np
import torch
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# Model Initialization
WEIGHTS_PATH = os.path.join("runs", "detect", "gate_detection", "yolo11n_gates", "weights", "best.pt")
if not os.path.exists(WEIGHTS_PATH):
    WEIGHTS_PATH = "yolo11n.pt"

DEVICE = 0 if torch.cuda.is_available() else 'cpu'
print(f"Loading YOLOv11 model from: {WEIGHTS_PATH} on device: {DEVICE}")
model = YOLO(WEIGHTS_PATH)

# Warmup model for hot local inference
if torch.cuda.is_available():
    print(f"🔥 GPU Detected ({torch.cuda.get_device_name(0)}). Performing GPU model warm-up...")
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    model.predict(source=dummy_img, device=DEVICE, verbose=False)
    print("⚡ YOLOv11 Model Warmup Complete - Ready for Low-Latency Inference!")

# Global Runtime Settings
app_config = {
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "camera_index": 0,
    "current_fps": 0.0,
    "inference_time_ms": 0.0,
    "detection_counts": {"green gate": 0, "red gate": 0, "total": 0}
}

# Color palette for classes (BGR format for OpenCV)
CLASS_COLORS = {
    "green gate": (80, 220, 100),   # Vibrant Emerald Green
    "red gate": (60, 70, 240)       # Bright Crimson Red
}

import threading
model_lock = threading.Lock()

def annotate_frame(frame, conf_thresh, iou_thresh):
    """Run YOLOv11 inference and draw annotated bounding boxes with confidence scores."""
    start_time = time.time()
    
    with model_lock:
        results = model.predict(
            source=frame,
            conf=conf_thresh,
            iou=iou_thresh,
            device=DEVICE,
            verbose=False
        )
    
    elapsed = (time.time() - start_time) * 1000.0  # ms
    app_config["inference_time_ms"] = round(elapsed, 1)
    
    result = results[0]
    boxes = result.boxes
    
    counts = {"green gate": 0, "red gate": 0, "total": len(boxes)}
    
    annotated = frame.copy()
    
    if len(boxes) > 0:
        names = result.names
        for box in boxes:
            cls_id = int(box.cls[0].item())
            cls_name = names.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            
            if cls_name in counts:
                counts[cls_name] += 1
                
            color = CLASS_COLORS.get(cls_name, (255, 200, 0))
            x1, y1, x2, y2 = xyxy
            
            # Draw Bounding Box (thick rounded edges)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Label & Confidence String
            label_text = f"{cls_name.upper()} {conf * 100:.1f}%"
            
            # Label Background Box
            (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            lbl_y1 = max(y1 - text_h - 10, 0)
            cv2.rectangle(annotated, (x1, lbl_y1), (x1 + text_w + 14, lbl_y1 + text_h + 10), color, -1)
            
            # Text (White or Black depending on brightness)
            text_color = (255, 255, 255)
            cv2.putText(annotated, label_text, (x1 + 7, lbl_y1 + text_h + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, text_color, 2, cv2.LINE_AA)
            
    app_config["detection_counts"] = counts
    return annotated, counts

def generate_mjpeg_stream():
    """Generates MJPEG video stream from server webcam with auto-reconnect."""
    camera = None
    prev_time = time.time()
    
    while True:
        if camera is None or not camera.isOpened():
            for idx in [app_config["camera_index"], 0, 1, 2]:
                for api in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                    cam = cv2.VideoCapture(idx, api)
                    if cam.isOpened():
                        ret, test_frame = cam.read()
                        if ret and test_frame is not None:
                            camera = cam
                            app_config["camera_index"] = idx
                            print(f"✅ Successfully opened camera index {idx} with backend {api}")
                            break
                        else:
                            cam.release()
                if camera and camera.isOpened():
                    break
                    
        success = False
        if camera and camera.isOpened():
            success, frame = camera.read()
            
        if not success:
            if camera is not None:
                camera.release()
                camera = None
            # Fallback black frame with helpful camera guidance
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "WEBCAM IN USE OR NOT DETECTED", (80, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)
            cv2.putText(blank, "Click 'Browser Webcam' tab above to use WebCam directly!", (40, 270),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            ret, jpeg = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.5)
            continue
            
        # Calculate FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 0.001)
        prev_time = curr_time
        app_config["current_fps"] = round(fps, 1)
        
        # Annotate
        annotated_frame, _ = annotate_frame(
            frame,
            app_config["conf_threshold"],
            app_config["iou_threshold"]
        )
        
        # Add FPS Telemetry Watermark on Stream
        telemetry_str = f"FPS: {app_config['current_fps']} | GPU Latency: {app_config['inference_time_ms']}ms"
        cv2.putText(annotated_frame, telemetry_str, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        
        ret, jpeg = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/detect_frame', methods=['POST'])
def detect_frame():
    """Endpoint to process client-uploaded frames or browser webcam frames."""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
            
        img_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode image'}), 400
            
        conf = data.get('conf', app_config['conf_threshold'])
        iou = data.get('iou', app_config['iou_threshold'])
        
        annotated, counts = annotate_frame(frame, conf, iou)
        
        _, buffer = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'annotated_image': annotated_b64,
            'counts': counts,
            'inference_time_ms': app_config['inference_time_ms']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/settings', methods=['GET', 'POST'])
def settings():
    if request.method == 'POST':
        data = request.get_json()
        if 'conf' in data:
            app_config['conf_threshold'] = float(data['conf'])
        if 'iou' in data:
            app_config['iou_threshold'] = float(data['iou'])
        if 'camera_index' in data:
            app_config['camera_index'] = int(data['camera_index'])
            
    return jsonify({
        'conf_threshold': app_config['conf_threshold'],
        'iou_threshold': app_config['iou_threshold'],
        'camera_index': app_config['camera_index'],
        'current_fps': app_config['current_fps'],
        'inference_time_ms': app_config['inference_time_ms'],
        'detection_counts': app_config['detection_counts']
    })

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 STARTING YOLOV11 GATE DETECTION LIVE WEBCAM SERVER")
    print("   Open in Browser: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
