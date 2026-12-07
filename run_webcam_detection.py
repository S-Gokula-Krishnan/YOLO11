import os
import sys
import time
import cv2
import torch
import numpy as np
from ultralytics import YOLO

def main():
    print("=" * 60, flush=True)
    print("🚀 LAUNCHING YOLOV11 LIVE WEBCAM GATE DETECTION", flush=True)
    print("=" * 60, flush=True)

    # 1. Determine Model Weights Path
    weights_path = os.path.join("runs", "detect", "gate_detection", "yolo11n_gates", "weights", "best.pt")
    if not os.path.exists(weights_path):
        print(f"⚠️ Custom weights not found at: {weights_path}", flush=True)
        print("💡 Falling back to pre-trained model: yolo11n.pt", flush=True)
        weights_path = "yolo11n.pt"

    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"📦 Loading Model: {weights_path}", flush=True)
    print(f"⚡ Device: {device} ({torch.cuda.get_device_name(0) if device == 0 else 'CPU'})", flush=True)

    model = YOLO(weights_path)

    # 2. Warm up model for CUDA
    if device == 0:
        print("🔥 Performing GPU model warmup...")
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        model.predict(source=dummy_img, device=device, verbose=False)
        print("⚡ Warmup complete!")

    # 3. Find and open Laptop Webcam
    cap = None
    selected_idx = 0
    for idx in [0, 1, 2]:
        for api in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            temp_cap = cv2.VideoCapture(idx, api)
            if temp_cap.isOpened():
                ret, frame = temp_cap.read()
                if ret and frame is not None:
                    cap = temp_cap
                    selected_idx = idx
                    print(f"✅ Laptop Webcam connected successfully on Camera Index {idx}!")
                    break
                else:
                    temp_cap.release()
        if cap is not None and cap.isOpened():
            break

    if cap is None or not cap.isOpened():
        print("❌ ERROR: Could not open laptop webcam.")
        print("Please check if another application is using your camera.")
        sys.exit(1)

    # Set camera resolution to 1280x720 for crisp preview
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "YOLOv11 Live Gate Detection - Laptop Webcam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    # Detection Threshold Defaults
    conf_thresh = 0.25
    iou_thresh = 0.45

    # Color Palette (BGR)
    class_colors = {
        "green gate": (80, 220, 100),   # Vibrant Emerald Green
        "red gate": (60, 70, 240)       # Crimson Red
    }

    prev_time = time.time()
    print("\n🎥 Webcam feed active. Press 'Q' or 'ESC' on the video window to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("⚠️ Failed to capture frame from webcam.")
            break

        start_infer = time.time()

        # Run YOLOv11 Inference
        results = model.predict(
            source=frame,
            conf=conf_thresh,
            iou=iou_thresh,
            device=device,
            verbose=False
        )

        infer_time_ms = (time.time() - start_infer) * 1000.0

        # Calculate FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 0.001)
        prev_time = curr_time

        annotated = frame.copy()
        result = results[0]
        boxes = result.boxes

        counts = {"green gate": 0, "red gate": 0, "total": len(boxes)}

        # Draw Bounding Boxes and Labels
        if len(boxes) > 0:
            names = result.names
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = names.get(cls_id, f"class_{cls_id}").lower()
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                if cls_name in counts:
                    counts[cls_name] += 1
                else:
                    counts[cls_name] = counts.get(cls_name, 0) + 1

                color = class_colors.get(cls_name, (255, 200, 0))
                x1, y1, x2, y2 = xyxy

                # Draw Thick Rounded Bounding Box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

                # Label Text
                label_text = f"{cls_name.upper()} {conf * 100:.1f}%"
                (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                lbl_y1 = max(y1 - th - 10, 0)

                cv2.rectangle(annotated, (x1, lbl_y1), (x1 + tw + 14, lbl_y1 + th + 10), color, -1)
                cv2.putText(annotated, label_text, (x1 + 7, lbl_y1 + th + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Draw Top HUD Status Banner
        h, w, _ = annotated.shape
        cv2.rectangle(annotated, (0, 0), (w, 45), (15, 20, 25), -1)

        banner_text = (
            f"FPS: {fps:.1f} | Latency: {infer_time_ms:.1f}ms | "
            f"Green Gates: {counts.get('green gate', 0)} | "
            f"Red Gates: {counts.get('red gate', 0)} | "
            f"Total: {counts['total']} | Conf: {int(conf_thresh*100)}%"
        )

        cv2.putText(annotated, banner_text, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        # Show frame in Desktop GUI Window
        cv2.imshow(window_name, annotated)

        # Handle Keyboard Inputs
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or ESC key
            print("🛑 Quitting live webcam detection...")
            break
        elif key == ord('c'):  # Toggle confidence threshold
            conf_thresh = 0.40 if conf_thresh == 0.25 else 0.25
            print(f"⚙️ Confidence threshold set to: {conf_thresh}")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("✨ Webcam closed successfully.")

if __name__ == "__main__":
    main()
