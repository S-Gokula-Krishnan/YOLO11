import os
import glob
from ultralytics import YOLO

def main():
    print("=" * 50)
    print("YOLOv11 VALIDATION, EXPORT & INFERENCE SANITY CHECK")
    print("=" * 50)
    
    # Locate weights file
    weights_path = os.path.join("runs", "detect", "gate_detection", "yolo11n_gates", "weights", "best.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join("gate_detection", "yolo11n_gates", "weights", "best.pt")
        
    print(f"Loading trained weights from: {weights_path}")
    model = YOLO(weights_path)
    
    # Locate data.yaml
    dataset_candidates = [d for d in os.listdir(".") if os.path.isdir(d) and os.path.exists(os.path.join(d, "data.yaml"))]
    data_yaml = os.path.abspath(os.path.join(dataset_candidates[0], "data.yaml")) if dataset_candidates else None
    
    # 1. Validation
    print("\n--- Running Validation ---")
    metrics = model.val(data=data_yaml)
    map50 = getattr(metrics.box, "map50", None)
    map50_95 = getattr(metrics.box, "map", None)
    print(f"Validation Results:")
    print(f"mAP@0.5      : {map50}")
    print(f"mAP@0.5:0.95 : {map50_95}")
    
    # 2. Export
    print("\n--- Exporting Model for Jetson Deployment ---")
    try:
        print("Exporting TensorRT FP16 (.engine)...")
        exported_path = model.export(format="engine", device=0, half=True)
        print(f"TensorRT Engine exported successfully to: {exported_path}")
    except Exception as e:
        print(f"TensorRT export note/warning: {e}")
        print("Exporting ONNX format as backup...")
        exported_path = model.export(format="onnx", half=True)
        print(f"ONNX exported successfully to: {exported_path}")

    # 3. Inference sanity check
    print("\n--- Running Inference Sanity Check ---")
    test_images = glob.glob(os.path.join("*", "test", "images", "*.*")) or glob.glob(os.path.join("*", "valid", "images", "*.*"))
    if test_images:
        sample_img = test_images[0]
        print(f"Running inference on sample image: {sample_img}")
        results = model(sample_img)
        res_save_path = os.path.join("gate_detection", "yolo11n_gates", "sample_inference_result.jpg")
        results[0].save(filename=res_save_path)
        print(f"Inference result saved to: {res_save_path}")
        print(f"Detections found: {len(results[0].boxes)}")
    else:
        print("No test/valid images found for sample inference.")

if __name__ == "__main__":
    main()
