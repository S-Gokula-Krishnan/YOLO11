import os
import sys
from ultralytics import YOLO

def main():
    print("=" * 50)
    print("YOLOv11 TRAINING")
    print("=" * 50)
    
    # Locate data.yaml
    dataset_candidates = [d for d in os.listdir(".") if os.path.isdir(d) and os.path.exists(os.path.join(d, "data.yaml"))]
    if not dataset_candidates:
        print("ERROR: Could not find dataset directory with data.yaml")
        sys.exit(1)
        
    dataset_loc = os.path.abspath(dataset_candidates[0])
    data_yaml_path = os.path.join(dataset_loc, "data.yaml")
    print(f"Using dataset data.yaml at: {data_yaml_path}")
    
    # Check if last.pt exists to resume training
    last_weights = os.path.join("runs", "detect", "gate_detection", "yolo11n_gates", "weights", "last.pt")
    if os.path.exists(last_weights):
        print(f"Resuming training from existing checkpoint: {last_weights}")
        model = YOLO(last_weights)
        resume_flag = True
    else:
        model = YOLO("yolo11n.pt")
        print("Loaded pre-trained yolo11n.pt weights.")
        resume_flag = False
    
    # Train with workers=2 to avoid Windows DataLoader RAM exhaustion
    print("Starting YOLOv11 model training on NVIDIA GeForce RTX 4050...")
    results = model.train(
        data=data_yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        patience=20,
        workers=2,
        project="gate_detection",
        name="yolo11n_gates",
        exist_ok=True,
        resume=resume_flag
    )
    
    print("Training finished!")
    print(f"Results saved in project directory: {results.save_dir}")
    return results

if __name__ == "__main__":
    main()
