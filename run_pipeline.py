import os
import sys

def run_step(step_num, step_title, script_name):
    print(f"\n{'=' * 60}")
    print(f"STEP {step_num}: {step_title}")
    print(f"{'=' * 60}")
    res = os.system(f"{sys.executable} {script_name}")
    if res != 0:
        print(f"ERROR: Step {step_num} ({script_name}) failed with exit code {res}.")
        return False
    return True

def main():
    print("🚀 STARTING YOLOV11 GATE DETECTION PIPELINE")
    
    # Step 1: Environment Check
    if not run_step(1, "Environment Setup & CUDA Check", "check_env.py"):
        sys.exit(1)
        
    # Step 2: Download Dataset
    if not run_step(2, "Roboflow Dataset Download", "download_dataset.py"):
        sys.exit(1)
        
    # Step 3: Sanity Check Dataset
    if not run_step(3, "Dataset Sanity Check", "inspect_dataset.py"):
        sys.exit(1)
        
    # Step 4: Model Training
    if not run_step(4, "YOLOv11 Training on RTX 4050", "train.py"):
        sys.exit(1)
        
    # Step 5-7: Validation, Export & Inference
    if not run_step(5, "Validation, Export & Inference Sanity Check", "val_and_export.py"):
        sys.exit(1)
        
    print("\n🎉 ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
