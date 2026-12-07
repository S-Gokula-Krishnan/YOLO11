import torch
import ultralytics
import sys

def main():
    print("=" * 50)
    print("ENVIRONMENT CHECK")
    print("=" * 50)
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"Ultralytics Version: {ultralytics.__version__}")
    print(f"PyTorch Version: {torch.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        print(f"Device Count: {device_count}")
        print(f"Device Name (0): {device_name}")
        print("Status: CUDA GPU ready for YOLOv11 training!")
    else:
        print("WARNING: CUDA is not available! Reinstall PyTorch with CUDA support:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)

if __name__ == "__main__":
    main()
