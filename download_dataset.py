import os
from roboflow import Roboflow

def main():
    print("=" * 50)
    print("ROBOFLOW DATASET DOWNLOAD")
    print("=" * 50)
    
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY environment variable is not set. "
            "Set it in your environment or .env file before running this script."
        )
    workspace_name = "kpks-workspace"
    project_name = "gate_combined-qwsfz"
    version_num = 1
    
    print(f"Connecting to Roboflow workspace '{workspace_name}', project '{project_name}' (v{version_num})...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace_name).project(project_name)
    version = project.version(version_num)
    
    print("Downloading dataset in YOLOv11 format...")
    dataset = version.download("yolov11")
    print(f"Dataset successfully downloaded to: {dataset.location}")
    return dataset.location

if __name__ == "__main__":
    main()
