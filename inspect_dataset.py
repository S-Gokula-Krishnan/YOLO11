import os
import yaml
import glob

def inspect_dataset(dataset_dir):
    print("=" * 50)
    print("DATASET SANITY CHECK")
    print("=" * 50)
    
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        print(f"ERROR: data.yaml not found at {yaml_path}")
        return False
        
    with open(yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
        
    print(f"data.yaml content:\n{yaml.dump(data_yaml, default_flow_style=False)}")
    
    nc = data_yaml.get("nc", 0)
    names = data_yaml.get("names", [])
    print(f"Number of classes (nc): {nc}")
    print(f"Class names: {names}")
    
    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(dataset_dir, split, "images")
        if os.path.exists(split_dir):
            images = glob.glob(os.path.join(split_dir, "*.*"))
            print(f"Found {len(images)} images in '{split}' split.")
        else:
            print(f"Note: '{split}' directory not present or using relative path.")
            
    print("Dataset sanity check passed!")
    return True

if __name__ == "__main__":
    # Check current directory or downloaded folder
    dataset_candidates = [d for d in os.listdir(".") if os.path.isdir(d) and os.path.exists(os.path.join(d, "data.yaml"))]
    if dataset_candidates:
        inspect_dataset(dataset_candidates[0])
    else:
        print("No dataset folder with data.yaml found in current working directory.")
