"""Generates the YOLO data.yaml config for a single-class ('trash') dataset."""

import yaml
import os
import argparse


def create_yaml(dataset_path: str):
    yaml_output = os.path.join(dataset_path, "data.yaml")
    yaml_data = {
        "path": dataset_path.replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 1,
        "names": ["trash"],
    }
    with open(yaml_output, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
    print(f"YAML file created at: {yaml_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", default="dataset/AllTrash",
                         help="Path to the YOLO-format dataset root")
    args = parser.parse_args()
    create_yaml(args.dataset_path)
