"""Verify the archived LeRobot files and compare policy inputs with demonstrations."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "artifacts"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_version(version, records):
    for kind, record in records.items():
        for name, expected in record["files"].items():
            if name == "model.safetensors" or name.startswith("videos/"):
                continue  # Full weights and camera streams are hosted on the Hub.
            path = ROOT / version / kind / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")

    base = ROOT / version
    info = read_json(base / "dataset/meta/info.json")
    policy = read_json(base / "model/config.json")
    train = read_json(base / "model/train_config.json")
    if train["dataset"]["repo_id"] != records["dataset"]["id"]:
        raise ValueError(f"{version}: training dataset mismatch")
    for key, feature in (policy["input_features"] | policy["output_features"]).items():
        shape = info["features"][key]["shape"]
        if feature["type"] == "VISUAL":
            height, width, channels = shape
            shape = [channels, height, width]
        if feature["shape"] != shape:
            raise ValueError(f"{version}: shape mismatch for {key}")
    print(f"{version}: {info['total_episodes']} episodes, {info['total_frames']} frames, "
          f"{info['fps']} FPS | {records['dataset']['id']} -> {records['model']['id']}")


if __name__ == "__main__":
    for version, records in read_json(ROOT / "manifest.json").items():
        check_version(version, records)
