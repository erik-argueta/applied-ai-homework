"""Run YOLO on the objects image and report labels and box coordinates."""

from pathlib import Path
from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
IMAGE_PATH = REPO_ROOT / "hw5" / "vision_cpsc254" / "datasets" / "objects" / "objects.jpg"
MODEL_PATH = SCRIPT_DIR / "yolo26n.pt"


GROUND_TRUTH_LABELS = ["cat", "person", "dog"]


def main():
    model = YOLO(str(MODEL_PATH))
    results = model.predict(source=str(IMAGE_PATH), save=True)

    print(f"Ground-truth object names: {GROUND_TRUTH_LABELS}")
    predicted_names = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            class_id = int(box.cls.item())
            name = result.names[class_id]
            predicted_names.append(name)
            coordinates = [round(float(value), 2) for value in box.xyxy[0].tolist()]
            print(f"Predicted box: name={name!r}, xyxy={coordinates}")

    print(f"Predicted object names: {predicted_names}")


if __name__ == "__main__":
    main()
