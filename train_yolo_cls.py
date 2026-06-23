import os
import shutil
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.split import split_classify_dataset

DATASET_SRC = "dataset/brahmi_dataset_dev_cleaned"
FINAL_WEIGHTS_PATH = "models/yolo_brahmi_cls_best.pt"

def main():
    source_path = Path(DATASET_SRC)
    if not source_path.exists():
        raise FileNotFoundError(f"Directory '{DATASET_SRC}' not found! Place your dataset there.")

    print(f"Step 1: Splitting '{DATASET_SRC}' into 80% train and 20% val...")
    split_dir = split_classify_dataset(source_path, train_ratio=0.8)
    print(f"✅ Split dataset created at: {split_dir}")

    print("\nStep 2: Training YOLOv8 Classification Model...")
    model = YOLO("yolov8n-cls.pt")

    results = model.train(
        data=str(split_dir),
        epochs=15,
        imgsz=224,
        batch=16,
        project="models",
        name="yolo_cls_run",
        exist_ok=True
    )

    best_weights = Path("models/yolo_cls_run/weights/best.pt")
    if best_weights.exists():
        os.makedirs("models", exist_ok=True)
        shutil.copy(best_weights, FINAL_WEIGHTS_PATH)
        print(f"\n✅ Training complete! Saved model to: {FINAL_WEIGHTS_PATH}")

if __name__ == "__main__":
    main()