import os
import shutil
import torch
from pathlib import Path
from torchvision.datasets import ImageFolder
from transformers import (
    ViTForImageClassification,
    ViTImageProcessor,
    TrainingArguments,
    Trainer
)

DATASET_DIR = "dataset/brahmi_dataset_dev_cleaned"
MODEL_SAVE_DIR = "models/vit_brahmi_classifier"
MODEL_NAME = "google/vit-base-patch16-224"

def transform_images(examples, processor):
    """Applies ViT ImageProcessor to dataset images."""
    images = [img.convert("RGB") for img in examples]
    return processor(images, return_tensors="pt")

def train():
    source_path = Path(DATASET_DIR)
    if not source_path.exists():
        source_path = Path("brahmi_dataset_dev_cleaned")
        if not source_path.exists():
            raise FileNotFoundError(f"Dataset directory not found at '{DATASET_DIR}'.")

    print(f"Loading dataset from: {source_path}")

    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    raw_dataset = ImageFolder(root=str(source_path))

    classes = raw_dataset.classes
    id2label = {i: c for i, c in enumerate(classes)}
    label2id = {c: i for i, c in enumerate(classes)}
    num_labels = len(classes)

    print(f"Detected {num_labels} character classes.")

    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    class BrahmiDataset(torch.utils.data.Dataset):
        def __init__(self, dataset, processor):
            self.dataset = dataset
            self.processor = processor

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            img, label = self.dataset[idx]
            inputs = self.processor(img.convert("RGB"), return_tensors="pt")
            inputs = {k: v.squeeze(0) for k, v in inputs.items()}
            inputs["labels"] = torch.tensor(label, dtype=torch.long)
            return inputs

    full_dataset = BrahmiDataset(raw_dataset, processor)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    training_args = TrainingArguments(
        output_dir="./models/vit_checkpoints",
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=5,
        logging_steps=10,
        load_best_model_at_end=True,
        save_total_limit=1,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=processor,
    )

    print("🚀 Starting ViT Training...")
    trainer.train()

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    model.save_pretrained(MODEL_SAVE_DIR)
    processor.save_pretrained(MODEL_SAVE_DIR)
    print(f"✅ ViT Classifier saved to: {MODEL_SAVE_DIR}")

if __name__ == "__main__":
    train()