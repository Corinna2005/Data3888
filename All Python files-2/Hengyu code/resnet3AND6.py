import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# =========================
# 1. Basic settings
# =========================

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "resnet18_3class_224_final_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
PATIENCE = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

GROUP_NAMES = [
    "Early Tumour",
    "Invasive Tumour",
    "Immune",
]

FOLDER_TO_GROUP = {
    "DCIS_1": "Early Tumour",
    "DCIS_2": "Early Tumour",
    "Invasive_Tumor": "Invasive Tumour",
    "CD8+_T_Cells": "Immune",
    "Macrophages_1": "Immune",
    "Macrophages_2": "Immune",
}

EXPECTED_FOLDER_COUNTS = {
    "DCIS_1": 12925,
    "DCIS_2": 11719,
    "Invasive_Tumor": 34398,
    "CD8+_T_Cells": 6941,
    "Macrophages_1": 11181,
    "Macrophages_2": 1624,
}

EXPECTED_SPLIT_COUNTS = {
    "DCIS_1": {"train": 9047, "val": 1938, "test": 1940},
    "DCIS_2": {"train": 8203, "val": 1757, "test": 1759},
    "Invasive_Tumor": {"train": 24078, "val": 5159, "test": 5161},
    "CD8+_T_Cells": {"train": 4858, "val": 1041, "test": 1042},
    "Macrophages_1": {"train": 7826, "val": 1677, "test": 1678},
    "Macrophages_2": {"train": 1136, "val": 243, "test": 245},
}

GROUP_TO_ID = {name: idx for idx, name in enumerate(GROUP_NAMES)}
NUM_CLASSES = len(GROUP_NAMES)

BEST_MODEL_PATH = OUT_DIR / "resnet18_3class_224_best_state_dict.pt"
METADATA_PATH = OUT_DIR / "resnet18_3class_224_metadata.json"
SPLIT_CSV_PATH = OUT_DIR / "resnet18_3class_224_split_manifest.csv"


# =========================
# 2. Reproducibility and device
# =========================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 90)
print("ResNet18 3-class histopathology classifier")
print("=" * 90)
print("Base folder:", BASE_DIR)
print("Output folder:", OUT_DIR)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Seed:", SEED)
print("Image size:", f"{IMG_SIZE}x{IMG_SIZE} RGB")
print("Batch size:", BATCH_SIZE)
print("Max epochs:", EPOCHS)
print("Early stopping patience:", PATIENCE)
print()
print("Task: 3-class classification only")
print("Output size:", NUM_CLASSES)
print("Output classes:", GROUP_NAMES)
print("Total loss = 3-class CrossEntropyLoss only")
print("This is NOT a 3-class + 6-class multitask model")
print("=" * 90)


# =========================
# 3. Check folders
# =========================

for folder_name in FOLDER_TO_GROUP.keys():
    folder_path = BASE_DIR / folder_name
    if not folder_path.exists():
        raise FileNotFoundError(
            f"Missing folder: {folder_path}\n"
            f"Please check the folder name. The CD8 folder must be named exactly: CD8+_T_Cells"
        )

ignored_folder = BASE_DIR / "dcis2_vs_rest_outputs"
if ignored_folder.exists():
    print("Ignored folder found:", ignored_folder.name)

print("\nFolder to 3-class mapping:")
for folder_name, group_name in FOLDER_TO_GROUP.items():
    print(f"{folder_name:<20} -> {group_name}")


# =========================
# 4. Collect image paths
# =========================

records = []

for folder_name, group_name in FOLDER_TO_GROUP.items():
    folder_path = BASE_DIR / folder_name
    group_id = GROUP_TO_ID[group_name]

    image_paths = [
        p for p in folder_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(image_paths) == 0:
        raise ValueError(f"No images found in folder: {folder_path}")

    for image_path in image_paths:
        records.append(
            {
                "path": str(image_path),
                "folder": folder_name,
                "group": group_name,
                "label": group_id,
            }
        )

df = pd.DataFrame(records)

print("\nTotal images:", len(df))

print("\nImages by original folder:")
folder_counts = df["folder"].value_counts().sort_index()
print(folder_counts)

print("\nChecking expected image counts:")
for folder_name, expected_count in EXPECTED_FOLDER_COUNTS.items():
    actual_count = int(folder_counts.get(folder_name, 0))
    status = "OK" if actual_count == expected_count else "CHECK"
    print(f"{folder_name:<20} actual={actual_count:<8} expected={expected_count:<8} {status}")

print("\nImages by 3-class group:")
group_counts = df["group"].value_counts().reindex(GROUP_NAMES)
print(group_counts)

print("\nExpected 3-class group totals:")
expected_early = EXPECTED_FOLDER_COUNTS["DCIS_1"] + EXPECTED_FOLDER_COUNTS["DCIS_2"]
expected_invasive = EXPECTED_FOLDER_COUNTS["Invasive_Tumor"]
expected_immune = (
    EXPECTED_FOLDER_COUNTS["CD8+_T_Cells"]
    + EXPECTED_FOLDER_COUNTS["Macrophages_1"]
    + EXPECTED_FOLDER_COUNTS["Macrophages_2"]
)

print("Early Tumour    =", expected_early)
print("Invasive Tumour =", expected_invasive)
print("Immune          =", expected_immune)


# =========================
# 5. Split by original 6 folders, then map to 3 classes
# =========================

split_parts = []

rng = np.random.RandomState(SEED)

for folder_name in FOLDER_TO_GROUP.keys():
    folder_df = df[df["folder"] == folder_name].copy().reset_index(drop=True)

    indices = np.arange(len(folder_df))
    rng.shuffle(indices)

    n_total = len(indices)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    folder_train_df = folder_df.iloc[train_idx].copy()
    folder_val_df = folder_df.iloc[val_idx].copy()
    folder_test_df = folder_df.iloc[test_idx].copy()

    folder_train_df["split"] = "train"
    folder_val_df["split"] = "val"
    folder_test_df["split"] = "test"

    split_parts.append(folder_train_df)
    split_parts.append(folder_val_df)
    split_parts.append(folder_test_df)

split_df = pd.concat(split_parts, ignore_index=True)

train_df = split_df[split_df["split"] == "train"].copy().reset_index(drop=True)
val_df = split_df[split_df["split"] == "val"].copy().reset_index(drop=True)
test_df = split_df[split_df["split"] == "test"].copy().reset_index(drop=True)

split_df.to_csv(SPLIT_CSV_PATH, index=False)

print("\nSplit summary by original 6 folders:")
summary_folder = split_df.groupby(["folder", "split"]).size().unstack(fill_value=0)
summary_folder = summary_folder.reindex(
    index=list(FOLDER_TO_GROUP.keys()),
    columns=["train", "val", "test"],
)
print(summary_folder)

print("\nExpected split counts based on teammate screenshot:")
expected_split_counts = pd.DataFrame(EXPECTED_SPLIT_COUNTS).T
expected_split_counts = expected_split_counts.reindex(index=list(FOLDER_TO_GROUP.keys()))
print(expected_split_counts)

print("\nCheck whether actual split counts match expected screenshot counts:")
check_table = summary_folder.copy()
for col in ["train", "val", "test"]:
    check_table[col + "_expected"] = expected_split_counts[col]
    check_table[col + "_match"] = check_table[col] == expected_split_counts[col]
print(check_table)

print("\nSplit summary by 3-class group:")
summary_group = split_df.groupby(["split", "group"]).size().unstack(fill_value=0)
summary_group = summary_group.reindex(
    index=["train", "val", "test"],
    columns=GROUP_NAMES,
)
print(summary_group)

print("\nSplit manifest saved to:", SPLIT_CSV_PATH)


# =========================
# 6. Dataset and transforms
# =========================

train_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.03,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class HistologyDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = row["path"]
        label = int(row["label"])

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


train_dataset = HistologyDataset(train_df, transform=train_transform)
val_dataset = HistologyDataset(val_df, transform=eval_transform)
test_dataset = HistologyDataset(test_df, transform=eval_transform)


# =========================
# 7. Weighted sampler for train only
# =========================

train_labels = train_df["label"].values
class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

class_weights = 1.0 / np.maximum(class_counts, 1)
sample_weights = class_weights[train_labels]

sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True,
)

print("\nTraining class counts:")
for idx, class_name in enumerate(GROUP_NAMES):
    print(f"{class_name:<18}: {class_counts[idx]}")

print("\nWeightedRandomSampler is used for train set only.")
print("Validation and test keep natural distribution.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)


# =========================
# 8. Build ResNet18 model
# =========================

def build_resnet18_model(num_classes):
    try:
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        print("\nLoaded ImageNet pretrained ResNet18 weights.")
    except Exception as error:
        print("\nCould not load pretrained weights.")
        print("Reason:", error)
        print("Using ResNet18 without pretrained weights.")
        model = resnet18(weights=None)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.30),
        nn.Linear(in_features, num_classes),
    )

    return model


model = build_resnet18_model(NUM_CLASSES)
model = model.to(device)

print("\nFinal model output dimension:", model.fc[-1].out_features)
print("Expected output dimension:", NUM_CLASSES)


# =========================
# 9. Loss, optimizer, scheduler
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5,
)


# =========================
# 10. Training and evaluation functions
# =========================

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    all_true = []
    all_pred = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)

        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())

    epoch_loss = total_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_true, all_pred)
    epoch_f1 = f1_score(all_true, all_pred, average="macro")

    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    all_true = []
    all_pred = []
    all_prob = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)

            all_true.extend(labels.detach().cpu().numpy())
            all_pred.extend(preds.detach().cpu().numpy())
            all_prob.extend(probs.detach().cpu().numpy())

    epoch_loss = total_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_true, all_pred)
    epoch_f1 = f1_score(all_true, all_pred, average="macro")

    return epoch_loss, epoch_acc, epoch_f1, np.array(all_true), np.array(all_pred), np.array(all_prob)


# =========================
# 11. Train model
# =========================

history = {
    "train_loss": [],
    "train_acc": [],
    "train_f1": [],
    "val_loss": [],
    "val_acc": [],
    "val_f1": [],
}

best_val_f1 = -1.0
best_epoch = 0
best_val_accuracy = 0.0
epochs_without_improvement = 0

print("\nStart training...")
print("=" * 90)

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc, train_f1 = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
    )

    val_loss, val_acc, val_f1, _, _, _ = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    scheduler.step(val_f1)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["train_f1"].append(train_f1)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_f1"].append(val_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train acc: {train_acc:.4f} | "
        f"Train macro F1: {train_f1:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Val acc: {val_acc:.4f} | "
        f"Val macro F1: {val_f1:.4f} | "
        f"LR: {current_lr:.6f}",
        flush=True,
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_epoch = epoch
        best_val_accuracy = val_acc
        epochs_without_improvement = 0

        torch.save(model.state_dict(), BEST_MODEL_PATH)

        metadata = {
            "model": "ResNet18",
            "task": "3-class classification",
            "output_size": NUM_CLASSES,
            "group_names": GROUP_NAMES,
            "folder_to_group": FOLDER_TO_GROUP,
            "img_size": IMG_SIZE,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "best_epoch": best_epoch,
            "best_val_f1": float(best_val_f1),
            "best_val_accuracy": float(best_val_accuracy),
            "loss": "CrossEntropyLoss for 3-class output only",
        }

        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        print(f"Best model saved. Val macro F1 = {best_val_f1:.4f}")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        print(f"No validation macro F1 improvement for {PATIENCE} epochs.")
        break

print("=" * 90)
print("Training finished.")
print("Best epoch:", best_epoch)
print("Best validation accuracy:", round(best_val_accuracy, 4))
print("Best validation macro F1:", round(best_val_f1, 4))
print("Best model path:", BEST_MODEL_PATH)


# =========================
# 12. Save training curves
# =========================

history_df = pd.DataFrame(history)
history_df.insert(0, "epoch", range(1, len(history_df) + 1))
history_path = OUT_DIR / "resnet18_3class_224_training_history.csv"
history_df.to_csv(history_path, index=False)

epochs_range = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_loss"], label="Train loss")
plt.plot(epochs_range, history["val_loss"], label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 3-Class Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "resnet18_3class_224_loss_curve.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_acc"], label="Train accuracy")
plt.plot(epochs_range, history["val_acc"], label="Val accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 3-Class Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "resnet18_3class_224_accuracy_curve.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_f1"], label="Train macro F1")
plt.plot(epochs_range, history["val_f1"], label="Val macro F1")
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.title("ResNet18 3-Class Macro F1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "resnet18_3class_224_macro_f1_curve.png", dpi=150)
plt.close()


# =========================
# 13. Test evaluation
# =========================

print("\nLoading best model for final test evaluation...")
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
model = model.to(device)

test_loss, test_acc, test_f1, y_true, y_pred, y_prob = evaluate(
    model,
    test_loader,
    criterion,
    device,
)

print("\n" + "=" * 90)
print("Final test results")
print("=" * 90)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test macro F1: {test_f1:.4f}")

report = classification_report(
    y_true,
    y_pred,
    target_names=GROUP_NAMES,
    digits=4,
    zero_division=0,
)

print("\nClassification report:")
print(report)

with open(OUT_DIR / "resnet18_3class_224_classification_report.txt", "w", encoding="utf-8") as f:
    f.write("ResNet18 3-class classification report\n")
    f.write("=" * 90 + "\n")
    f.write(f"Output size: {NUM_CLASSES}\n")
    f.write(f"Input size: {IMG_SIZE}x{IMG_SIZE} RGB\n")
    f.write(f"Seed: {SEED}\n")
    f.write(f"Max epochs: {EPOCHS}\n")
    f.write(f"Patience: {PATIENCE}\n")
    f.write(f"Best epoch: {best_epoch}\n")
    f.write(f"Best validation accuracy: {best_val_accuracy:.4f}\n")
    f.write(f"Best validation macro F1: {best_val_f1:.4f}\n")
    f.write(f"Test loss: {test_loss:.4f}\n")
    f.write(f"Test accuracy: {test_acc:.4f}\n")
    f.write(f"Test macro F1: {test_f1:.4f}\n\n")
    f.write(report)


# =========================
# 14. Confusion matrix
# =========================

cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=GROUP_NAMES,
)
disp.plot(
    values_format="d",
    xticks_rotation=20,
    colorbar=False,
    ax=ax,
)
plt.title("ResNet18 3-Class Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT_DIR / "resnet18_3class_224_confusion_matrix_counts.png", dpi=150)
plt.close()

cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(
    confusion_matrix=np.round(cm_norm, 3),
    display_labels=GROUP_NAMES,
)
disp.plot(
    values_format=".3f",
    xticks_rotation=20,
    colorbar=False,
    ax=ax,
)
plt.title("ResNet18 3-Class Normalised Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT_DIR / "resnet18_3class_224_confusion_matrix_normalised.png", dpi=150)
plt.close()


# =========================
# 15. Grad-CAM visualisation
# =========================

print("\nGenerating Grad-CAM examples...")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.forward_hook = target_layer.register_forward_hook(self.save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)
        score = output[:, class_idx]
        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

    def close(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


def load_original_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    return np.array(image)


def prepare_gradcam_tensor(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(device)
    return tensor


gradcam_dir = OUT_DIR / "gradcam_examples"
gradcam_dir.mkdir(parents=True, exist_ok=True)

target_layer = model.layer4[-1]
gradcam = GradCAM(model, target_layer)

selected_indices = []

for class_id in range(NUM_CLASSES):
    correct_indices = np.where((y_true == class_id) & (y_pred == class_id))[0]

    if len(correct_indices) > 0:
        selected_indices.append(correct_indices[0])
    else:
        class_indices = np.where(y_true == class_id)[0]
        if len(class_indices) > 0:
            selected_indices.append(class_indices[0])

if len(selected_indices) > 0:
    fig, axes = plt.subplots(
        len(selected_indices),
        3,
        figsize=(10, 3.5 * len(selected_indices)),
    )

    if len(selected_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, test_index in enumerate(selected_indices):
        image_path = test_df.iloc[test_index]["path"]

        true_class_id = int(y_true[test_index])
        pred_class_id = int(y_pred[test_index])

        original_image = load_original_image(image_path)
        input_tensor = prepare_gradcam_tensor(image_path)

        heatmap = gradcam.generate(input_tensor, pred_class_id)

        true_name = GROUP_NAMES[true_class_id]
        pred_name = GROUP_NAMES[pred_class_id]

        axes[row_idx, 0].imshow(original_image)
        axes[row_idx, 0].set_title(f"Original\nTrue: {true_name}")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(heatmap, cmap="jet")
        axes[row_idx, 1].set_title("Grad-CAM heatmap")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(original_image)
        axes[row_idx, 2].imshow(heatmap, cmap="jet", alpha=0.45)
        axes[row_idx, 2].set_title(f"Overlay\nPred: {pred_name}")
        axes[row_idx, 2].axis("off")

        single_output_path = (
            gradcam_dir
            / f"gradcam_true_{true_name.replace(' ', '_')}_pred_{pred_name.replace(' ', '_')}.png"
        )

        plt.figure(figsize=(5, 5))
        plt.imshow(original_image)
        plt.imshow(heatmap, cmap="jet", alpha=0.45)
        plt.title(f"True: {true_name} | Pred: {pred_name}")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(single_output_path, dpi=150)
        plt.close()

    plt.tight_layout()
    gradcam_summary_path = OUT_DIR / "resnet18_3class_224_gradcam_examples.png"
    plt.savefig(gradcam_summary_path, dpi=150)
    plt.close()

    print("Grad-CAM summary saved to:", gradcam_summary_path)
    print("Individual Grad-CAM examples saved to:", gradcam_dir)

else:
    print("No Grad-CAM examples were generated because no test images were selected.")

gradcam.close()


# =========================
# 16. Save prediction results and metrics
# =========================

test_result_df = test_df.copy()
test_result_df["true_label"] = y_true
test_result_df["pred_label"] = y_pred
test_result_df["true_group"] = [GROUP_NAMES[i] for i in y_true]
test_result_df["pred_group"] = [GROUP_NAMES[i] for i in y_pred]

for idx, group_name in enumerate(GROUP_NAMES):
    prob_col = "prob_" + group_name.replace(" ", "_")
    test_result_df[prob_col] = y_prob[:, idx]

test_result_path = OUT_DIR / "resnet18_3class_224_test_predictions.csv"
test_result_df.to_csv(test_result_path, index=False)

metrics_df = pd.DataFrame(
    [
        {
            "model": "ResNet18",
            "task": "3-class",
            "output_size": NUM_CLASSES,
            "input_size": f"{IMG_SIZE}x{IMG_SIZE} RGB",
            "seed": SEED,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            "best_val_macro_f1": best_val_f1,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
        }
    ]
)

metrics_path = OUT_DIR / "resnet18_3class_224_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

print("\nSaved files:")
print("Best model state dict:", BEST_MODEL_PATH)
print("Metadata JSON:", METADATA_PATH)
print("Split manifest:", SPLIT_CSV_PATH)
print("Training history:", history_path)
print("Metrics CSV:", metrics_path)
print("Test predictions CSV:", test_result_path)
print("Classification report:", OUT_DIR / "resnet18_3class_224_classification_report.txt")
print("Loss curve:", OUT_DIR / "resnet18_3class_224_loss_curve.png")
print("Accuracy curve:", OUT_DIR / "resnet18_3class_224_accuracy_curve.png")
print("Macro F1 curve:", OUT_DIR / "resnet18_3class_224_macro_f1_curve.png")
print("Confusion matrix:", OUT_DIR / "resnet18_3class_224_confusion_matrix_counts.png")
print("Normalised confusion matrix:", OUT_DIR / "resnet18_3class_224_confusion_matrix_normalised.png")
print("Grad-CAM summary:", OUT_DIR / "resnet18_3class_224_gradcam_examples.png")
print("Grad-CAM folder:", OUT_DIR / "gradcam_examples")

print("\nDone.")