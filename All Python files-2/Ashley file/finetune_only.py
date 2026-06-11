import os
import math
import random
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch_directml
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

import seaborn as sns


# =========================
# 1. Basic settings
# =========================

BASE_DIR = r"C:\Users\kevin\Desktop\data_split"
ALL_IMAGES_CSV = r"C:\Users\kevin\Desktop\data_split\all_images.csv"
SPLIT_CSV = r"C:\Users\kevin\Desktop\data_split\split.csv"

OUTPUT_DIR = BASE_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 64
IMG_SIZE = 100
NUM_EPOCHS_HEAD = 10
NUM_EPOCHS_FINETUNE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch_directml.device()

print("Using device:", device)
print("AMD GPU (DirectML) acceleration enabled.")
print("Running finetune_only.py: skip head training and load best_densenet121_head.pth.")


# =========================
# 2. Load CSV files
# =========================

all_images = pd.read_csv(ALL_IMAGES_CSV)
split_df = pd.read_csv(SPLIT_CSV)

print("all_images columns:", all_images.columns.tolist())
print("split.csv columns:", split_df.columns.tolist())

# Your CSV format:
# all_images.csv: image_path, label
# split.csv: image_path, label, split
path_col = "image_path"
label_col = "label"
split_col = "split"

# Use split.csv as the main dataframe because it already contains image_path, label, and split.
df = split_df.copy()

required_cols = [path_col, label_col, split_col]
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in split.csv: {missing_cols}")

print(df.head())
print(df[split_col].value_counts())


# =========================
# 3. Define labels
# =========================

class6_names = [
    "CD8_T_Cells",
    "DCIS_1",
    "DCIS_2",
    "Invasive_Tumor",
    "Macrophages_1",
    "Macrophages_2"
]

class3_names = [
    "Early Tumour",
    "Invasive Tumour",
    "Immune"
]

class6_to_idx = {name: i for i, name in enumerate(class6_names)}

label_map_3 = {
    "DCIS_1": "Early Tumour",
    "DCIS_2": "Early Tumour",
    "Invasive_Tumor": "Invasive Tumour",
    "CD8_T_Cells": "Immune",
    "Macrophages_1": "Immune",
    "Macrophages_2": "Immune"
}

class3_to_idx = {name: i for i, name in enumerate(class3_names)}

df["label6"] = df[label_col]
df["label6_idx"] = df["label6"].map(class6_to_idx)
df["label3"] = df["label6"].map(label_map_3)
df["label3_idx"] = df["label3"].map(class3_to_idx)

if df["label6_idx"].isna().any():
    print(df[df["label6_idx"].isna()][label_col].unique())
    raise ValueError("Some 6-class labels are not recognised.")

if df["label3_idx"].isna().any():
    print(df[df["label3_idx"].isna()][label_col].unique())
    raise ValueError("Some 3-class labels are not recognised.")


# =========================
# 4. Save distribution tables
# =========================

count6_table = df.groupby(["split", "label6"]).size().reset_index(name="count")
count3_table = df.groupby(["split", "label3"]).size().reset_index(name="count")

count6_table.to_csv(os.path.join(OUTPUT_DIR, "table_6class_split_counts.csv"), index=False)
count3_table.to_csv(os.path.join(OUTPUT_DIR, "table_3class_split_counts.csv"), index=False)

print("\n6-class split counts:")
print(count6_table)

print("\n3-class split counts:")
print(count3_table)


# =========================
# 5. Save class distribution plots
# =========================

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="label6", order=class6_names)
plt.xticks(rotation=30, ha="right")
plt.title("6-class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_6class_distribution.png"), dpi=300)
plt.close()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="label3", order=class3_names)
plt.xticks(rotation=20, ha="right")
plt.title("3-class Distribution")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_3class_distribution.png"), dpi=300)
plt.close()


# =========================
# 6. Dataset and transforms
# =========================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(25),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class HistologyDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = row[path_col]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label6 = int(row["label6_idx"])
        label3 = int(row["label3_idx"])

        return image, label6, label3


train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"].isin(["val", "valid", "validation"])].copy()
test_df = df[df["split"] == "test"].copy()

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))

if len(train_df) == 0:
    raise ValueError("Train set is empty. Please check split values.")
if len(val_df) == 0:
    raise ValueError("Validation set is empty. Please check split values.")
if len(test_df) == 0:
    raise ValueError("Test set is empty. Please check split values.")

train_dataset = HistologyDataset(train_df, transform=train_transform)
val_dataset = HistologyDataset(val_df, transform=eval_transform)
test_dataset = HistologyDataset(test_df, transform=eval_transform)


# =========================
# 7. Weighted Random Sampler for 6-class imbalance
# =========================

class_counts = train_df["label6_idx"].value_counts().sort_index().values
class_weights = 1.0 / class_counts

sample_weights = train_df["label6_idx"].map(
    {i: class_weights[i] for i in range(len(class_weights))}
).values

sample_weights = torch.DoubleTensor(sample_weights)

train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# =========================
# 8. DenseNet121 dual-head model
# =========================

class DenseNet121DualHead(nn.Module):
    def __init__(self, num_classes6=6, num_classes3=3):
        super().__init__()

        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        self.backbone = models.densenet121(weights=weights)

        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

        self.shared_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4)
        )

        self.head6 = nn.Linear(256, num_classes6)
        self.head3 = nn.Linear(256, num_classes3)

    def forward(self, x):
        features = self.backbone(x)
        features = self.shared_head(features)

        logits6 = self.head6(features)
        logits3 = self.head3(features)

        return logits6, logits3


model = DenseNet121DualHead().to(device)

criterion6 = nn.CrossEntropyLoss(label_smoothing=0.1)
criterion3 = nn.CrossEntropyLoss(label_smoothing=0.1)


# =========================
# 9. Train and validation functions
# =========================

def train_one_epoch(model, loader, optimizer):
    model.train()

    total_loss = 0
    total_loss6 = 0
    total_loss3 = 0

    correct6 = 0
    correct3 = 0
    total = 0

    for images, labels6, labels3 in loader:
        images = images.to(device)
        labels6 = labels6.to(device)
        labels3 = labels3.to(device)

        optimizer.zero_grad()

        logits6, logits3 = model(images)

        loss6 = criterion6(logits6, labels6)
        loss3 = criterion3(logits3, labels3)
        loss = loss6 + loss3

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_loss6 += loss6.item() * batch_size
        total_loss3 += loss3.item() * batch_size

        pred6 = logits6.argmax(dim=1)
        pred3 = logits3.argmax(dim=1)

        correct6 += (pred6 == labels6).sum().item()
        correct3 += (pred3 == labels3).sum().item()
        total += batch_size

    return {
        "loss": total_loss / total,
        "loss6": total_loss6 / total,
        "loss3": total_loss3 / total,
        "acc6": correct6 / total,
        "acc3": correct3 / total
    }


def evaluate_one_epoch(model, loader):
    model.eval()

    total_loss = 0
    total_loss6 = 0
    total_loss3 = 0

    correct6 = 0
    correct3 = 0
    total = 0

    with torch.no_grad():
        for images, labels6, labels3 in loader:
            images = images.to(device)
            labels6 = labels6.to(device)
            labels3 = labels3.to(device)

            logits6, logits3 = model(images)

            loss6 = criterion6(logits6, labels6)
            loss3 = criterion3(logits3, labels3)
            loss = loss6 + loss3

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size
            total_loss6 += loss6.item() * batch_size
            total_loss3 += loss3.item() * batch_size

            pred6 = logits6.argmax(dim=1)
            pred3 = logits3.argmax(dim=1)

            correct6 += (pred6 == labels6).sum().item()
            correct3 += (pred3 == labels3).sum().item()
            total += batch_size

    return {
        "loss": total_loss / total,
        "loss6": total_loss6 / total,
        "loss3": total_loss3 / total,
        "acc6": correct6 / total,
        "acc3": correct3 / total
    }


def run_training(model, optimizer, num_epochs, phase_name):
    history = []

    best_val_loss = float("inf")
    best_model_path = os.path.join(OUTPUT_DIR, f"best_densenet121_{phase_name}.pth")
    patience = 7
    wait = 0

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    for epoch in range(num_epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer)
        val_metrics = evaluate_one_epoch(model, val_loader)

        scheduler.step(val_metrics["loss"])

        row = {
            "phase": phase_name,
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_loss6": train_metrics["loss6"],
            "train_loss3": train_metrics["loss3"],
            "train_acc6": train_metrics["acc6"],
            "train_acc3": train_metrics["acc3"],
            "val_loss": val_metrics["loss"],
            "val_loss6": val_metrics["loss6"],
            "val_loss3": val_metrics["loss3"],
            "val_acc6": val_metrics["acc6"],
            "val_acc3": val_metrics["acc3"]
        }

        history.append(row)

        print(
            f"[{phase_name}] Epoch {epoch+1}/{num_epochs} | "
            f"train_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
            f"val_acc6={row['val_acc6']:.4f} | val_acc3={row['val_acc3']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), best_model_path)
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print(f"Early stopping in {phase_name}.")
            break

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    return pd.DataFrame(history)


# =========================
# 10. Load best head checkpoint
# =========================

head_checkpoint_path = os.path.join(OUTPUT_DIR, "best_densenet121_head.pth")

if not os.path.exists(head_checkpoint_path):
    raise FileNotFoundError(
        f"Cannot find {head_checkpoint_path}. "
        "Please make sure the head training stage has already finished and saved best_densenet121_head.pth."
    )

model.load_state_dict(torch.load(head_checkpoint_path, map_location=device))
print("Loaded best head checkpoint:")
print(head_checkpoint_path)


# =========================
# 11. Phase 2: fine-tune only the last DenseNet block
# =========================

# Freeze the whole DenseNet backbone first
for param in model.backbone.parameters():
    param.requires_grad = False

# Unfreeze only the last part of DenseNet121 to reduce training time on AMD DirectML
for param in model.backbone.features.denseblock4.parameters():
    param.requires_grad = True

for param in model.backbone.features.norm5.parameters():
    param.requires_grad = True

# Keep the shared head and both output heads trainable
for param in model.shared_head.parameters():
    param.requires_grad = True

for param in model.head6.parameters():
    param.requires_grad = True

for param in model.head3.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)

history_finetune = run_training(
    model=model,
    optimizer=optimizer,
    num_epochs=NUM_EPOCHS_FINETUNE,
    phase_name="finetune"
)

history = history_finetune.copy()
history.to_csv(os.path.join(OUTPUT_DIR, "table_training_history_densenet121_finetune_only.csv"), index=False)


# =========================
# 12. Save training curves
# =========================

plt.figure(figsize=(8, 5))
plt.plot(history["train_loss"], label="train total loss")
plt.plot(history["val_loss"], label="val total loss")
plt.plot(history["train_loss6"], label="train 6-class loss")
plt.plot(history["val_loss6"], label="val 6-class loss")
plt.plot(history["train_loss3"], label="train 3-class loss")
plt.plot(history["val_loss3"], label="val 3-class loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DenseNet121 Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_densenet121_finetune_only_loss_curves.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history["train_acc6"], label="train 6-class accuracy")
plt.plot(history["val_acc6"], label="val 6-class accuracy")
plt.plot(history["train_acc3"], label="train 3-class accuracy")
plt.plot(history["val_acc3"], label="val 3-class accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("DenseNet121 Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_densenet121_finetune_only_accuracy_curves.png"), dpi=300)
plt.close()


# =========================
# 13. Final test evaluation
# =========================

def get_predictions(model, loader):
    model.eval()

    y_true6 = []
    y_pred6 = []
    y_true3 = []
    y_pred3 = []

    with torch.no_grad():
        for images, labels6, labels3 in loader:
            images = images.to(device)

            logits6, logits3 = model(images)

            pred6 = logits6.argmax(dim=1).cpu().numpy()
            pred3 = logits3.argmax(dim=1).cpu().numpy()

            y_pred6.extend(pred6)
            y_pred3.extend(pred3)
            y_true6.extend(labels6.numpy())
            y_true3.extend(labels3.numpy())

    return (
        np.array(y_true6),
        np.array(y_pred6),
        np.array(y_true3),
        np.array(y_pred3)
    )


y_true6, y_pred6, y_true3, y_pred3 = get_predictions(model, test_loader)

test_acc6 = accuracy_score(y_true6, y_pred6)
test_acc3 = accuracy_score(y_true3, y_pred3)

print("6-class Test Accuracy:", test_acc6)
print("3-class Test Accuracy:", test_acc3)


# =========================
# 14. Classification reports with support
# =========================

report6_text = classification_report(
    y_true6,
    y_pred6,
    target_names=class6_names,
    digits=4
)

report3_text = classification_report(
    y_true3,
    y_pred3,
    target_names=class3_names,
    digits=4
)

print("\n6-class classification report:")
print(report6_text)

print("\n3-class classification report:")
print(report3_text)

with open(os.path.join(OUTPUT_DIR, "report_6class_classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test Accuracy: {test_acc6:.4f}\n\n")
    f.write(report6_text)

with open(os.path.join(OUTPUT_DIR, "report_3class_classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test Accuracy: {test_acc3:.4f}\n\n")
    f.write(report3_text)

report6_df = pd.DataFrame(
    classification_report(
        y_true6,
        y_pred6,
        target_names=class6_names,
        digits=4,
        output_dict=True
    )
).transpose()

report3_df = pd.DataFrame(
    classification_report(
        y_true3,
        y_pred3,
        target_names=class3_names,
        digits=4,
        output_dict=True
    )
).transpose()

report6_df.to_csv(os.path.join(OUTPUT_DIR, "table_6class_classification_report.csv"))
report3_df.to_csv(os.path.join(OUTPUT_DIR, "table_3class_classification_report.csv"))


# =========================
# 15. Confusion matrices
# =========================

cm6 = confusion_matrix(y_true6, y_pred6)
cm3 = confusion_matrix(y_true3, y_pred3)

pd.DataFrame(cm6, index=class6_names, columns=class6_names).to_csv(
    os.path.join(OUTPUT_DIR, "table_6class_confusion_matrix.csv")
)

pd.DataFrame(cm3, index=class3_names, columns=class3_names).to_csv(
    os.path.join(OUTPUT_DIR, "table_3class_confusion_matrix.csv")
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm6,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class6_names,
    yticklabels=class6_names
)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("6-class Confusion Matrix")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_6class_confusion_matrix.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm3,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class3_names,
    yticklabels=class3_names
)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("3-class Confusion Matrix")
plt.xticks(rotation=25, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_3class_confusion_matrix.png"), dpi=300)
plt.close()


# =========================
# 16. Per-class F1-score bar charts
# =========================

f1_6 = f1_score(y_true6, y_pred6, average=None)
f1_3 = f1_score(y_true3, y_pred3, average=None)

f1_6_df = pd.DataFrame({
    "class": class6_names,
    "f1_score": f1_6
})

f1_3_df = pd.DataFrame({
    "class": class3_names,
    "f1_score": f1_3
})

f1_6_df.to_csv(os.path.join(OUTPUT_DIR, "table_6class_f1_scores.csv"), index=False)
f1_3_df.to_csv(os.path.join(OUTPUT_DIR, "table_3class_f1_scores.csv"), index=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=f1_6_df, x="class", y="f1_score")
plt.ylim(0, 1)
plt.xticks(rotation=35, ha="right")
plt.title("6-class Per-class F1-score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_6class_f1_scores.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
sns.barplot(data=f1_3_df, x="class", y="f1_score")
plt.ylim(0, 1)
plt.xticks(rotation=25, ha="right")
plt.title("3-class Per-class F1-score")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "figure_3class_f1_scores.png"), dpi=300)
plt.close()


# =========================
# 17. Save final model
# =========================

final_model_path = os.path.join(OUTPUT_DIR, "final_densenet121_dual_head_finetune_only.pth")
torch.save(model.state_dict(), final_model_path)

print("\nAll outputs saved to:")
print(OUTPUT_DIR)

print("\nMain saved files:")
print("1. table_6class_split_counts.csv")
print("2. table_3class_split_counts.csv")
print("3. figure_6class_distribution.png")
print("4. figure_3class_distribution.png")
print("5. figure_densenet121_finetune_only_loss_curves.png")
print("6. figure_densenet121_finetune_only_accuracy_curves.png")
print("7. report_6class_classification_report.txt")
print("8. report_3class_classification_report.txt")
print("9. table_6class_classification_report.csv")
print("10. table_3class_classification_report.csv")
print("11. figure_6class_confusion_matrix.png")
print("12. figure_3class_confusion_matrix.png")
print("13. figure_6class_f1_scores.png")
print("14. figure_3class_f1_scores.png")
print("15. final_densenet121_dual_head_finetune_only.pth")
