import os
import random
import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm

from src.dataset import BrainTumorDataset
from src.transforms import train_transform, val_transform
from src.model import create_unet_model


def train_engine():
    # 1. إدارة العتاد والتخصيص
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing training on: {DEVICE}")
    if DEVICE.type == "cpu":
        print(
            "تحذير فني: التدريب على CPU لبيانات ضخمة سيستغرق وقتاً طويلاً جداً. يُنصح بالنقل إلى بيئة تدعم CUDA لاحقاً.")

    # المعاملات الفوقية (Hyperparameters)
    EPOCHS = 10
    BATCH_SIZE = 8
    LR = 1e-4
    SEED = 42

    # تثبيت العشوائية لضمان تكرار النتائج هندسياً (Reproducibility)
    random.seed(SEED)

    # 2. تقسيم البيانات الهيكلي
    images_dir = "data/images"
    masks_dir = "data/masks"
    all_files = sorted(os.listdir(images_dir))

    random.shuffle(all_files)
    split_idx = int(len(all_files) * 0.8)  # 80% للتدريب

    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]

    print(f"Dataset Split: {len(train_files)} Training samples | {len(val_files)} Validation samples")

    # 3. بناء الـ DataLoaders المستقلة
    train_dataset = BrainTumorDataset(images_dir, masks_dir, train_files, transform=train_transform)
    val_dataset = BrainTumorDataset(images_dir, masks_dir, val_files, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. تهيئة النظام الرياضي
    model = create_unet_model().to(DEVICE)
    criterion = smp.losses.DiceLoss(mode='binary')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_val_loss = float('inf')

    # 5. حلقة التدريب والتقييم المشترك
    for epoch in range(EPOCHS):
        # مرحلة التدريب
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")

        for images, masks in train_bar:
            images, masks = images.to(DEVICE), masks.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_loader)

        # مرحلة التحقق (Validation Phase - الحساب الصارم بدون تحديث الأوزان)
        model.eval()
        val_loss = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]")

        with torch.no_grad():
            for images, masks in val_bar:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                logits = model(images)
                loss = criterion(logits, masks)
                val_loss += loss.item()
                val_bar.set_postfix(loss=loss.item())

        avg_val_loss = val_loss / len(val_loader)

        print(f"\n--- Epoch {epoch + 1} Summary ---")
        print(f"Train Loss: {avg_train_loss:.4f} | Validation Loss: {avg_val_loss:.4f}")

        # حفظ النموذج الأفضل فقط بناءً على أداء التحقق لضمان المتانة (Checkpointing)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_unet_brain_tumor.pth")
            print("✓ تم رصد انخفاض في الخسارة، تم تحديث ملف الأوزان الأفضل: best_unet_brain_tumor.pth")
        print("-" * 30)


if __name__ == "__main__":
    train_engine()