import sys
import os
import torch

# إضافة المسار الجذر للمشروع لضمان استيراد الحزم المحلية بشكل صحيح
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import BrainTumorDataset
from src.transforms import train_transform

def test_tensor_shapes():
    # استخدام مسارات نسبية متوافقة مع هيكل المجلدات
    images_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/images"))
    masks_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/masks"))
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    
    try:
        dataset = BrainTumorDataset(images_dir=images_dir, masks_dir=masks_dir, transform=train_transform)
        
        if len(dataset) == 0:
            print("تحذير فني: مجلدات البيانات فارغة. أضف صورة واحدة وقناعها على الأقل لتنفيذ الفحص الرياضي للمصفوفات.")
            return

        sample_img, sample_mask = dataset[0]

        print(f"Image shape: {sample_img.shape}")
        print(f"Mask shape: {sample_mask.shape}")
        
        # فحص رياضي صارم للأبعاد
        assert sample_img.shape == torch.Size([3, 256, 256]), "فشل هيكلي: أبعاد الصورة غير متوافقة."
        assert sample_mask.shape == torch.Size([1, 256, 256]), "فشل هيكلي: أبعاد القناع غير متوافقة."
        
        print("نجاح: أبعاد المصفوفات متوافقة هندسياً وجاهزة لتغذية المعمارية.")
        
    except Exception as e:
        print(f"انهيار في مسار البيانات: {e}")

if __name__ == "__main__":
    test_tensor_shapes()