import torch
import cv2
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.model import create_unet_model


def predict_and_visualize(image_path, model_path):
    # 1. تهيئة بيئة العمل
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. استدعاء المعمارية وتحميل الذاكرة (الأوزان)
    model = create_unet_model().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    # تحويل النموذج لوضع الاستدلال (إيقاف حساب التدرجات لتوفير الذاكرة)
    model.eval()

    # 3. المعالجة المسبقة (نفس التطبيع الرياضي المستخدم في التدريب)
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # قراءة الصورة وتجهيز المصفوفة
    original_image = cv2.imread(image_path)
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    input_tensor = transform(image=original_image)['image'].unsqueeze(0).to(DEVICE)

    # 4. التمرير الأمامي واستخراج النتائج
    with torch.no_grad():
        logits = model(input_tensor)

        # المخرجات هي قيم خام (Logits). نمررها عبر دالة Sigmoid لتحويلها لاحتمالات (0 إلى 1)
        probabilities = torch.sigmoid(logits)

        # أي بكسل احتماليته أعلى من 0.5 نعتبره "ورم" (1)، وما دونه "خلفية" (0)
        predicted_mask = (probabilities > 0.5).float().squeeze().cpu().numpy()

    # 5. العرض البصري للنتائج
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original MRI Image")
    plt.imshow(cv2.resize(original_image, (256, 256)))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Predicted Tumor Mask")
    plt.imshow(predicted_mask, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # اختبار المحرك على الصورة الوهمية
    predict_and_visualize("data/images/sample_01.png", "unet_brain_tumor.pth")