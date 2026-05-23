import base64
import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from src.model import create_unet_model

# تهيئة إطار عمل FastAPI لبناء خادم ويب عالي الأداء وغير متزامن
app = FastAPI()

# إعداد بروتوكول تبادل الموارد بين أصول مختلفة (CORS) لتسهيل الاتصال الآمن مع واجهة React 19
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # السماح بجميع النطاقات لضمان مرونة الاختبار في بيئة التطوير
    allow_credentials=True,
    allow_methods=["*"],  # السماح بجميع أفعال HTTP (POST, GET, etc.)
    allow_headers=["*"],  # الحفاظ على تمرير جميع الرؤوس المخصصة
)

# 1. تخصيص العتاد الحسابي (Hardware Allocation) وتجهيز النموذج في الذاكرة
# يتم فحص توافر ذاكرة المعالج الرسومي (CUDA) ونقل النموذج إليها فوراً لمنع زمن التأخير (Cold Start)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_unet_model().to(DEVICE)

# تحميل الأوزان المستخرجة من الدورة السادسة (أقل خسارة تحقق بقيمة 0.1654) وتثبيتها
model.load_state_dict(torch.load("best_unet_brain_tumor.pth", map_location=DEVICE))
model.eval()  # تحويل النموذج إلى وضع الاستدلال لإيقاف طبقات الإسقاط العشوائي (Dropout) وتطبيع الحزم (BatchNorm)

# 2. خط أنابيب المعالجة الرياضية المسبقة (Mathematical Preprocessing Pipeline)
# توحيد أبعاد المدخلات وتطبيق تطبيع ImageNet الرياضي لتسريع وثبات الحسابات
transform = A.Compose([
    A.Resize(256, 256),  # إعادة تحجيم الصورة مكاناً إلى أبعاد ثابتة
    A.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    ),  # معادلة التطبيع الإحصائي
    ToTensorV2(),  # تحويل المصفوفة من صيغة بكسلات خام إلى هياكل بيانات متوافقة مع PyTorch
])


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # 3. خط أنابيب قراءة وفك تشفير البيانات الثنائية الواردة (In-Memory Binary Ingestion)
        contents = await file.read()  # قراءة تدفق البيانات بشكل غير متزامن لمنع حظر الخادم
        nparr = np.frombuffer(
            contents, np.uint8
        )  # تحويل مصفوفة البيانات الثنائية إلى مصفوفة خطية مؤقتة
        image = cv2.imdecode(
            nparr, cv2.IMREAD_COLOR
        )  # فك تشفير مصفوفة البكسلات وتحويلها إلى فضاء الألوان BGR
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )  # تحويل فضاء الألوان إلى RGB ليتطابق مع البيانات التي تدرّب عليها النموذج

        # الاحتفاظ بالأبعاد الأصلية لملف الرنين المغناطيسي لإعادة البناء لاحقاً
        original_h, original_w = image.shape[:2]

        # 4. عملية الاستدلال والتمرير الأمامي داخل الشبكة العصبية (Forward Pass & Inference)
        # تحويل الصورة عبر خط المعالجة، وإضافة بعد الحزمة (Batch Dimension) عبر unsqueeze(0)
        input_tensor = transform(image=image)["image"].unsqueeze(0).to(DEVICE)

        with torch.no_grad():  # تعطيل حساب الاشتقاقات (Gradients) لتوفير ذاكرة الـ VRAM وتسريع الاستدلال
            logits = model(input_tensor)  # استخراج المخرجات الخام من الشبكة
            probabilities = torch.sigmoid(logits)  # حصر المخرجات في فضاء احتمالي [0, 1]
            predicted_mask = (
                (probabilities > 0.5).float().squeeze().cpu().numpy()
            )  # تطبيق عتبة القطع الصارمة وتجريد مصفوفة القناع ونقلها للمعالج المركزي

        # 5. هندسة إعادة البناء والترميز اللحظي لقناع التجزئة (In-Memory Mask Reconstruction)
        # إعادة القناع المستنتج إلى الأبعاد المورفولوجية الأصلية لصورة الرنين المغناطيسي
        mask_resized = cv2.resize(predicted_mask, (original_w, original_h))
        mask_img = (mask_resized * 255).astype(
            np.uint8
        )  # تحويل مصفوفة الاحتمالات الثنائية إلى صورة بكسلية رمادية (0 أو 255)

        # ترميز القناع داخل الذاكرة بصيغة PNG وتشفيره إلى قاعدة Base64
        _, mask_buffer = cv2.imencode(".png", mask_img)
        mask_base64 = base64.b64encode(mask_buffer).decode("utf-8")

        # 6. تجاوز قيود الويب: تحويل صورة الرنين المغناطيسي الأصلية وترميزها
        # إعادة تحويل الصورة الأصلية إلى BGR ليتمكن محرك OpenCV من ترميزها برمجياً
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        _, img_buffer = cv2.imencode(".png", image_bgr)
        original_base64 = base64.b64encode(img_buffer).decode("utf-8")

        # إرسال استجابة JSON موحدة تحتوي على السلاسل النصية المشفرة لضمان العرض المتزامن في المتصفح
        return JSONResponse(
            content={
                "mask_base64": mask_base64,
                "original_base64": original_base64,
            }
        )

    except Exception as e:
        # معالجة استثنائية صارمة: إرجاع الخطأ برمجياً عبر رمز الحالة 500 لمنع انهيار النظام
        return JSONResponse(content={"error": str(e)}, status_code=500)


# نقطة الانطلاق لتشغيل الخادم وتخصيص المنافذ والـ Host للمحيط البرمجي
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)