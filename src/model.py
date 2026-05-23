import segmentation_models_pytorch as smp

def create_unet_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None
    )
    return model

if __name__ == "__main__":
    # اختبار تشغيل محلي سريع للتأكد من عدم وجود أخطاء في مكتبة المعمارية
    net = create_unet_model()
    print("تم بناء المعمارية بنجاح وجاهزة للتصدير.")