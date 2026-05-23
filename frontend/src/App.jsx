import React, { useState } from 'react';
import UTIF from 'utif';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [maskBase64, setMaskBase64] = useState(null);
  const [originalBase64, setOriginalBase64] = useState(null); // تمت إضافة حالة الصورة الأصلية المحولة
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // 1. إدارة اختيار الصورة ومعاينتها
  // const handleFileChange = (e) => {
  //   const file = e.target.files[0];
  //   if (file) {
  //     setSelectedFile(file);
  //     setPreviewUrl(URL.createObjectURL(file));
  //     setMaskBase64(null); // إعادة تعيين النتيجة السابقة
  //     setOriginalBase64(null); // إعادة تعيين الصورة المحولة
  //     setError(null);
  //   }
  // };

  // 1. إدارة اختيار الصورة ومعاينتها برمجياً
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setSelectedFile(file);
    setMaskBase64(null);
    setOriginalBase64(null);
    setError(null);

    const fileName = file.name.toLowerCase();
    
    // التحقق المنطقي: إذا كان الملف TIF/TIFF، نعالجه برمجياً على المتصفح
    if (fileName.endsWith('.tif') || fileName.endsWith('.tiff')) {
      const reader = new FileReader();
      reader.onload = (event) => {
        try {
          const buffer = event.target.result;
          const ifds = UTIF.decode(buffer);
          UTIF.decodeImage(buffer, ifds[0]);
          const rgba = UTIF.toRGBA8(ifds[0]);

          // بناء Canvas وهمي في الذاكرة لترجمة البكسلات
          const canvas = document.createElement('canvas');
          canvas.width = ifds[0].width;
          canvas.height = ifds[0].height;
          const ctx = canvas.getContext('2d');
          const imageData = new ImageData(new Uint8ClampedArray(rgba), canvas.width, canvas.height);
          ctx.putImageData(imageData, 0, 0);

          // استخراج النتيجة بصيغة يدعمها المتصفح
          setPreviewUrl(canvas.toDataURL('image/png'));
        } catch (err) {
          setError("فشل هيكلي في قراءة ملف TIF محلياً.");
          setPreviewUrl(null);
        }
      };
      reader.readAsArrayBuffer(file);
    } else {
      // إذا كان الملف بصيغة قياسية (JPG/PNG)
      setPreviewUrl(URL.createObjectURL(file));
    }
  };

  // 2. التواصل مع خادم FastAPI
  const handleUpload = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      // استدعاء الخادم المحلي الذي يعمل على المنفذ 8000
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (response.ok) {
        setMaskBase64(data.mask_base64);
        setOriginalBase64(data.original_base64); // حفظ الصورة القادمة من الخادم بصيغة PNG
      } else {
        throw new Error(data.error || 'فشل الاتصال بالخادم');
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans p-8">
      {/* Header */}
      <header className="max-w-6xl mx-auto mb-12 text-center">
        <h1 className="text-4xl md:text-6xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-lime-300 to-emerald-400 mb-4">
          Brain AI Analyzer
        </h1>
        <p className="text-slate-400 text-lg">نظام الكشف الآلي عن أورام الدماغ باستخدام الذكاء الاصطناعي</p>
      </header>

      <main className="max-w-6xl mx-auto">
        {/* Upload Section */}
        <div className="bg-slate-900 border border-slate-800 rounded-3xl p-8 mb-8 shadow-2xl">
          <div className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 rounded-2xl p-12 hover:border-lime-400/50 transition-colors">
            <input
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              className="hidden"
              id="fileInput"
            />
            <label htmlFor="fileInput" className="cursor-pointer text-center">
              <div className="bg-lime-400/10 p-4 rounded-full mb-4 mx-auto w-fit">
                <svg className="w-12 h-12 text-lime-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
                </svg>
              </div>
              <span className="text-xl font-medium block">اضغط لرفع صورة الرنين المغناطيسي (MRI)</span>
              <span className="text-slate-500 text-sm mt-2">PNG, JPG, TIF</span>
            </label>
          </div>

          <button
            onClick={handleUpload}
            disabled={!selectedFile || loading}
            className={`mt-6 w-full py-4 rounded-xl font-bold text-lg transition-all ${
              loading 
                ? 'bg-slate-800 text-slate-500 cursor-wait' 
                : 'bg-lime-400 text-slate-950 hover:bg-lime-300 active:scale-[0.98]'
            }`}
          >
            {loading ? 'جاري التحليل البرمجي...' : 'بدء عملية التحليل بالذكاء الاصطناعي'}
          </button>
        </div>

        {/* Results Section */}
        {error && (
          <div className="bg-red-500/10 border border-red-500/20 text-red-400 p-4 rounded-xl mb-8 text-center">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-start">
          {/* Original Image */}
          <div className="bg-slate-900 rounded-3xl overflow-hidden border border-slate-800">
            <div className="p-4 bg-slate-800/50 border-b border-slate-800">
              <h3 className="font-bold text-slate-300">الصورة الأصلية</h3>
            </div>
            <div className="aspect-square flex items-center justify-center p-6 bg-black">
              {previewUrl ? (
                <img src={previewUrl} alt="Preview Processed" className="max-h-full rounded-lg" />
              ) : (
                <span className="text-slate-700">بانتظار رفع الصورة</span>
              )}
            </div>
          </div>

          {/* AI Result (Mask) */}
          <div className="bg-slate-900 rounded-3xl overflow-hidden border border-slate-800">
            <div className="p-4 bg-slate-800/50 border-b border-slate-800">
              <h3 className="font-bold text-emerald-400">تحليل الذكاء الاصطناعي (القناع)</h3>
            </div>
            <div className="aspect-square flex items-center justify-center p-6 bg-black">
              {loading ? (
                <div className="flex flex-col items-center">
                  <div className="w-12 h-12 border-4 border-lime-400/20 border-t-lime-400 rounded-full animate-spin mb-4"></div>
                  <p className="text-slate-500">جاري معالجة المصفوفات...</p>
                </div>
              ) : maskBase64 && originalBase64 ? (
                <div className="relative w-full h-full flex items-center justify-center">
                   <img src={`data:image/png;base64,${originalBase64}`} alt="Underlay" className="max-h-full rounded-lg absolute opacity-30" />
                   <img 
                    src={`data:image/png;base64,${maskBase64}`} 
                    alt="Mask" 
                    className="max-h-full rounded-lg relative mix-blend-screen hue-rotate-180 brightness-150 shadow-[0_0_50px_rgba(163,230,53,0.3)]" 
                   />
                </div>
              ) : (
                <span className="text-slate-700 text-center px-8">ستظهر النتيجة هنا بعد انتهاء التحليل</span>
              )}
            </div>
          </div>
        </div>
      </main>

      <footer className="mt-20 text-center text-slate-600 text-sm pb-8 border-t border-slate-900 pt-8">
        نظام التشخيص الرقمي - جميع الحقوق محفوظة © 2026
      </footer>
    </div>
  );
}

export default App;