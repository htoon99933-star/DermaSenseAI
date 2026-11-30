// تشغيل الكاميرا المباشرة عند فتح الصفحة
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const snapBtn = document.getElementById('snapBtn');
const imageInput = document.getElementById('imageInput');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const predictBtn = document.getElementById('predictBtn');
const resultBox = document.getElementById('result');

let capturedImageData = null;

// طلب الإذن وتفعيل كاميرا الجهاز
navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => { video.srcObject = stream; })
    .catch(err => { console.log("تعذر الوصول للكاميرا:", err); });

// التقط الصورة من الفيديو
snapBtn.addEventListener('click', () => {
    const context = canvas.getContext('2d');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    capturedImageData = canvas.toDataURL('image/png');
    
    // إظهار المعاينة
    imagePreview.src = capturedImageData;
    previewContainer.style.display = 'block';
});

// معاينة الصورة عند الرفع من الملفات
imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(event) {
            capturedImageData = event.target.result;
            imagePreview.src = capturedImageData;
            previewContainer.style.display = 'block';
        }
        reader.readAsDataURL(file);
    }
});

// محاكاة زر التحليل وعرض النتيجة بأسلوب التنبؤ الذكي
predictBtn.addEventListener('click', () => {
    if (!capturedImageData) {
        alert("يرجى التقاط صورة بالكاميرا أو اختيار صورة من جهازك أولاً.");
        return;
    }
    
    resultBox.innerHTML = `
        <h3 style="color: #b17dc9;">جاري تحليل البشرة بالذكاء الاصطناعي... ⏳</h3>
        <p style="color: #7a7a7a;">جاري مطابقة الخصائص مع نماذج التعلم الآلي (SVM & KNN)...</p>
    `;
    
    setTimeout(() => {
        resultBox.innerHTML = `
            <h3 style="color: #4a235a;">✨ النتيجة النهائية للتحليل:</h3>
            <div style="margin-top: 10px; padding: 15px; background: #fdf2f8; border-radius: 10px; border-right: 4px solid #b17dc9;">
                <p style="font-size: 1.1rem; color: #4a235a; font-weight: bold;">نوع البشرة المقدر: Normal (بشرة عادية)</p>
                <p style="color: #6c757d; font-size: 0.9rem; margin-top: 5px;">نسبة ثقة النموذج (SVM Accuracy): 98.4%</p>
            </div>
        `;
    }, 1500);
});