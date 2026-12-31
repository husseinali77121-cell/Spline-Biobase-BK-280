# 🧪 Orange Calibration Tool — BK-280 Spline

برنامج واحد لحساب معاملات المعايرة لجهاز **Biobase BK-280**، مدموج من 3 برامج قديمة:

| البرنامج القديم | اللي اتنقل منه |
|---|---|
| Spline-Biobase-BK-280 | Par A·B·C·D زي شاشة الجهاز (نقطة 0,0 مستبعدة) |
| My-spline-new | Validation score · Outliers · One-point factor · Delta check · Archive · Sample/Batch simulator · الدخول |
| Vit-D_concentraion | Natural cubic spline (اختيار تاني في أول الصفحة) |

النسخ القديمة متأرشفة (read-only) على GitHub ومحدش مسحها.

## طريقتين للحساب
- **Cubic — Par A–D:** `Conc = A·Abs³ + B·Abs² + C·Abs + D`. دي المعاملات اللي بتتكتب في الجهاز.
  مع 4 نقاط (بعد استبعاد الصفر) النتيجة **مطابقة بالظبط** للبرنامج القديم ولشاشة الجهاز.
  مع أكتر من 4 نقاط بيعمل least-squares (البرنامج القديم كان بيقف بخطأ).
- **Natural spline:** منحنى بيعدّي على كل Standard، لكل قطعة معادلتها. نفس حسابات Vit-D بالظبط.

## الدخول (اختياري)
لو عايز تقفل البرنامج بباسورد، حط في Streamlit → Settings → Secrets:
```toml
[allowed_emails]
emails = ["name@lab.com"]

[app]
password = "..."

[contact]          # اختياري — بيظهر في صفحة الدخول
name  = "Dr / Hussein Ali"
phone = "..."
email = "..."
```
من غير الـ Secrets دي البرنامج بيفتح على طول. الباسورد لوحده (من غير إيميلات) بيقفل البرنامج برضه.

## الحكم على المعايرة
- **جاهزة ولا لأ (المربع فوق التبويبات):** «✅ جاهزة» بتطلع لو فيه كنترول جوه حدوده، وغلطة قراية 10% في أي Standard كانت هتبان.
  مع 5 نقاط الـ Cubic بيلف نفسه على آخر Standard ويعدّي عليه حتى لو مقروء غلط، فالدرجة لوحدها مش دليل. البرنامج بيقول أنهي
  Standard محتاج قراءته تتكرر: اكتب القراءة التانية في سطر جديد بنفس التركيز.
- **Delta check:** بيقارن **التركيز** بين المعايرتين عند امتصاصية كل Standard (الحد 10% وبيتغيّر من الشاشة)، مش أرقام Par A–D. المقارنة بمعايرة **نفس التحليل** بس: بالاسم المكتوب في «اسم التحليل»، ولو مش مكتوب فبتركيزات الـ Standards.
- **Validation score:** أي معايرة فيها R² أقل من 0.99 أو Standard بعيد أكتر من 5% = Failed.
- **4 نقاط:** الـ Score والـ Outlier مش بيتحكم عليهم، لأن المنحنى بيعدّي على النقاط كلها.

## الأرشيف
**دايم (اختياري):** اعمل ريبو **Private** للبيانات، وتوكن Fine-grained عليه لوحده بصلاحية Contents: Read and write، وحطهم في Secrets:
```toml
[archive]
token = "github_pat_..."
repo  = "husseinali77121-cell/lab-calibrations"
```
ساعتها كل معايرة بتتحفظ في `data/calibrations.json` وبتفتح لوحدها كل مرة. ومن غير الـ Secrets دي بيتحفظ طول ما الصفحة مفتوحة. نزّله **JSON** من تبويب Archive وارفعه تاني المرة الجاية (أو CSV للإكسل).

## التشغيل والاختبارات
```
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest -q tests        # 57 اختبار: الحسابات مطابقة للبرامج القديمة + تشغيل الواجهة كاملة
```
